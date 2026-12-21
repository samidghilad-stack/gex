"""Tracks ATM IV and skew over time for up to three expiries (0DTE / Next / ~7d),
and — for SPX/NDX, which list both AM-settled and PM-settled roots — keeps the two
settlement types in separate tracks so a same-week AM (monthly "SPX"/"NDX") contract
and a PM (weekly "SPXW"/"NDXP") contract are never blended into one number.

Skew is measured at each expiry's OWN 1-sigma expected move (IV * sqrt(tte/365)),
not a fixed +-3%: a fixed percentage is many sigmas out for a 0DTE contract (thin,
noisy strikes) and can be *inside* 1 sigma for a 30-day one (misses the tail). Using
each expiry's own move keeps the comparison meaningful across very different tenors.

Smoothing is time-window based (real elapsed minutes), not a fixed count of snapshots:
with irregular refreshes, averaging a fixed "last N rows" would silently mix very
different time spans.

History is stored in LONG format (one row per group+bucket per snapshot) because which
buckets exist (e.g. whether an AM-settled contract exists at all this week) varies day
to day; a fixed wide schema would break whenever that set of buckets changes.
"""
from __future__ import annotations

import io
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

import aggregator as A

logger = logging.getLogger(__name__)

# Folder next to this file (or GEX_HISTORY_DIR if your collector writes somewhere else).
HISTORY_DIR = Path(os.environ.get("GEX_HISTORY_DIR") or Path(__file__).resolve().parent / "history")
GITHUB_RAW = "https://raw.githubusercontent.com/samidghilad-stack/gex/main/history"
COLS = ["timestamp", "trading_date", "group", "bucket", "expiry", "tte_days", "atm_iv", "move_pct", "skew"]
REMOTE_TTL_S = 300
_remote_cache: dict = {}
TARGET_DAYS = 7.0                       # the "~7d" bucket targets roughly this many days to expiry
AM_ROOTS = {"SPX", "NDX"}               # mirrors sources/cboe.py's AM_ROOTS: AM-settled index roots
ROOT_LABEL = {"SPX": "SPX (AM-settled)", "NDX": "NDX (AM-settled)",
             "SPXW": "SPXW (PM-settled)", "NDXP": "NDXP (PM-settled)"}


def history_path(ticker: str) -> Path:
    # NOT iv_<TICKER>.csv: that name belongs to the older wide-format module, and mixing both formats in one
    # file breaks both. Old iv_*.csv files are simply ignored.
    return HISTORY_DIR / f"vol_{ticker.upper()}.csv"


def _clean(df: pd.DataFrame) -> pd.DataFrame | None:
    """Validate the long-format schema; None if the file is not in that format (e.g. the old wide format)."""
    if not set(COLS) <= set(df.columns):
        return None
    df = df[COLS].copy()
    df["group"] = df["group"].fillna("")                   # "" (unsplit tickers) is read back as NaN by pandas
    for c in ("trading_date", "bucket", "expiry"):
        df[c] = df[c].astype("string")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601", errors="coerce")
    for c in ("tte_days", "atm_iv", "move_pct", "skew"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["timestamp"])


def _read_local(ticker: str) -> pd.DataFrame | None:
    p = history_path(ticker)
    if not p.exists():
        return None
    try:
        return _clean(pd.read_csv(p, dtype=str, keep_default_na=False))
    except Exception as e:                                  # noqa: BLE001
        logger.warning("Local vol history for %s unreadable: %s", ticker, e)
        return None


def _read_github(ticker: str) -> pd.DataFrame | None:
    hit = _remote_cache.get(ticker.upper())
    if hit and time.time() - hit[0] < REMOTE_TTL_S:
        return hit[1]
    df = None
    try:
        r = requests.get(f"{GITHUB_RAW}/vol_{ticker.upper()}.csv", timeout=8)
        if r.status_code == 200:
            df = _clean(pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False))
    except Exception as e:                                  # noqa: BLE001
        logger.warning("GitHub vol history fetch failed for %s: %s", ticker, e)
    _remote_cache[ticker.upper()] = (time.time(), df)       # failures are cached too: no retry on every rerun
    return df


def load_history(ticker: str, use_github: bool = True) -> pd.DataFrame:
    """Local rows + GitHub rows (so the dashboard stays informed while this PC is off), de-duplicated by
    (timestamp, group, bucket); local rows win. Oldest first."""
    frames = [f for f in (_read_local(ticker), _read_github(ticker) if use_github else None)
              if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in COLS})
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["timestamp", "group", "bucket"], keep="first")
    return df.sort_values("timestamp").reset_index(drop=True)


def _pick_buckets(term: pd.DataFrame) -> list[dict]:
    """0DTE (nearest), Next (2nd-nearest), ~7d (closest to TARGET_DAYS) — deduplicated by
    expiry, so with only 1 or 2 expiries available some labels are simply omitted rather
    than repeating the same expiry under two labels."""
    if term is None or len(term) == 0:
        return []
    t = term.sort_values("tte_days").reset_index(drop=True)
    picks, seen = [], set()

    def add(label, row):
        if row["expiry"] not in seen:
            picks.append({**row, "bucket": label})
            seen.add(row["expiry"])

    add("0DTE", t.iloc[0].to_dict())
    if len(t) > 1:
        add("Next", t.iloc[1].to_dict())
    idx7 = (t["tte_days"] - TARGET_DAYS).abs().idxmin()
    add("~7d", t.iloc[idx7].to_dict())
    return picks


def build_buckets(chain_iv: pd.DataFrame, spot: float, ticker: str) -> list[dict]:
    """-> list of {group, bucket, expiry, tte_days, atm_iv, move_pct, skew}.
    `chain_iv` is aggregator.summarize(...)['chain'] (IV already filled from call/put
    partners). For SPX/NDX, SPX(W)-family roots are split into AM- and PM-settled
    groups when a 'root' column is present; other tickers get a single unlabelled group.
    """
    split = ticker.upper() in AM_ROOTS and "root" in chain_iv.columns
    groups = ([(ROOT_LABEL.get(r, r), g) for r, g in chain_iv.groupby("root")] if split
             else [("", chain_iv)])
    out = []
    for group_label, g in groups:
        term = A.atm_term_structure(g, spot)
        for row in _pick_buckets(term):
            atm_iv, tte = row["atm_iv"], row["tte_days"]
            move_frac = atm_iv * (max(tte, 0.0) / 365.0) ** 0.5 if atm_iv and tte is not None else None
            sk = None
            if move_frac and move_frac > 0:
                sm = A.smile(g, row["expiry"])
                lo, hi = A.iv_at(sm, spot * (1 - move_frac)), A.iv_at(sm, spot * (1 + move_frac))
                sk = None if (lo is None or hi is None) else (lo - hi) * 100.0
            out.append({"group": group_label, "bucket": row["bucket"], "expiry": row["expiry"],
                       "tte_days": tte, "atm_iv": atm_iv,
                       "move_pct": None if move_frac is None else move_frac * 100.0, "skew": sk})
    return out


def save_snapshot(ticker: str, timestamp: pd.Timestamp, trading_date, rows: list[dict]) -> None:
    """Append one snapshot. Streamlit re-runs the script on every click with the SAME data timestamp, so a
    timestamp that is already stored is skipped (otherwise each click would add a duplicate snapshot)."""
    if not rows or timestamp is None or pd.isna(timestamp):
        return
    HISTORY_DIR.mkdir(exist_ok=True)
    p = history_path(ticker)
    ts_iso = pd.Timestamp(timestamp).tz_convert("UTC").isoformat() if pd.Timestamp(timestamp).tzinfo \
        else pd.Timestamp(timestamp).tz_localize("UTC").isoformat()
    new = pd.DataFrame([{"timestamp": ts_iso, "trading_date": str(trading_date), **r} for r in rows])
    new = new.reindex(columns=COLS)
    if not p.exists():
        new.to_csv(p, index=False)
        return
    old = pd.read_csv(p, dtype=str, keep_default_na=False)
    if "timestamp" in old.columns and ts_iso in set(old["timestamp"]):
        return
    if list(old.columns) == COLS:
        new.to_csv(p, mode="a", header=False, index=False)
    else:                                   # different header: keep the old file aside, start a clean long-format one
        p.replace(p.with_suffix(".old.csv"))
        new.to_csv(p, index=False)


def _match(df: pd.DataFrame, group: str, bucket: str, expiry=None) -> pd.DataFrame:
    """Rows of one group. Without `expiry`: the rows with that bucket label (0DTE / Next / ~7d). With `expiry`:
    the rows of THAT expiry whatever bucket label it carried then. Use `expiry` for any change over time: the
    label "0DTE" is a different option every day, so comparing labels compares different contracts."""
    d = df[df["group"] == group]
    if expiry is not None:
        return d[d["expiry"].astype(str) == str(expiry)]
    return d[d["bucket"] == bucket]


def prev_value(df: pd.DataFrame, group: str, bucket: str, col: str, before: pd.Timestamp, expiry=None):
    d = _match(df, group, bucket, expiry)
    d = d[(d["timestamp"] < before) & d[col].notna()]
    return None if d.empty else d.sort_values("timestamp").iloc[-1][col]


def prev_day_last_value(df: pd.DataFrame, group: str, bucket: str, col: str, trading_date, expiry=None):
    """Value at the last snapshot saved on an earlier trading day (not necessarily the close).
    Pass `expiry` to get that same expiry's value (e.g. today's 0DTE as it was yesterday, when it was 'Next')."""
    d = _match(df, group, bucket, expiry)
    d = d[(d["trading_date"].astype(str) < str(trading_date)) & d[col].notna()]
    return None if d.empty else d.sort_values("timestamp").iloc[-1][col]


def windowed_mean(df: pd.DataFrame, group: str, bucket: str, col: str, now: pd.Timestamp,
                  minutes: int = 45, expiry=None) -> tuple:
    """Mean of `col` over real snapshots in the last `minutes` minutes (same group; same expiry if given).
    None means not enough real data in that window, never padded with older points."""
    cutoff = now - pd.Timedelta(minutes=minutes)
    d = _match(df, group, bucket, expiry)
    d = d[(d["timestamp"] >= cutoff) & (d["timestamp"] <= now) & d[col].notna()]
    return (float(d[col].mean()), len(d)) if len(d) else (None, 0)
def constant_maturity_iv(term: pd.DataFrame, target_days: float = 30.0) -> tuple:
    """A smooth, roll-free 'target_days'-maturity ATM IV, interpolated in TOTAL VARIANCE
    between the two expiries bracketing target_days (same method the VIX itself uses to
    blend two SPX expiries into one 30-day number). Unlike the 0DTE/Next/~7d buckets,
    this does NOT jump between different contracts day to day: it is always "the market's
    current N-day-ahead IV", so its history is comparable across days.

    Returns (iv_or_None, info) where info notes whether it's a true interpolation or just
    the nearest available expiry (when target_days falls outside what's listed).
    """
    if term is None or len(term) == 0:
        return None, {"note": "no expiries available"}
    t = term.dropna(subset=["tte_days", "atm_iv"]).sort_values("tte_days").reset_index(drop=True)
    if len(t) == 0:
        return None, {"note": "no expiries with a usable ATM IV"}
    if len(t) == 1 or target_days <= t["tte_days"].iloc[0]:
        row = t.iloc[0]
        return float(row["atm_iv"]), {"note": "nearest available (not a true interpolation)",
                                      "tte_days": float(row["tte_days"])}
    if target_days >= t["tte_days"].iloc[-1]:
        row = t.iloc[-1]
        return float(row["atm_iv"]), {"note": "nearest available (not a true interpolation)",
                                      "tte_days": float(row["tte_days"])}
    i = t["tte_days"].searchsorted(target_days)
    t1, iv1 = t["tte_days"].iloc[i - 1], t["atm_iv"].iloc[i - 1]
    t2, iv2 = t["tte_days"].iloc[i], t["atm_iv"].iloc[i]
    w = (target_days - t1) / (t2 - t1)
    var_t = (1 - w) * iv1 * iv1 * t1 + w * iv2 * iv2 * t2
    iv_cm = (var_t / target_days) ** 0.5
    return float(iv_cm), {"note": "interpolated", "t1": float(t1), "t2": float(t2)}


def build_cm_iv(chain_iv: pd.DataFrame, spot: float, ticker: str, target_days: float = 30.0) -> list:
    """-> list of {group, bucket, atm_iv} using constant_maturity_iv(), one row per root
    group (same AM/PM split as build_buckets). bucket is always f"CM{target_days:g}d"."""
    split = ticker.upper() in AM_ROOTS and "root" in chain_iv.columns
    groups = ([(ROOT_LABEL.get(r, r), g) for r, g in chain_iv.groupby("root")] if split
             else [("", chain_iv)])
    out = []
    bucket = f"CM{target_days:g}d"
    for group_label, g in groups:
        term = A.atm_term_structure(g, spot)
        iv_cm, info = constant_maturity_iv(term, target_days)
        out.append({"group": group_label, "bucket": bucket, "expiry": "", "tte_days": target_days,
                   "atm_iv": iv_cm, "move_pct": None, "skew": None, "note": info.get("note", "")})
    return out


def iv_rank(df: pd.DataFrame, group: str, bucket: str, current: float):
    """IV Rank (0-100): where `current` sits between the lowest and highest ATM IV saved for
    this (group, bucket) so far. Uses whatever history exists (there is no fixed 1-year
    requirement) — the caller should report how many distinct days that covers, since a
    rank from a handful of days means little."""
    d = _match(df, group, bucket)
    vals = pd.to_numeric(d["atm_iv"], errors="coerce").dropna()
    if current is None or len(vals) == 0:
        return None, 0
    lo, hi = float(vals.min()), float(vals.max())
    n_days = d["trading_date"].nunique() if "trading_date" in d.columns else len(vals)
    if hi <= lo:
        return 50.0, int(n_days)                 # no observed range yet: can't rank, show neutral
    rank = (current - lo) / (hi - lo) * 100.0
    return float(max(0.0, min(100.0, rank))), int(n_days)
