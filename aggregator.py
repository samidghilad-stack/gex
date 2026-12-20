"""IV aggregator: fills missing IVs, ATM IV per expiry, OI-weighted average IV, term structure.

Works on any chain with strike, type, oi, iv, tte_days (+ optional expiry): Cboe, CSV or demo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _key(df: pd.DataFrame) -> str:
    return "expiry" if "expiry" in df.columns else "tte_days"


def fill_iv_from_pair(df: pd.DataFrame) -> pd.DataFrame:
    """A call and a put with the same strike and expiry share one IV (put-call parity), so a
    contract with no IV (Cboe prints 0 for many ITM ones) takes its partner's."""
    out = df.copy()
    partner = out.groupby([_key(out), "strike"])["iv"].transform("max")
    out["iv"] = out["iv"].fillna(partner)
    return out


def atm_term_structure(df: pd.DataFrame, spot: float) -> pd.DataFrame:
    """ATM IV per expiry: linear interpolation in strike between the two strikes around spot."""
    key, rows = _key(df), []
    for k, g in df.dropna(subset=["iv"]).groupby(key):
        s = g.groupby("strike")["iv"].mean().sort_index()
        lo, hi = s[s.index <= spot], s[s.index >= spot]
        if lo.empty or hi.empty:
            continue
        k0, k1 = lo.index[-1], hi.index[0]
        iv = lo.iloc[-1] if k0 == k1 else lo.iloc[-1] + (hi.iloc[0] - lo.iloc[-1]) * (spot - k0) / (k1 - k0)
        rows.append({"expiry": k, "tte_days": float(g["tte_days"].iloc[0]), "atm_iv": float(iv)})
    t = pd.DataFrame(rows, columns=["expiry", "tte_days", "atm_iv"])
    return t.sort_values("tte_days").reset_index(drop=True)


def average_iv(df: pd.DataFrame, spot: float, band: float = 0.05) -> float | None:
    """Open-interest-weighted mean IV for strikes within spot +-band."""
    d = df.dropna(subset=["iv"])
    d = d[(d["strike"] >= spot * (1 - band)) & (d["strike"] <= spot * (1 + band)) & (d["oi"] > 0)]
    return float(np.average(d["iv"], weights=d["oi"])) if len(d) else None


def summarize(df: pd.DataFrame, spot: float) -> dict:
    d = fill_iv_from_pair(df)
    term = atm_term_structure(d, spot)
    return {"chain": d, "term": term,
            "atm_front": float(term["atm_iv"].iloc[0]) if len(term) else None,
            "avg_iv": average_iv(d, spot),
            "iv_coverage": float(d["iv"].notna().mean()) if len(d) else 0.0}


def smile(df: pd.DataFrame, key_value) -> pd.Series:
    """IV by strike for one expiry (key_value is the 'expiry' column of atm_term_structure)."""
    d = df[df[_key(df)] == key_value].dropna(subset=["iv"])
    return d.groupby("strike")["iv"].mean().sort_index()


def iv_at(s: pd.Series, x: float) -> float | None:
    """IV interpolated at strike x, or None when x is outside the quoted strikes."""
    if len(s) < 2 or x < s.index.min() or x > s.index.max():
        return None
    return float(np.interp(x, s.index.to_numpy(float), s.to_numpy(float)))


def skew(s: pd.Series, spot: float, pct: float = 0.03) -> float | None:
    """IV(spot*(1-pct)) - IV(spot*(1+pct)) in vol points; positive = downside strikes pricier."""
    lo, hi = iv_at(s, spot * (1 - pct)), iv_at(s, spot * (1 + pct))
    return None if lo is None or hi is None else (lo - hi) * 100.0
