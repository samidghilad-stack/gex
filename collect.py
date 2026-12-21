"""Headless collector (no Streamlit): one Cboe download per ticker -> IV / skew snapshot rows in history/vol_<TICKER>.csv.

Designed to be polite with Cboe:
  - ONE request per ticker per run, no retries, honest User-Agent;
  - only during the US option session (NY clock), weekdays;
  - on HTTP 403/429 it writes history/_blocked.txt and stays quiet for BLOCK_PAUSE_H hours (no hammering);
  - the data timestamp (not the clock) identifies a snapshot, so a repeated payload is never stored twice.
Environment: TICKERS (default "SPX"), MAX_DTE (default 14), FORCE=1 (ignore session/stale checks),
             COLLECT_NOW_UTC (ISO time, for tests).
Exit code 0 = fine (including "nothing to do"), 1 = a failure worth an e-mail from GitHub.
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, time as dtime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from curl_cffi import requests

import aggregator as A
import vol_history as VH
from sources import cboe

URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
HEADERS = {"Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9", "Origin": "https://cboe.com", "Referer": "https://cboe.com"}
NY = ZoneInfo("America/New_York")
WINDOW = (dtime(9, 40), dtime(16, 50))      # data is ~15 min late: 9:40 ET shows the 9:25-9:30 open at the earliest
BLOCK_PAUSE_H = 6
STALE_H = 3                                  # a payload older than this is yesterday's close / a holiday: not stored
MAX_DTE = float(os.environ.get("MAX_DTE", "45"))
TICKERS = [t.strip().upper() for t in os.environ.get("TICKERS", "SPX,QQQ").split(",") if t.strip()]
FORCE = os.environ.get("FORCE", "").strip().lower() in ("1", "true", "yes")


def now_utc() -> datetime:
    v = os.environ.get("COLLECT_NOW_UTC")
    return datetime.fromisoformat(v).astimezone(timezone.utc) if v else datetime.now(timezone.utc)


def marker_path():
    return VH.HISTORY_DIR / "_blocked.txt"


def in_session(now: datetime) -> bool:
    ny = now.astimezone(NY)
    return ny.weekday() < 5 and WINDOW[0] <= ny.time() <= WINDOW[1]


def paused(now: datetime) -> bool:
    p = marker_path()
    if not p.exists():
        return False
    try:
        since = datetime.fromisoformat(p.read_text().strip())
    except ValueError:
        return False
    return (now - since).total_seconds() < BLOCK_PAUSE_H * 3600


def rows_in_file(ticker: str) -> int:
    p = VH.history_path(ticker)
    return len(pd.read_csv(p)) if p.exists() else 0


def collect(ticker: str, now: datetime) -> int:
    sym = cboe.SYMBOLS.get(ticker)
    if sym is None:
        print(f"{ticker}: not a Cboe ticker supported here {sorted(cboe.SYMBOLS)}")
        return 1
    try:
        session = requests.Session(impersonate="chrome")
        session.get("https://cboe.com", headers=HEADERS, timeout=30)
        time.sleep(1.5)
        r = session.get(URL.format(symbol=sym), headers=HEADERS, timeout=60)
    except Exception as e:
        print(f"{ticker}: network error ({type(e).__name__}); nothing stored")
        return 1
    if r.status_code in (403, 429):
        VH.HISTORY_DIR.mkdir(exist_ok=True)
        marker_path().write_text(now.isoformat())
        print(f"{ticker}: Cboe refused (HTTP {r.status_code}, cf-ray {r.headers.get('cf-ray')}). "
              f"Pausing {BLOCK_PAUSE_H} h; no further requests meanwhile.")
        return 1
    if r.status_code != 200:
        print(f"{ticker}: HTTP {r.status_code}; nothing stored")
        return 1
    try:
        chain, spot, stamp = cboe.parse(r.content, max_dte=MAX_DTE)
    except cboe.SourceError as e:
        print(f"{ticker}: unusable payload: {e}")
        return 1
    stamp = stamp or now
    age_h = (now - stamp).total_seconds() / 3600.0
    if age_h > STALE_H and not FORCE:
        print(f"{ticker}: payload stamp {stamp:%Y-%m-%d %H:%M} UTC is {age_h:.1f} h old (closed market / holiday); not stored")
        return 0
    ivc = A.summarize(chain, spot)["chain"]
    rows = VH.build_buckets(ivc, spot, ticker) + VH.build_cm_iv(ivc, spot, ticker, target_days=30.0)
    before = rows_in_file(ticker)
    VH.save_snapshot(ticker, pd.Timestamp(stamp), stamp.astimezone(NY).date(), rows)
    added = rows_in_file(ticker) - before
    print(f"{ticker}: spot {spot:,.2f}, data stamp {stamp:%Y-%m-%d %H:%M} UTC, "
          f"{len(rows)} buckets, {'stored ' + str(added) + ' rows' if added else 'already stored (same stamp), skipped'}")
    return 0


def main() -> int:
    now = now_utc()
    if not FORCE and not in_session(now):
        print(f"{now:%Y-%m-%d %H:%M} UTC = {now.astimezone(NY):%a %H:%M} New York: outside the option session, nothing to do.")
        return 0
    if paused(now):
        print("Paused after a refusal from Cboe (history/_blocked.txt); not sending any request.")
        return 0
    rc = 0
    for i, t in enumerate(TICKERS):
        if i:
            time.sleep(3)
        rc |= collect(t, now)
        if marker_path().exists() and paused(now):
            break
    return rc


if __name__ == "__main__":
    sys.exit(main())
