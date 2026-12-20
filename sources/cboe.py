"""Cboe public delayed quotes (SPX, NDX, SPY, QQQ): the whole chain, ~15 minutes late, no API key.

Personal research use. Cboe's site terms restrict automated extraction: read them yourself.
At most one download per ticker per 900 s (disk cache in .cache/).
Returns one row per contract: symbol, root, expiry, strike, type, oi, iv, bid, ask, tte_days.
Cboe reports iv = 0 for many in-the-money contracts: those become NaN (aggregator.py fills them).
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from curl_cffi import requests

URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
SYMBOLS = {"SPX": "_SPX", "NDX": "_NDX", "SPY": "SPY", "QQQ": "QQQ", "VIX": "_VIX"}   # indexes carry a leading underscore
AM_ROOTS = {"SPX", "NDX"}             # monthly index options settle at the open; SPXW/NDXP at the close
CACHE_DIR, CACHE_S = Path(".cache"), 900  # 15 minutes cache to prevent IP blocking
NY, UTC = ZoneInfo("America/New_York"), ZoneInfo("UTC")
OCC = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


class SourceError(Exception):
    pass


def fetch_raw(ticker: str) -> bytes:
    t = ticker.upper()
    if t not in SYMBOLS:
        raise SourceError(f"Cboe source covers {sorted(SYMBOLS)} only, not {ticker!r}.")
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / f"cboe_{t}.json"
    if f.exists() and time.time() - f.stat().st_mtime < CACHE_S:
        return f.read_bytes()
    try:
        session = requests.Session(impersonate="chrome")
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Origin": "https://www.cboe.com",
            "Referer": "https://www.cboe.com/",
        }
        # Visit main page first to obtain valid Cloudflare cookies
        session.get("https://www.cboe.com/", headers=headers, timeout=30)
        time.sleep(1.0)
        
        r = session.get(URL.format(symbol=SYMBOLS[t]), timeout=60, headers=headers)
        r.raise_for_status()
    except Exception as e:
        raise SourceError(f"Cboe download failed: {e}") from e
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(f)
    return r.content


def parse(body: bytes, max_dte: float | None = 7.0):
    """-> (chain DataFrame, spot, payload timestamp as a UTC datetime or None)."""
    try:
        j = json.loads(body)
        data = j["data"]
        spot = float(data["current_price"])
    except (ValueError, KeyError, TypeError) as e:
        raise SourceError(f"Unexpected Cboe payload: {e}") from e
    stamp = None
    if j.get("timestamp"):                                    # verified UTC by Edge GEX Lab
        stamp = datetime.strptime(j["timestamp"].strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    val = stamp or datetime.now(UTC)                          # valuation time for time-to-expiry
    expiry_t: dict = {}
    rows = []
    for o in data.get("options") or []:
        m = OCC.match(o.get("option") or "")
        if not m:
            continue
        root, ymd, cp, k = m.groups()
        key = (root, ymd)
        if key not in expiry_t:
            d = datetime.strptime(ymd, "%y%m%d").date()
            expiry_t[key] = (d, datetime.combine(d, dtime(9, 30) if root in AM_ROOTS else dtime(16, 0), tzinfo=NY))
        d, t_exp = expiry_t[key]
        tte = (t_exp - val).total_seconds() / 86400.0
        if tte <= 0 or (max_dte and tte > max_dte):
            continue
        iv = o.get("iv") or 0
        rows.append({"symbol": o["option"], "root": root, "expiry": d, "strike": int(k) / 1000.0,
                     "type": "call" if cp == "C" else "put", "oi": o.get("open_interest") or 0,
                     "iv": float(iv) if iv and iv > 0 else float("nan"),
                     "bid": o.get("bid"), "ask": o.get("ask"), "tte_days": tte})
    if not rows:
        raise SourceError("No live contract in the payload (all expired, or max days to expiry too low).")
    return pd.DataFrame(rows), spot, stamp
