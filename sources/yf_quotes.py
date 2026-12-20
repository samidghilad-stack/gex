"""Intraday ES/NQ candles from Yahoo Finance (via yfinance). Personal use only.

Not Cboe: a separate, unofficial public source. Delayed (commonly ~15-20 min for
futures on Yahoo) and limited history (days to weeks for 5m/15m bars, fewer for 1m).
Used only to DRAW a chart next to this dashboard's own GEX levels; it is not a
replacement for a real trading platform and should not be used to place orders.
"""
from __future__ import annotations

import time as _time
from datetime import time as dtime
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import yfinance as yf
except ImportError:                      # the dashboard must still run if the package is missing
    yf = None

YF_SYMBOL = {"SPX": "ES=F", "SPY": "ES=F", "NDX": "NQ=F", "QQQ": "NQ=F"}
NY = ZoneInfo("America/New_York")
SESSION_OPEN, SESSION_CLOSE = dtime(9, 30), dtime(16, 15)   # SPX/NDX option trading hours (approx.)


class ChartSourceError(Exception):
    pass


# Streamlit re-runs the whole script on every click, and the chart section calls fetch_candles each time. Without a
# cache that is one Yahoo request per click, which is slow and is how unofficial feeds end up rate-limiting or
# blocking you. Results (and failures) are therefore kept for a short time per (ticker, interval, period, session).
CACHE_OK_S, CACHE_FAIL_S = 60, 30
_cache: dict = {}


def available() -> bool:
    return yf is not None


def contract_for(ticker: str) -> str | None:
    return YF_SYMBOL.get(ticker.upper())


def fetch_candles(ticker: str, interval: str = "5m", period: str = "5d",
                  session_only: bool = True) -> pd.DataFrame:
    """Cached wrapper (see CACHE_OK_S / CACHE_FAIL_S); the real work is in _fetch_candles."""
    key = (ticker.upper(), interval, period, bool(session_only))
    hit = _cache.get(key)
    if hit and _time.time() - hit[0] < (CACHE_OK_S if hit[1] is not None else CACHE_FAIL_S):
        if hit[1] is None:
            raise ChartSourceError(hit[2])
        return hit[1].copy()
    try:
        df = _fetch_candles(ticker, interval, period, session_only)
    except ChartSourceError as e:
        _cache[key] = (_time.time(), None, str(e))
        raise
    _cache[key] = (_time.time(), df, "")
    return df.copy()


def _fetch_candles(ticker: str, interval: str = "5m", period: str = "5d",
                   session_only: bool = True) -> pd.DataFrame:
    """-> DataFrame indexed by NY-local datetime, columns Open/High/Low/Close/Volume.
    `session_only` keeps only bars inside SESSION_OPEN..SESSION_CLOSE (option trading hours),
    which is usually what you want when comparing against GEX levels built from the option chain.
    """
    if yf is None:
        raise ChartSourceError("The 'yfinance' package is not installed in this environment.")
    sym = contract_for(ticker)
    if sym is None:
        raise ChartSourceError(f"No futures mapping for {ticker!r}.")
    try:
        # Ticker(...).history() is used rather than yf.download(): on some yfinance/network
        # combinations download() reports continuous-futures symbols like ES=F / NQ=F as
        # "possibly delisted" even though the data exists and history() returns it fine.
        df = yf.Ticker(sym).history(interval=interval, period=period, auto_adjust=False)
        if df is None or df.empty:                            # fall back to the other code path once
            df = yf.download(sym, interval=interval, period=period, progress=False, auto_adjust=False)
    except Exception as e:                                   # noqa: BLE001
        raise ChartSourceError(f"Yahoo download failed: {e}") from e
    if df is None or df.empty:
        raise ChartSourceError(f"No candles returned for {sym} ({interval}, {period}).")
    if isinstance(df.columns, pd.MultiIndex):                 # yfinance sometimes returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    idx = df.index
    df.index = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(NY)
    if session_only:
        t = df.index.time
        df = df[(t >= SESSION_OPEN) & (t <= SESSION_CLOSE)]
    return df


def session_high_low(df: pd.DataFrame, on_date=None) -> tuple[float, float] | tuple[None, None]:
    """High/low for one NY calendar date (default: the last date present in df)."""
    if df.empty:
        return None, None
    d = pd.Timestamp(on_date).date() if on_date is not None else df.index[-1].date()
    day = df[df.index.date == d]
    return (float(day["High"].max()), float(day["Low"].min())) if len(day) else (None, None)
