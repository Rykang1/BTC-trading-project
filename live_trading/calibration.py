"""
calibration.py

Fits every parameter of edge.py's model from history, scores it on a later holdout
period it never saw, compares it with the deployed parameters and with Kalshi's own
prices, backtests the live edge rule, and writes calibration_params.json — which a
running live_trading.py hot-reloads on its next signal.

What gets fitted (all on the TRAIN period only)
    1. seasonal      192-bin US-Eastern time-of-day × weekday/weekend volatility profile
                     (each day normalised by its own level, weekend ratio fitted separately,
                     noise-aware smoothing); a flat profile replaces it only if it wins the
                     holdout by ≥ SEASON_MIN_GAIN
    2. har           HAR weights for the next-15-minute variance forecast: OLS of
                     ln(future RV) on ln(RV over the last 15/60/240/1440 min), weights ≥ 0
    3. link          scale s, basis persistence ρ, drift/basis β, noise floor σ_b,
                     horizon exponent γ, Student-t tails ν — maximum likelihood on the real
                     settled outcomes at every live entry minute (1..12)
    4. market_blend  logistic blend of the model with Kalshi's mid (needs historical
                     quotes); switched on only if it beats the model on the holdout
    5. regime_edges  vol-regime quintiles, used only for reporting/CSV labels

Why this is the right target for KXBTC15M
    • Labels are Kalshi's real results against the real floor_strike (--labels kalshi).
    • Features are Coinbase 1-min candles — the same source live_trading.py uses — built
      by the same functions in edge.py. consistency_check() replays samples through the
      live code path and fails the run if anything differs.
    • Splits are temporal and by market (a market is never in both train and holdout);
      the ~12 samples per market are correlated, so effective sample size ≈ #markets.

Data
    Coinbase 1-min candles     public API, cached per day under data_cache/coinbase_1m/
    Kalshi settled markets     /markets (live tier) + /historical/markets (archived tier),
                               cached per day under data_cache/kalshi_markets/
    Kalshi 1-min quotes        batch + historical candlesticks, cached under
                               data_cache/kalshi_quotes/ (optional: --no-quotes)
    Offline alternatives       --bars-csv, --markets-csv, --quotes-csv

Usage
    python calibration.py --days 60                    # fit + report, writes candidate only
    python calibration.py --days 60 --write            # deploy if it passes the gates
    python calibration.py --start 2026-07-01 --end 2026-09-01
    python calibration.py --labels synthetic --no-quotes        # no Kalshi access at all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import lsq_linear, minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import edge  # noqa: E402
from edge import (  # noqa: E402
    CALIBRATION_FILE, DECISION_LAG_MINUTES, ENTRY_MINUTES, EPS, HAR_LOOKBACKS,
    HISTORY_MINUTES, KALSHI_SERIES, MODEL_NAME, N_SEASON_BINS, VOL_BUCKET_LABELS,
    WINDOW_MINUTES, cumulative_sums, deseasonalised_sq_returns, forecast_logv,
    har_log_features, kalshi_get, model_prob, open_basis, parse_price, parse_time,
    prepare_minute_grid, validate_calibration,
)

# ── Paths / config ────────────────────────────────────────────────────────────

CACHE_DIR      = ROOT / "data_cache"
CB_CACHE       = CACHE_DIR / "coinbase_1m"
MK_CACHE       = CACHE_DIR / "kalshi_markets"
QT_CACHE       = CACHE_DIR / "kalshi_quotes"
HISTORY_DIR    = ROOT / "calibration_history"
CANDIDATE_FILE = ROOT / "calibration_candidate.json"

MIN_TRAIN_MARKETS   = 1500
MIN_HOLDOUT_MARKETS = 300
HAR_STEP_MINUTES    = 5
HAR_HORIZON         = 15
BLEND_MIN_GAIN      = 0.001     # holdout log-loss gain needed to switch the market blend on
SEASON_MIN_GAIN     = 0.0005    # flat seasonality replaces the ET profile only if it wins by this
QUOTE_BATCH_MAX     = 100       # tickers per batch-candlestick call (API maximum)
QUOTE_BATCH_CANDLES = 9000      # tickers × minutes requested stays under the 10k-candle cap
_batch_ok           = True      # set False after a rejection so we don't retry every day
REQUEST_PAUSE       = 0.1

# Promotion gates (also used by refit_calibration.py)
DEFAULT_GATES = {
    "max_degradation": 0.0005,   # candidate may be at most this much worse than current
    "max_ece":         0.030,
    "max_scale_jump":  0.25,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _day_floor(t: datetime) -> datetime:
    return t.replace(hour=0, minute=0, second=0, microsecond=0)


def _as_utc_index(values) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return idx.as_unit("ns")


# ═════════════════════════════════════════════════════════════════════════════
#  Data: BTC 1-minute bars
# ═════════════════════════════════════════════════════════════════════════════

def load_coinbase_1m(start: datetime, end: datetime, refresh: bool = False) -> pd.DataFrame:
    """Coinbase 1-min bars with a per-day cache (only complete past days are cached)."""
    CB_CACHE.mkdir(parents=True, exist_ok=True)
    today  = _day_floor(_utcnow())
    day    = _day_floor(start)
    frames = []
    while day < end:
        nxt  = day + timedelta(days=1)
        path = CB_CACHE / f"{day:%Y-%m-%d}.csv"
        if path.exists() and not refresh and nxt <= today:
            df = pd.read_csv(path, index_col=0)
            df.index = _as_utc_index(df.index)
        else:
            print(f"  COINBASE: fetching {day:%Y-%m-%d} ...")
            df = edge.fetch_coinbase_candles(day, min(nxt, _utcnow()), pause=0.12)
            if nxt <= today and len(df) >= 1380:      # don't cache a partial day
                df.to_csv(path)
        frames.append(df)
        day = nxt
    df = pd.concat(frames).sort_index()
    df.index = _as_utc_index(df.index)
    df = df[~df.index.duplicated(keep="last")]
    return df[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))]


def load_bars_csv(path: str) -> pd.DataFrame:
    """User-supplied 1-min bars. First column = UTC timestamp (bar start); needs OHLC."""
    df = pd.read_csv(path, index_col=0)
    df.index = _as_utc_index(df.index)
    cols = {c.lower(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for name in ("Open", "High", "Low", "Close"):
        if name.lower() not in cols:
            raise ValueError(f"{path} is missing a '{name}' column")
        out[name] = df[cols[name.lower()]].astype(float)
    out["Volume"] = df[cols["volume"]].astype(float) if "volume" in cols else 0.0
    return out.sort_index()


# ═════════════════════════════════════════════════════════════════════════════
#  Data: settled markets (labels)
# ═════════════════════════════════════════════════════════════════════════════

MARKET_COLS = ["ticker", "window_start", "close_time", "strike", "yes", "expiration_value"]


def _market_record(m: dict) -> dict | None:
    ticker = m.get("ticker") or ""
    close  = edge.market_close_time(m)
    strike = edge.extract_strike(m)
    result = (m.get("result") or "").lower()
    if not ticker or close is None or strike is None or result not in ("yes", "no"):
        return None
    if m.get("strike_type") not in edge.ACCEPTED_STRIKE_TYPES:
        return None
    ws = close - timedelta(minutes=WINDOW_MINUTES)
    if ws.minute % 15 or ws.second:
        return None
    return {"ticker": ticker, "window_start": ws, "close_time": close, "strike": strike,
            "yes": int(result == "yes"),
            "expiration_value": edge._to_float(m.get("expiration_value"))}


def _page(endpoint: str, params: dict, max_pages: int = 400) -> list[dict]:
    out, cursor = [], None
    for _ in range(max_pages):
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        data = kalshi_get(endpoint, p)
        rows = data.get("markets") or []
        out.extend(rows)
        cursor = data.get("cursor")
        if not cursor or not rows:
            break
        time.sleep(REQUEST_PAUSE)
    return out


def historical_cutoff() -> datetime | None:
    """Markets settled before this are only on /historical/* endpoints."""
    try:
        d = kalshi_get("/historical/cutoff")
        return parse_time(d.get("market_settled_ts") or d.get("markets_settled_ts"))
    except Exception as e:
        print(f"  KALSHI: /historical/cutoff unavailable ({e}) — querying both tiers")
        return None


def _fetch_markets_range(start: datetime, end: datetime) -> list[dict]:
    base = {"series_ticker": KALSHI_SERIES, "limit": 1000}
    ts   = {"min_close_ts": int(start.timestamp()), "max_close_ts": int(end.timestamp())}
    raw: list[dict] = []
    cutoff = historical_cutoff()

    if cutoff is None or end > cutoff:
        try:
            live = _page("/markets", {**base, **ts, "status": "settled"})
            print(f"  KALSHI: {len(live)} settled markets from the live tier")
            raw += live
        except requests.HTTPError as e:
            print(f"  KALSHI: live market listing failed: {e}")

    if cutoff is None or start < cutoff:
        try:
            hist = _page("/historical/markets", {**base, **ts})
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            if code == 400:     # filters may be mutually exclusive — page by series only
                print("  KALSHI: historical listing rejected time filters; paging by series")
                hist = _page("/historical/markets", base)
            else:
                print(f"  KALSHI: historical market listing failed: {e}")
                hist = []
        print(f"  KALSHI: {len(hist)} markets from the historical tier")
        raw += hist

    recs = [r for r in map(_market_record, raw) if r is not None]
    return [r for r in recs if start <= r["close_time"] <= end]


def _normalise_markets(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=MARKET_COLS)
    df = df.copy()
    df["window_start"] = _as_utc_index(df["window_start"])
    df["close_time"]   = _as_utc_index(df["close_time"])
    df["strike"] = df["strike"].astype(float)
    df["yes"]    = df["yes"].astype(int)
    if "expiration_value" not in df:
        df["expiration_value"] = np.nan
    df["expiration_value"] = pd.to_numeric(df["expiration_value"], errors="coerce")
    df = df.sort_values("window_start").drop_duplicates("ticker", keep="last")
    return df.drop_duplicates("window_start", keep="last").reset_index(drop=True)[MARKET_COLS]


def fetch_kalshi_settled(start: datetime, end: datetime, refresh: bool = False) -> pd.DataFrame:
    """Settled KXBTC15M markets with window_start in [start, end), cached per day."""
    MK_CACHE.mkdir(parents=True, exist_ok=True)
    cacheable_before = _utcnow() - timedelta(hours=6)
    days, d = [], _day_floor(start)
    while d < end:
        days.append(d)
        d += timedelta(days=1)

    frames, missing = [], []
    for day in days:
        path = MK_CACHE / f"{day:%Y-%m-%d}.csv"
        if path.exists() and not refresh:
            frames.append(pd.read_csv(path))
        else:
            missing.append(day)

    if missing:
        lo, hi = min(missing), max(missing) + timedelta(days=1, minutes=WINDOW_MINUTES)
        print(f"  KALSHI: fetching settled markets {lo:%Y-%m-%d} → {hi:%Y-%m-%d}")
        fetched = _normalise_markets(pd.DataFrame(_fetch_markets_range(lo, hi)))
        for day in missing:
            nxt  = day + timedelta(days=1)
            part = fetched[(fetched["window_start"] >= pd.Timestamp(day))
                           & (fetched["window_start"] < pd.Timestamp(nxt))]
            if nxt <= cacheable_before and len(part) >= 80:
                part.to_csv(MK_CACHE / f"{day:%Y-%m-%d}.csv", index=False)
            frames.append(part)

    df = _normalise_markets(pd.concat(frames, ignore_index=True)) if frames else _normalise_markets(pd.DataFrame())
    df = df[(df["window_start"] >= pd.Timestamp(start))
            & (df["window_start"] <= pd.Timestamp(end) - pd.Timedelta(minutes=WINDOW_MINUTES))]
    print(f"  KALSHI: {len(df)} settled markets in range")
    return df.reset_index(drop=True)


def load_markets_csv(path: str) -> pd.DataFrame:
    """Columns: ticker, window_start (or close_time), strike, yes (1/0 or yes/no)[, expiration_value]."""
    df = pd.read_csv(path)
    if "window_start" not in df and "close_time" in df:
        df["window_start"] = _as_utc_index(df["close_time"]) - pd.Timedelta(minutes=WINDOW_MINUTES)
    if "close_time" not in df:
        df["close_time"] = _as_utc_index(df["window_start"]) + pd.Timedelta(minutes=WINDOW_MINUTES)
    if df["yes"].dtype == object:
        df["yes"] = df["yes"].str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    return _normalise_markets(df)


def synthetic_markets(grid: dict, start: datetime, end: datetime) -> pd.DataFrame:
    """
    Labels from Coinbase alone, mimicking the contract: strike = average over the minute
    before the open, settlement = average over the final minute (both as (O+C)/2).
    """
    ws = pd.date_range(pd.Timestamp(start).ceil("15min"),
                       pd.Timestamp(end) - pd.Timedelta(minutes=WINDOW_MINUTES),
                       freq="15min", tz="UTC").as_unit("ns")
    times = grid["times"].as_unit("ns")
    iW = times.get_indexer(ws)
    N  = len(times)
    ok = (iW >= 1) & (iW + WINDOW_MINUTES - 1 < N)
    iW, ws = iW[ok], ws[ok]
    a, b = iW - 1, iW + WINDOW_MINUTES - 1
    ok2 = grid["present"][a] & grid["present"][b]
    iW, ws, a, b = iW[ok2], ws[ok2], a[ok2], b[ok2]
    K = 0.5 * (grid["open"][a] + grid["close_raw"][a])
    X = 0.5 * (grid["open"][b] + grid["close_raw"][b])
    df = pd.DataFrame({"ticker": [f"SYN-{t:%y%m%d%H%M}" for t in ws], "window_start": ws,
                       "close_time": ws + pd.Timedelta(minutes=WINDOW_MINUTES),
                       "strike": K, "yes": (X > K).astype(int), "expiration_value": X})
    print(f"  SYNTHETIC: {len(df)} windows")
    return _normalise_markets(df)


# ═════════════════════════════════════════════════════════════════════════════
#  Data: historical Kalshi quotes (for the market benchmark, blend and backtest)
# ═════════════════════════════════════════════════════════════════════════════

def _parse_candles(ticker: str, candles: list[dict]) -> list[tuple]:
    rows = []
    for c in candles or []:
        ts = edge._to_float(c.get("end_period_ts"))
        if ts is None:
            continue
        yb, ya = c.get("yes_bid") or {}, c.get("yes_ask") or {}
        bid = parse_price(yb.get("close_dollars"), yb.get("close"))
        ask = parse_price(ya.get("close_dollars"), ya.get("close"))
        rows.append((ticker, int(ts), bid, ask))
    return rows


def _fetch_quotes_for(markets: pd.DataFrame, cutoff: datetime | None) -> list[tuple]:
    rows: list[tuple] = []
    if markets.empty:
        return rows
    mk = markets.sort_values("close_time")
    if cutoff is not None:
        cut = pd.Timestamp(cutoff)
        live, hist = mk[mk["close_time"] >= cut], mk[mk["close_time"] < cut]
    else:
        live, hist = mk, mk.iloc[0:0]

    def _single(t, ws, ct, historical):
        params = {"start_ts": int(ws.timestamp()) - 120, "end_ts": int(ct.timestamp()) + 60,
                  "period_interval": 1}
        ep = (f"/historical/markets/{t}/candlesticks" if historical
              else f"/series/{KALSHI_SERIES}/markets/{t}/candlesticks")
        try:
            return _parse_candles(t, kalshi_get(ep, params).get("candlesticks"))
        except requests.HTTPError as e:
            if not historical and e.response is not None and e.response.status_code == 404:
                return _single(t, ws, ct, True)   # archived since the cutoff was read
            return []

    # Group consecutive markets so that (#tickers × minutes spanned) stays under the
    # batch endpoint's candle cap — gaps between markets widen the span.
    chunks, cur = [], []
    for r in live.itertuples(index=False):
        trial = cur + [r]
        span = (max(x.close_time for x in trial) - min(x.window_start for x in trial)
                ).total_seconds() / 60 + 4
        if cur and (len(trial) > QUOTE_BATCH_MAX or len(trial) * span > QUOTE_BATCH_CANDLES):
            chunks.append(cur)
            trial = [r]
        cur = trial
    if cur:
        chunks.append(cur)

    global _batch_ok
    for chunk_rows in chunks:
        chunk = pd.DataFrame(chunk_rows, columns=live.columns)
        got: dict[str, list] = {}
        if _batch_ok:
            params = {"market_tickers": ",".join(chunk["ticker"]),
                      "start_ts": int(chunk["window_start"].min().timestamp()) - 120,
                      "end_ts": int(chunk["close_time"].max().timestamp()) + 60,
                      "period_interval": 1}
            try:
                data = kalshi_get("/markets/candlesticks", params)
                for entry in data.get("markets") or []:
                    t = entry.get("market_ticker") or entry.get("ticker")
                    got[t] = _parse_candles(t, entry.get("candlesticks"))
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else "?"
                print(f"  QUOTES: batch candlestick endpoint rejected the request ({code}); "
                      f"using per-market requests for the rest of this run")
                _batch_ok = False
            time.sleep(REQUEST_PAUSE)
        for r in chunk.itertuples(index=False):
            if got.get(r.ticker):
                rows += got[r.ticker]
            else:
                rows += _single(r.ticker, r.window_start, r.close_time, False)
                time.sleep(REQUEST_PAUSE)
    for r in hist.itertuples(index=False):
        rows += _single(r.ticker, r.window_start, r.close_time, True)
        time.sleep(REQUEST_PAUSE)
    return rows


def fetch_market_quotes(markets: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """1-min YES bid/ask closes for each market, cached per day."""
    QT_CACHE.mkdir(parents=True, exist_ok=True)
    cacheable_before = pd.Timestamp(_utcnow() - timedelta(hours=6))
    cutoff = None
    frames = []
    by_day = markets.groupby(markets["window_start"].dt.floor("D"))
    todo = []
    for day, part in by_day:
        path = QT_CACHE / f"{day:%Y-%m-%d}.csv"
        if path.exists() and not refresh:
            frames.append(pd.read_csv(path))
        else:
            todo.append((day, part))
    if todo:
        cutoff = historical_cutoff()
        print(f"  QUOTES: fetching Kalshi 1-min candles for {sum(len(p) for _, p in todo)} "
              f"markets over {len(todo)} day(s) ...")
    for day, part in todo:
        rows = _fetch_quotes_for(part, cutoff)
        df = pd.DataFrame(rows, columns=["ticker", "ts", "bid", "ask"])
        complete = day + pd.Timedelta(days=1) <= cacheable_before
        if complete and df["ticker"].nunique() >= 0.8 * len(part):
            df.to_csv(QT_CACHE / f"{day:%Y-%m-%d}.csv", index=False)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["ticker", "ts", "bid", "ask"])
    q = pd.concat(frames, ignore_index=True)
    q["ts"] = _as_utc_index(pd.to_datetime(q["ts"], unit="s", utc=True)
                            if np.issubdtype(q["ts"].dtype, np.number) else q["ts"])
    return q.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)


def load_quotes_csv(path: str) -> pd.DataFrame:
    """Columns: ticker, ts (ISO or unix seconds = end of the 1-min candle), bid, ask."""
    q = pd.read_csv(path)
    ts = q["ts"]
    q["ts"] = _as_utc_index(pd.to_datetime(ts, unit="s", utc=True)
                            if np.issubdtype(ts.dtype, np.number) else ts)
    for c in ("bid", "ask"):
        q[c] = [parse_price(v) for v in q[c]]
    return q.sort_values("ts").reset_index(drop=True)


def attach_quotes(base: pd.DataFrame, quotes: pd.DataFrame | None) -> pd.DataFrame:
    """Add bid/ask/mid as of each sample's decision minute (≤150 s stale)."""
    out = base.copy()
    out["bid"] = np.nan
    out["ask"] = np.nan
    if quotes is None or quotes.empty:
        out["mid"] = np.nan
        return out
    left = out[["ticker", "sample_ts"]].copy()
    left["_row"] = np.arange(len(left))
    left["sample_ts"] = left["sample_ts"].astype("datetime64[ns, UTC]")
    right = quotes[["ticker", "ts", "bid", "ask"]].copy()
    right["ts"] = right["ts"].astype("datetime64[ns, UTC]")
    m = pd.merge_asof(left.sort_values("sample_ts"), right.sort_values("ts"),
                      left_on="sample_ts", right_on="ts", by="ticker",
                      direction="backward", tolerance=pd.Timedelta(seconds=150))
    m = m.sort_values("_row")
    bid, ask = m["bid"].to_numpy(float), m["ask"].to_numpy(float)
    good = np.isfinite(bid) & np.isfinite(ask) & (bid < ask)
    out["bid"] = np.where(good, bid, np.nan)
    out["ask"] = np.where(good, ask, np.nan)
    out["mid"] = 0.5 * (out["bid"] + out["ask"])
    return out


# ═════════════════════════════════════════════════════════════════════════════
#  Samples (mirror live exactly)
# ═════════════════════════════════════════════════════════════════════════════

def build_sample_base(grid: dict, markets: pd.DataFrame,
                      entry_minutes=ENTRY_MINUTES) -> pd.DataFrame:
    """
    One row per (market, entry minute m). Live decides at W+m:0x using the candles
    complete by then (last one = W+m−1) and spot ≈ that candle's close; τ is the time
    left to close_time; open_avg = (O+C)/2 of the candle at W−1.
    """
    times = grid["times"].as_unit("ns")
    N = len(times)
    ws = pd.DatetimeIndex(markets["window_start"]).as_unit("ns")
    iW_m = times.get_indexer(ws)
    E = len(entry_minutes)
    iW = np.repeat(iW_m, E)
    m  = np.tile(np.asarray(entry_minutes), len(markets))
    n  = iW + m - 1
    ok = (iW >= 1) & (n < N) & (n > 0)
    n_safe, iW_safe = np.where(ok, n, 0), np.where(ok, iW, 1)
    ok &= grid["present"][n_safe]
    prev = iW_safe - 1
    open_avg = np.where(grid["present"][prev],
                        0.5 * (grid["open"][prev] + grid["close_raw"][prev]), np.nan)
    rep = lambda col: np.repeat(markets[col].to_numpy(), E)  # noqa: E731
    base = pd.DataFrame({
        "ticker": rep("ticker"),
        "window_start": np.repeat(ws, E),
        "minute": m,
        "n_idx": n_safe,
        "iW": iW_safe,
        "spot": grid["close"][n_safe],
        "strike": rep("strike").astype(float),
        "tau": WINDOW_MINUTES - m - DECISION_LAG_MINUTES,
        "open_avg": open_avg,
        "yes": rep("yes").astype(int),
        "expiration_value": rep("expiration_value").astype(float),
    })[ok].reset_index(drop=True)
    base["window_start"] = _as_utc_index(base["window_start"])
    base["sample_ts"] = base["window_start"] + pd.to_timedelta(base["minute"], unit="min")
    return base


def compute_inputs(grid: dict, base: pd.DataFrame, params: dict, cache: dict | None = None) -> dict:
    """Vectorised model inputs for every sample under a given parameter set."""
    key = (tuple(params["seasonal"]), params["har"]["logv_floor"])
    if cache is not None and cache.get("key") == key:
        d, cums = cache["d"], cache["cums"]
    else:
        d = deseasonalised_sq_returns(grid, params["seasonal"])
        cums = cumulative_sums(d, grid["r_ok"])
        if cache is not None:
            cache.update(key=key, d=d, cums=cums)
    feats, good = har_log_features(d, grid["r_ok"], base["n_idx"].to_numpy(),
                                   params["har"]["logv_floor"], cums)
    logv = forecast_logv(feats, params)
    f_target = np.asarray(params["seasonal"])[grid["bins"][base["iW"].to_numpy()]]
    strike = base["strike"].to_numpy()
    return {
        "lm": np.log(base["spot"].to_numpy() / strike),
        "b_open": open_basis(strike, base["open_avg"].to_numpy()),
        "logv": logv, "f_target": f_target, "tau": base["tau"].to_numpy(),
        "good": good & np.isfinite(logv), "feats": feats,
    }


def predict_from_inputs(inp: dict, params: dict, mask=None) -> np.ndarray:
    sel = slice(None) if mask is None else mask
    return model_prob(inp["lm"][sel], inp["b_open"][sel], inp["logv"][sel],
                      inp["f_target"][sel], inp["tau"][sel], params)


# ═════════════════════════════════════════════════════════════════════════════
#  Metrics
# ═════════════════════════════════════════════════════════════════════════════

def log_loss(y, p) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(y, p, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = np.clip((np.asarray(p) * n_bins).astype(int), 0, n_bins - 1)
    table, ece = [], 0.0
    for i in range(n_bins):
        mask = bins == i
        if not mask.any():
            continue
        pred, real = float(np.mean(p[mask])), float(np.mean(y[mask]))
        ece += mask.mean() * abs(pred - real)
        table.append({"bin": f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}", "n": int(mask.sum()),
                      "pred": round(pred, 4), "real": round(real, 4)})
    return float(ece), table


def score(y, p) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ece, _ = reliability(y, p)
    return {"log_loss": round(log_loss(y, p), 6), "brier": round(brier(y, p), 6),
            "ece": round(ece, 6), "n": int(len(y))}


def breakdown(y, p, groups, labels=None) -> list[dict]:
    out = []
    keys = labels if labels is not None else sorted(set(groups))
    for g in keys:
        mask = groups == g
        if mask.sum() < 30:
            continue
        s = score(y[mask], p[mask])
        s["group"] = str(g)
        s["mean_pred"] = round(float(np.mean(p[mask])), 4)
        s["realized"] = round(float(np.mean(y[mask])), 4)
        out.append(s)
    return out


# ═════════════════════════════════════════════════════════════════════════════
#  Fitting
# ═════════════════════════════════════════════════════════════════════════════

def fit_seasonality(grid: dict, mask: np.ndarray) -> list[float]:
    """
    Volatility profile by US-Eastern quarter-hour × weekday/weekend, mean 1 over time.

    Intraday *shape*: each |1-min return| is divided by its own US-Eastern calendar day's
    mean |r| before averaging per bin, so a few high-vol days can't dominate a bin.
    Day-type *level*: the weekend/weekday ratio comes separately from the geometric mean
    of daily levels (per-day normalisation would otherwise erase it).
    Light smoothing: neighbouring quarter-hours are blended in proportion to each bin's
    sampling noise, so sharp features with real support (e.g. the 09:30 ET open) survive.
    """
    present = grid["present"]
    strict = grid["r_ok"] & present & np.concatenate([[False], present[:-1]]) & mask
    absr, bins = np.abs(grid["r"]), grid["bins"]
    et = grid["times"].tz_convert("America/New_York")
    day = np.asarray((et.year * 400 + et.dayofyear))       # ET calendar-day key
    weekend_bin = bins >= 96

    uday, dinv = np.unique(day, return_inverse=True)
    dsum = np.bincount(dinv[strict], weights=absr[strict], minlength=len(uday))
    dcnt = np.bincount(dinv[strict], minlength=len(uday))
    dlevel = np.where(dcnt >= 1000, dsum / np.maximum(dcnt, 1), np.nan)
    lvl = dlevel[dinv]
    use = strict & np.isfinite(lvl) & (lvl > 0)
    z = np.where(use, absr / np.where(use, lvl, 1.0), 0.0)

    sums = np.bincount(bins[use], weights=z[use], minlength=N_SEASON_BINS)
    sq   = np.bincount(bins[use], weights=z[use] ** 2, minlength=N_SEASON_BINS)
    cnts = np.bincount(bins[use], minlength=N_SEASON_BINS).astype(float)
    mean = np.where(cnts >= 50, sums / np.maximum(cnts, 1), np.nan)
    se2  = np.where(cnts >= 50, (sq / np.maximum(cnts, 1) - mean ** 2) / np.maximum(cnts, 1), np.nan)

    # Day-type levels (geometric mean of daily mean |r|)
    dtype_weekend = np.zeros(len(uday), bool)
    first_idx = np.unique(dinv, return_index=True)[1]
    dtype_weekend[np.arange(len(uday))] = weekend_bin[first_idx]
    lv_wd = dlevel[np.isfinite(dlevel) & ~dtype_weekend]
    lv_we = dlevel[np.isfinite(dlevel) & dtype_weekend]
    ratio = (math.exp(np.mean(np.log(lv_we)) - np.mean(np.log(lv_wd)))
             if len(lv_we) >= 3 and len(lv_wd) >= 3 else 1.0)

    out = np.empty(N_SEASON_BINS)
    for start, level in ((0, 1.0), (96, ratio)):
        m, s2 = mean[start:start + 96].copy(), se2[start:start + 96].copy()
        if not np.isfinite(m).any():
            out[start:start + 96] = level ** 2
            continue
        m = np.where(np.isfinite(m), m, np.nanmean(m))
        s2 = np.where(np.isfinite(s2), s2, np.nanmax(s2))
        nb = 0.5 * (np.roll(m, 1) + np.roll(m, -1))
        dev2 = np.maximum((m - nb) ** 2 - 1.5 * s2, 0.0)   # excess over sampling noise
        k = dev2 / (dev2 + s2)
        shape = k * m + (1 - k) * nb
        shape /= shape.mean()
        out[start:start + 96] = (level * shape) ** 2
    w = cnts / max(cnts.sum(), 1)
    out /= float((out * w).sum())
    return np.clip(out, 0.1, 10.0).round(6).tolist()


def fit_har(grid: dict, d: np.ndarray, fit_end_idx: int) -> dict:
    """ln(mean d over the next 15 min) on ln(mean d over each lookback); slopes ≥ 0."""
    ok = grid["r_ok"]
    cums = cumulative_sums(d, ok)
    cs, cn = cums
    floor = float(max(1e-14, 1e-3 * np.mean(d[ok])))
    hi = min(fit_end_idx, len(d)) - HAR_HORIZON - 1
    idx = np.arange(max(HAR_LOOKBACKS) + 1, max(hi, max(HAR_LOOKBACKS) + 2), HAR_STEP_MINUTES)
    feats, good = har_log_features(d, ok, idx, floor, cums)
    t0, t1 = idx + 1, idx + 1 + HAR_HORIZON
    tcnt = cn[t1] - cn[t0]
    good &= tcnt >= HAR_HORIZON - 2
    y = np.log(np.maximum((cs[t1] - cs[t0]) / np.maximum(tcnt, 1), floor))
    X = np.column_stack([np.ones(int(good.sum())), feats[good]])
    k = len(HAR_LOOKBACKS)
    res = lsq_linear(X, y[good], bounds=([-np.inf] + [0.0] * k, [np.inf] + [3.0] * k))
    resid = y[good] - X @ res.x
    r2 = 1 - resid.var() / y[good].var()
    return {"c0": float(res.x[0]), "w": [float(x) for x in res.x[1:]], "logv_floor": floor,
            "r2": round(float(r2), 4), "n": int(good.sum()),
            "resid_sd": round(float(resid.std()), 4)}


def _link_from_theta(th) -> dict:
    return {"scale": float(math.exp(th[0])), "rho": float(th[1]), "beta": float(th[2] * 1e-4),
            "noise_sd": float(math.exp(th[3])), "gamma": float(th[4]),
            "nu": float(2.0 + math.exp(th[5])), "tau_ref": edge.TAU_REF}


def fit_link(inp: dict, y: np.ndarray, mask: np.ndarray, rho_free: bool = True) -> dict:
    """Maximum-likelihood fit of the probability link on the real settled outcomes."""
    sub = {k: v[mask] for k, v in inp.items() if k in ("lm", "b_open", "logv", "f_target", "tau")}
    ys = y[mask].astype(float)

    def loss(th):
        p = model_prob(sub["lm"], sub["b_open"], sub["logv"], sub["f_target"], sub["tau"],
                       {"link": _link_from_theta(th)})
        return log_loss(ys, p)

    bounds = [(math.log(0.3), math.log(3.0)),
              (-0.5, 1.5) if rho_free else (0.0, 0.0),
              (-10.0, 10.0),                              # β in bps
              (math.log(1e-6), math.log(3e-3)),
              (-0.6, 0.6),
              (math.log(0.3), math.log(100.0))]
    best = None
    for nu0, sb0 in ((4.0, 1e-4), (1.0, 3e-5), (12.0, 3e-4)):
        x0 = [0.0, 0.5 if rho_free else 0.0, 0.0, math.log(sb0), 0.0, math.log(nu0)]
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 300, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    link = _link_from_theta(best.x)
    link["train_log_loss"] = round(float(best.fun), 6)
    return link


def fit_blend(p_model: np.ndarray, mid: np.ndarray, y: np.ndarray) -> dict:
    lm = logit(np.clip(p_model, EPS, 1 - EPS))
    lq = logit(np.clip(mid, 0.01, 0.99))
    yy = y.astype(float)

    def loss(th):
        return log_loss(yy, expit(th[0] * lm + th[1] * lq + th[2]))

    res = minimize(loss, [1.0, 0.0, 0.0], method="L-BFGS-B",
                   bounds=[(0.0, 3.0), (-0.5, 3.0), (-1.0, 1.0)])
    return {"enabled": False, "a": float(res.x[0]), "c": float(res.x[1]), "b": float(res.x[2])}


def fit_params(grid: dict, base: pd.DataFrame, fit_end: pd.Timestamp,
               with_blend: bool, labels: str, season_mode: str = "et_profile") -> tuple[dict, dict]:
    """Fit seasonal → HAR → link (→ blend) using only data before fit_end."""
    times = grid["times"]
    fit_end_idx = int(times.searchsorted(fit_end))
    in_fit = np.arange(len(times)) < fit_end_idx

    seasonal = ([1.0] * N_SEASON_BINS if season_mode == "flat"
                else fit_seasonality(grid, in_fit))
    d = deseasonalised_sq_returns(grid, seasonal)
    har = fit_har(grid, d, fit_end_idx)
    params = {
        "model": MODEL_NAME, "seasonal": seasonal, "season_mode": season_mode,
        "har": {k: har[k] for k in ("c0", "w", "logv_floor")},
        "link": dict(edge.DEFAULT_CALIBRATION["link"]),
        "regime_edges": list(edge.DEFAULT_CALIBRATION["regime_edges"]),
        "market_blend": dict(edge.DEFAULT_CALIBRATION["market_blend"]),
    }
    train = base[base["window_start"] < fit_end].reset_index(drop=True)
    inp = compute_inputs(grid, train, params)
    y = train["yes"].to_numpy()
    mask = inp["good"]
    rho_free = labels != "synthetic" and float(np.std(inp["b_open"][mask])) > 1e-7
    link = fit_link(inp, y, mask, rho_free=rho_free)
    params["link"] = {k: v for k, v in link.items() if k != "train_log_loss"}

    log_sig = 0.5 * (inp["logv"][mask] + np.log(inp["f_target"][mask]))
    edges = np.quantile(log_sig, [0.2, 0.4, 0.6, 0.8])
    if np.all(np.diff(edges) > 0):
        params["regime_edges"] = [float(e) for e in edges]

    info = {"har": har, "train_log_loss": link["train_log_loss"],
            "n_train_rows": int(mask.sum()), "n_train_markets": int(train["ticker"].nunique()),
            "rho_free": rho_free}
    if with_blend and "mid" in train:
        p = predict_from_inputs(inp, params)
        qm = mask & np.isfinite(train["mid"].to_numpy())
        if qm.sum() >= 2000:
            params["market_blend"] = fit_blend(p[qm], train["mid"].to_numpy()[qm], y[qm])
            info["blend_train_rows"] = int(qm.sum())
    return validate_calibration({**params, "fitted": True, "version": "tmp"}), info


# ═════════════════════════════════════════════════════════════════════════════
#  Backtest of the live edge rule on historical quotes
# ═════════════════════════════════════════════════════════════════════════════

def backtest_edge_rule(df: pd.DataFrame, prob: np.ndarray) -> dict:
    """
    First qualifying minute per market, filled at the IOC limit (touch ± SLIPPAGE)
    with the taker fee — the same thresholds and guards as edge.get_signal().
    Optimistic: 1-min candle closes can be stale and fills ignore depth.
    """
    bid, ask, y = df["bid"].to_numpy(), df["ask"].to_numpy(), df["yes"].to_numpy(float)
    have = np.isfinite(bid) & np.isfinite(ask)
    if have.sum() == 0:
        return {"n_trades": 0, "note": "no quotes"}
    lb = np.minimum(ask + edge.SLIPPAGE, 0.99)
    ls = np.maximum(bid - edge.SLIPPAGE, 0.01)
    fb, fs = edge.TAKER_FEE_RATE * lb * (1 - lb), edge.TAKER_FEE_RATE * ls * (1 - ls)
    net_buy, net_sell = prob - lb - fb, ls - prob - fs
    spread = ask - bid
    quote_ok = have & (bid >= edge.MIN_QUOTE_PRICE) & (ask <= edge.MAX_QUOTE_PRICE)
    buy_ok = quote_ok & (net_buy >= edge.MIN_NET_EDGE_BUY) & (spread <= edge.MAX_SPREAD_BUY)
    sell_ok = (quote_ok & (net_sell >= edge.MIN_NET_EDGE_SELL) & (bid >= edge.SELL_MIN_BID)
               & (spread <= edge.SELL_MAX_SPREAD))
    take_buy = buy_ok & (~sell_ok | (net_buy >= net_sell))
    take = take_buy | sell_ok
    pnl  = np.where(take_buy, y - lb - fb, ls - y - fs)
    pred = np.where(take_buy, net_buy, net_sell)

    t = pd.DataFrame({"ticker": df["ticker"].to_numpy(), "minute": df["minute"].to_numpy(),
                      "take": take, "buy": take_buy, "pnl": pnl, "pred": pred,
                      "day": df["window_start"].dt.floor("D").to_numpy()})
    t = t[t["take"]].sort_values(["ticker", "minute"]).groupby("ticker").head(1)
    n = len(t)
    days = max(df["window_start"].dt.floor("D").nunique(), 1)
    out = {"n_trades": n, "trades_per_day": round(n / days, 2),
           "markets_with_quotes": int(df.loc[have, "ticker"].nunique())}
    if n:
        sd = float(t["pnl"].std(ddof=1)) if n > 1 else float("nan")
        out.update(win_rate=round(float((t["pnl"] > 0).mean()), 4),
                   mean_pred_edge=round(float(t["pred"].mean()), 4),
                   mean_pnl_per_contract=round(float(t["pnl"].mean()), 4),
                   t_stat=round(float(t["pnl"].mean() / sd * math.sqrt(n)), 2) if n > 1 and sd > 0 else None,
                   total_pnl_per_contract=round(float(t["pnl"].sum()), 2),
                   n_buy=int(t["buy"].sum()), n_sell=int((~t["buy"]).sum()))
    return out


# ═════════════════════════════════════════════════════════════════════════════
#  Consistency check: calibration path == live path
# ═════════════════════════════════════════════════════════════════════════════

def consistency_check(bars: pd.DataFrame, grid: dict, base: pd.DataFrame, params: dict,
                      n: int = 20) -> int:
    inp = compute_inputs(grid, base, params)
    idx = np.flatnonzero(inp["good"])
    if len(idx) == 0:
        raise AssertionError("no valid samples to check")
    rng = np.random.default_rng(0)
    pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
    p_vec = predict_from_inputs(inp, params)
    times = grid["times"]
    for i in pick:
        r = base.iloc[i]
        t_last = times[int(r.n_idx)]
        hist = bars[(bars.index <= t_last)
                    & (bars.index > t_last - pd.Timedelta(minutes=HISTORY_MINUTES + 30))]
        feat = edge.compute_live_features(hist, r.window_start, params)
        p_live = float(model_prob(math.log(r.spot / r.strike),
                                  float(open_basis(r.strike, feat["open_avg"])),
                                  feat["logv"], feat["f_target"], r.tau, params))
        if not feat["features_ok"] or abs(p_live - p_vec[i]) > 1e-9:
            raise AssertionError(f"calibration/live mismatch at {r.ticker} m={r.minute}: "
                                 f"vectorised {p_vec[i]:.10f} vs live {p_live:.10f}")
    return len(pick)


# ═════════════════════════════════════════════════════════════════════════════
#  Orchestration
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_params(grid, df, params, cache=None) -> tuple[np.ndarray, np.ndarray]:
    inp = compute_inputs(grid, df, params, cache)
    return predict_from_inputs(inp, params), inp["good"]


def run_calibration(
    start: datetime,
    end: datetime,
    labels: str = "kalshi",
    holdout_days: float = 7,
    bars_csv: str | None = None,
    markets_csv: str | None = None,
    quotes_csv: str | None = None,
    use_quotes: bool = True,
    use_blend: bool = True,
    final_refit: bool = True,
    refresh_cache: bool = False,
) -> dict:
    """
    Fit on [start, end − holdout), score on [end − holdout, end) against the currently
    deployed parameters and Kalshi's own prices, then (optionally) refit on everything
    for deployment. Returns a result dict; nothing is deployed here.
    """
    print(f"\nCALIBRATION  {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC  labels={labels}  "
          f"holdout={holdout_days}d")
    bar_start = start - timedelta(days=2)       # 1440-min HAR lookback for the first windows
    bars = load_bars_csv(bars_csv) if bars_csv else load_coinbase_1m(bar_start, end, refresh_cache)
    bars = bars[(bars.index >= pd.Timestamp(bar_start)) & (bars.index < pd.Timestamp(end))]
    if len(bars) < 3 * 1440:
        raise RuntimeError(f"only {len(bars)} 1-min bars in range")
    grid = prepare_minute_grid(bars)
    print(f"  BARS: {len(bars)} 1-min bars  {bars.index[0]} → {bars.index[-1]}  "
          f"(grid {len(grid['times'])}, {100 * grid['present'].mean():.2f}% present)")

    if markets_csv:
        markets = load_markets_csv(markets_csv)
    elif labels == "kalshi":
        markets = fetch_kalshi_settled(start, end, refresh_cache)
        if len(markets) < 200:
            raise RuntimeError(f"only {len(markets)} settled Kalshi markets — retry with "
                               f"--labels synthetic or check API access")
    elif labels == "synthetic":
        markets = synthetic_markets(grid, start, end)
    else:
        raise ValueError(f"unknown labels mode {labels!r}")
    markets = markets[(markets["window_start"] >= pd.Timestamp(start))
                      & (markets["window_start"] < pd.Timestamp(end))].reset_index(drop=True)

    base = build_sample_base(grid, markets)
    quotes = None
    if quotes_csv:
        quotes = load_quotes_csv(quotes_csv)
    elif use_quotes and labels == "kalshi" and not markets_csv:
        try:
            quotes = fetch_market_quotes(markets, refresh_cache)
        except Exception as e:
            print(f"  QUOTES: unavailable ({type(e).__name__}: {e}) — skipping market comparison")
    base = attach_quotes(base, quotes)
    q_cov = float(np.isfinite(base["mid"]).mean())
    print(f"  SAMPLES: {len(base)} rows from {base['ticker'].nunique()} markets  "
          f"(quote coverage {q_cov:.0%})")

    holdout_start = pd.Timestamp(end) - pd.Timedelta(days=holdout_days)
    train_mask = (base["window_start"] < holdout_start).to_numpy()
    n_tr = base.loc[train_mask, "ticker"].nunique()
    n_ho = base.loc[~train_mask, "ticker"].nunique()
    if n_tr < MIN_TRAIN_MARKETS or n_ho < MIN_HOLDOUT_MARKETS:
        raise RuntimeError(f"split too small: train={n_tr} markets, holdout={n_ho} "
                           f"(need ≥{MIN_TRAIN_MARKETS}/{MIN_HOLDOUT_MARKETS})")
    print(f"  SPLIT: train {n_tr} markets / holdout {n_ho} markets (holdout from {holdout_start})")

    with_blend = use_blend and q_cov > 0.2
    hold = base[~train_mask].reset_index(drop=True)
    y_h = hold["yes"].to_numpy()

    # Seasonality: the ET profile is the default; a flat profile replaces it only if it
    # clearly wins out of sample (guards against a badly estimated profile).
    cand, cand_info = fit_params(grid, base, holdout_start, with_blend, labels, "et_profile")
    flat, flat_info = fit_params(grid, base, holdout_start, with_blend, labels, "flat")
    p_s, g_s = evaluate_params(grid, hold, cand)
    p_f, g_f = evaluate_params(grid, hold, flat)
    both_sf = g_s & g_f
    ll_s, ll_f = log_loss(y_h[both_sf], p_s[both_sf]), log_loss(y_h[both_sf], p_f[both_sf])
    season_mode = "flat" if ll_f < ll_s - SEASON_MIN_GAIN else "et_profile"
    if season_mode == "flat":
        cand, cand_info = flat, flat_info
    cand_info["season_choice"] = {"et_profile": round(ll_s, 6), "flat": round(ll_f, 6),
                                  "chosen": season_mode}
    p_h, good_h = (p_f, g_f) if season_mode == "flat" else (p_s, g_s)
    ev = good_h
    cand_model_score = score(y_h[ev], p_h[ev])

    # Market benchmark and blend decision, on holdout rows with quotes
    mid_h = hold["mid"].to_numpy()
    qrows = ev & np.isfinite(mid_h)
    market_cmp = None
    blend_on = False
    if qrows.sum() >= 500:
        market_cmp = {"market_mid": score(y_h[qrows], np.clip(mid_h[qrows], 0.01, 0.99)),
                      "model_same_rows": score(y_h[qrows], p_h[qrows])}
        if with_blend and cand["market_blend"]["a"] is not None:
            on = dict(cand, market_blend={**cand["market_blend"], "enabled": True})
            pb = edge.blend_prob(p_h[qrows], mid_h[qrows], on)
            market_cmp["blend_same_rows"] = score(y_h[qrows], pb)
            gain = market_cmp["model_same_rows"]["log_loss"] - market_cmp["blend_same_rows"]["log_loss"]
            blend_on = bool(gain >= BLEND_MIN_GAIN)
            market_cmp["blend_gain"] = round(gain, 6)
    cand["market_blend"]["enabled"] = blend_on

    # Final probability as live will compute it (blend where quotes exist)
    p_final_h = p_h.copy()
    if blend_on:
        p_final_h[qrows] = edge.blend_prob(p_h[qrows], mid_h[qrows], cand)
    cand_score = score(y_h[ev], p_final_h[ev])
    _, rel_table = reliability(y_h[ev].astype(float), p_final_h[ev])

    # Currently deployed parameters on the same holdout rows. If they were fitted on data
    # that overlaps this holdout (e.g. refits more often than the holdout length), the
    # comparison would flatter them, so it is reported but not used as a gate.
    current = edge.load_calibration(force=True)
    cur_score = None
    cur_fit_end = None
    rng_key = "holdout_range" if current.get("deployed_from") == "full-refit" else "train_range"
    if current.get(rng_key):
        cur_fit_end = parse_time(str(current[rng_key][-1]).replace(" ", "T"))
    current_overlap = bool(cur_fit_end is not None and cur_fit_end >= holdout_start.to_pydatetime())
    if current.get("fitted"):
        p_c, good_c = evaluate_params(grid, hold, current)
        if current["market_blend"]["enabled"]:
            qc = np.isfinite(mid_h)
            p_c[qc] = edge.blend_prob(p_c[qc], mid_h[qc], current)
        both = ev & good_c
        cur_score = score(y_h[both], p_c[both])
        cand_on_same = score(y_h[both], p_final_h[both])
    else:
        cand_on_same = cand_score

    # Breakdowns, backtest, basis diagnostics
    by_minute = breakdown(y_h[ev].astype(float), p_final_h[ev], hold["minute"].to_numpy()[ev],
                          list(ENTRY_MINUTES))
    inp_h = compute_inputs(grid, hold, cand)
    log_sig = 0.5 * (inp_h["logv"] + np.log(inp_h["f_target"]))
    regimes = np.array([edge.vol_bucket(v, cand) for v in log_sig])
    by_regime = breakdown(y_h[ev].astype(float), p_final_h[ev], regimes[ev], VOL_BUCKET_LABELS)
    bt = backtest_edge_rule(hold[ev].reset_index(drop=True), p_final_h[ev]) if qrows.sum() else None
    basis = basis_diagnostics(grid, markets)

    n_checked = consistency_check(bars, grid, hold[ev].reset_index(drop=True), cand)
    print(f"  CONSISTENCY: {n_checked} samples replayed through the live code path — identical")

    # Deployable parameters: refit on everything (incl. holdout) unless disabled
    deploy, final_info = cand, None
    if final_refit:
        full, final_info = fit_params(grid, base, pd.Timestamp(end) + pd.Timedelta(minutes=1),
                                      with_blend and blend_on, labels, season_mode)
        full["market_blend"]["enabled"] = blend_on
        drift = {k: round(full["link"][k] - cand["link"][k], 6)
                 for k in ("scale", "rho", "beta", "noise_sd", "gamma", "nu")}
        rel_scale = abs(full["link"]["scale"] / cand["link"]["scale"] - 1)
        if rel_scale <= 0.10 and abs(drift["rho"]) <= 0.3:
            deploy = full
        final_info["drift_vs_validated"] = drift
        final_info["used"] = deploy is full

    now = _utcnow()
    meta = {
        "version": f"fit-{now:%Y%m%dT%H%M%SZ}",
        "fitted": True,
        "fitted_at": now.isoformat(),
        "labels": labels,
        "train_range": [str(base.loc[train_mask, "window_start"].min()),
                        str(base.loc[train_mask, "window_start"].max())],
        "holdout_range": [str(hold["window_start"].min()), str(hold["window_start"].max())],
        "deployed_from": "full-refit" if deploy is not cand else "train-only",
        "holdout_metrics": {"candidate": cand_score, "candidate_model_only": cand_model_score,
                            "current": cur_score, "current_version": current["version"],
                            "market": market_cmp},
        "har_fit": cand_info["har"],
    }
    deploy = validate_calibration({**deploy, **meta})
    validated = validate_calibration({**cand, **meta, "deployed_from": "train-only"})

    return {
        "candidate": deploy, "validated": validated, "current": current,
        "candidate_score": cand_on_same, "candidate_score_all": cand_score,
        "candidate_model_score": cand_model_score, "current_score": cur_score,
        "market": market_cmp, "reliability": rel_table, "by_minute": by_minute,
        "by_regime": by_regime, "backtest": bt, "basis": basis, "fit_info": cand_info,
        "final_info": final_info, "n_train_markets": n_tr, "n_holdout_markets": n_ho,
        "consistency_checked": n_checked, "markets": markets, "current_overlap": current_overlap,
        "holdout_start": holdout_start.to_pydatetime(),
    }


def basis_diagnostics(grid: dict, markets: pd.DataFrame) -> dict | None:
    """Coinbase vs Kalshi's own reference values (needs expiration_value)."""
    if markets.empty:
        return None
    times = grid["times"].as_unit("ns")
    ws = pd.DatetimeIndex(markets["window_start"]).as_unit("ns")
    iW = times.get_indexer(ws)
    N = len(times)
    a, b = iW - 1, iW + WINDOW_MINUTES - 1
    ok = (iW >= 1) & (b < N)
    a, b = np.where(ok, a, 0), np.where(ok, b, 0)
    ok &= grid["present"][a] & grid["present"][b]
    open_cb = 0.5 * (grid["open"][a] + grid["close_raw"][a])
    settle_cb = 0.5 * (grid["open"][b] + grid["close_raw"][b])
    K = markets["strike"].to_numpy(float)
    X = markets["expiration_value"].to_numpy(float)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        bo = (np.log(K) - np.log(open_cb)) * 1e4
        bs = (np.log(X) - np.log(settle_cb)) * 1e4
    for name, v in (("strike_vs_coinbase_bps", bo), ("settle_vs_coinbase_bps", bs)):
        v = v[ok & np.isfinite(v)]
        if len(v) >= 50:
            med = float(np.median(v))
            out[name] = {"median": round(med, 2),
                         "robust_sd": round(float(1.4826 * np.median(np.abs(v - med))), 2),
                         "n": int(len(v))}
    xv = np.isfinite(X)
    if xv.sum() >= 50:
        agree = ((X[xv] > K[xv]).astype(int) == markets["yes"].to_numpy()[xv]).mean()
        out["label_consistency"] = round(float(agree), 4)
    return out or None


# ═════════════════════════════════════════════════════════════════════════════
#  Gates, deployment, reporting
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_gates(result: dict, max_degradation: float = DEFAULT_GATES["max_degradation"],
                   max_ece: float = DEFAULT_GATES["max_ece"],
                   max_scale_jump: float = DEFAULT_GATES["max_scale_jump"]) -> dict:
    cand, cur = result["candidate"], result["current"]
    cs, cu = result["candidate_score"], result["current_score"]
    gates = {}
    if cu is None:
        gates["vs_current"] = {"pass": True, "detail": f"no fitted current params "
                                                         f"('{cur.get('version')}') — nothing to beat"}
        jump = 0.0
    elif result.get("current_overlap"):
        gates["vs_current"] = {"pass": True, "detail": "current params were fitted on part of this "
                                                         "holdout — not a fair comparison, skipped"}
        jump = cand["link"]["scale"] / cur["link"]["scale"] - 1.0
    else:
        gain = cu["log_loss"] - cs["log_loss"]
        gates["vs_current"] = {"pass": gain >= -max_degradation,
                               "detail": f"holdout log-loss {cu['log_loss']:.5f} → {cs['log_loss']:.5f} "
                                         f"(gain {gain:+.5f}, allowed ≥ {-max_degradation:+.5f})"}
        jump = cand["link"]["scale"] / cur["link"]["scale"] - 1.0
    gates["ece"] = {"pass": result["candidate_score_all"]["ece"] <= max_ece,
                    "detail": f"holdout ECE {result['candidate_score_all']['ece']:.4f} (max {max_ece})"}
    gates["scale_jump"] = {"pass": abs(jump) <= max_scale_jump,
                           "detail": f"vol scale change {jump:+.1%} (limit ±{max_scale_jump:.0%})"}
    lk = cand["link"]
    sane = 0.5 <= lk["scale"] <= 2.0 and lk["nu"] >= 2.5 and abs(lk["beta"]) <= 0.001
    gates["sanity"] = {"pass": sane, "detail": f"scale={lk['scale']:.3f} ν={lk['nu']:.1f} "
                                               f"β={lk['beta'] * 1e4:+.2f}bp"}
    gates["consistency"] = {"pass": result.get("consistency_checked", 0) > 0,
                            "detail": f"{result.get('consistency_checked', 0)} live-path replays identical"}
    return {"gates": gates, "all_pass": all(g["pass"] for g in gates.values())}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    os.replace(tmp, path)   # readers never see a half-written file


def deploy_calibration(params: dict) -> Path | None:
    """Back up the current file, then atomically replace it. Returns the backup path."""
    validate_calibration(json.loads(json.dumps(params, default=_json_default)))
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    backup = None
    if CALIBRATION_FILE.exists():
        backup = HISTORY_DIR / f"calibration_params_{_utcnow():%Y%m%dT%H%M%S%fZ}.json"
        shutil.copy2(CALIBRATION_FILE, backup)
    write_json_atomic(CALIBRATION_FILE, params)
    return backup


def _fmt_score(s: dict | None) -> str:
    if not s:
        return "      n/a"
    return f"{s['log_loss']:>10.5f}{s['brier']:>10.5f}{s['ece']:>9.4f}{s['n']:>8}"


def print_report(result: dict) -> None:
    cand, info = result["candidate"], result["fit_info"]
    lk, har = cand["link"], info["har"]
    seas = np.asarray(cand["seasonal"])
    peak = int(np.argmax(seas[:96]))
    print("\n── Fitted model ──────────────────────────────────────────────────────")
    print(f"  seasonal   weekday range ×{seas[:96].min():.2f} … ×{seas[:96].max():.2f} "
          f"(peak {peak // 4:02d}:{15 * (peak % 4):02d} ET), weekend mean ×{seas[96:].mean():.2f}")
    print(f"  HAR        c0={har['c0']:+.3f}  w15/60/240/1440 = "
          + "/".join(f"{w:.3f}" for w in har["w"])
          + f"  R²={har['r2']:.3f}  (n={har['n']})")
    print(f"  link       scale={lk['scale']:.4f}  ρ={lk['rho']:+.3f}  β={lk['beta'] * 1e4:+.2f}bp  "
          f"σ_b={lk['noise_sd'] * 1e4:.2f}bp  γ={lk['gamma']:+.3f}  ν={lk['nu']:.2f}")
    sc = info.get("season_choice")
    if sc:
        print(f"  seasonality chose {sc['chosen']}  (holdout ll: ET profile {sc['et_profile']:.5f}, "
              f"flat {sc['flat']:.5f})")
    mb, vb = cand["market_blend"], result["validated"]["market_blend"]
    print(f"  blend      {'ON' if mb['enabled'] else 'off'}  a={vb['a']:.3f}  c={vb['c']:.3f}  "
          f"b={vb['b']:+.3f}  (validated fit; c>0 means Kalshi's price adds information)")
    if result.get("final_info"):
        fi = result["final_info"]
        print(f"  deployed   {'full-data refit' if fi['used'] else 'train-only fit'}  "
              f"(drift vs validated: {fi['drift_vs_validated']})")

    print("\n── Holdout (never seen by the fit) ───────────────────────────────────")
    print(f"  {'':<30}{'log_loss':>10}{'brier':>10}{'ece':>9}{'n':>8}")
    print(f"  {'candidate (as live will run)':<30}{_fmt_score(result['candidate_score_all'])}")
    print(f"  {'candidate, model only':<30}{_fmt_score(result['candidate_model_score'])}")
    cu = result["current"]
    print(f"  {('current ' + cu['version'])[:30]:<30}{_fmt_score(result['current_score'])}")
    m = result.get("market")
    if m:
        print(f"  {'— rows with Kalshi quotes —':<30}")
        print(f"  {'  Kalshi mid':<30}{_fmt_score(m['market_mid'])}")
        print(f"  {'  model':<30}{_fmt_score(m['model_same_rows'])}")
        if "blend_same_rows" in m:
            print(f"  {'  model+market blend':<30}{_fmt_score(m['blend_same_rows'])}")

    print("\n── Reliability (holdout) ─────────────────────────────────────────────")
    for r in result["reliability"]:
        print(f"  {r['bin']}  n={r['n']:>6}  pred={r['pred']:.3f}  real={r['real']:.3f}")
    print("\n── By entry minute (holdout) ─────────────────────────────────────────")
    for r in result["by_minute"]:
        print(f"  m={r['group']:>2}  ll={r['log_loss']:.4f}  ece={r['ece']:.4f}  n={r['n']}")
    print("\n── By vol regime (holdout) ───────────────────────────────────────────")
    for r in result["by_regime"]:
        print(f"  {r['group']:<9}  ll={r['log_loss']:.4f}  ece={r['ece']:.4f}  "
              f"pred={r['mean_pred']:.3f}  real={r['realized']:.3f}  n={r['n']}")
    if result.get("basis"):
        print("\n── Coinbase vs Kalshi reference values ───────────────────────────────")
        for k, v in result["basis"].items():
            print(f"  {k:<26} {v}")
    bt = result.get("backtest")
    if bt:
        print("\n── Edge-rule backtest on holdout quotes (optimistic: 1-min closes) ───")
        print("  " + "  ".join(f"{k}={v}" for k, v in bt.items()))


def _parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit the KXBTC15M model for edge.py")
    ap.add_argument("--days", type=float, default=60, help="lookback if --start not given")
    ap.add_argument("--start", type=str, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--end", type=str, help="YYYY-MM-DD (UTC), default now")
    ap.add_argument("--holdout-days", type=float, default=7)
    ap.add_argument("--labels", choices=["kalshi", "synthetic"], default="kalshi")
    ap.add_argument("--bars-csv", type=str, help="your own 1-min BTC bars")
    ap.add_argument("--markets-csv", type=str, help="your own settled markets")
    ap.add_argument("--quotes-csv", type=str, help="your own 1-min Kalshi quotes")
    ap.add_argument("--no-quotes", action="store_true", help="skip Kalshi quote history")
    ap.add_argument("--no-market-blend", action="store_true")
    ap.add_argument("--no-final-refit", action="store_true",
                    help="deploy the train-only fit instead of refitting on all data")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--write", action="store_true", help="deploy if the gates pass")
    ap.add_argument("--force", action="store_true", help="deploy even if gates fail")
    args = ap.parse_args()

    end   = _parse_date(args.end) if args.end else _utcnow().replace(second=0, microsecond=0)
    start = _parse_date(args.start) if args.start else end - timedelta(days=args.days)

    result = run_calibration(start, end, labels=args.labels, holdout_days=args.holdout_days,
                             bars_csv=args.bars_csv, markets_csv=args.markets_csv,
                             quotes_csv=args.quotes_csv, use_quotes=not args.no_quotes,
                             use_blend=not args.no_market_blend,
                             final_refit=not args.no_final_refit,
                             refresh_cache=args.refresh_cache)
    print_report(result)
    write_json_atomic(CANDIDATE_FILE, result["candidate"])
    print(f"\nCandidate written to {CANDIDATE_FILE.name}")

    decision = evaluate_gates(result)
    print("\n── Promotion gates ───────────────────────────────────────────────────")
    for name, g in decision["gates"].items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] {name:<12} {g['detail']}")
    if args.write or args.force:
        if decision["all_pass"] or args.force:
            backup = deploy_calibration(result["candidate"])
            print(f"DEPLOYED '{result['candidate']['version']}' → {CALIBRATION_FILE.name}"
                  f"{f'  (previous backed up to {backup.name})' if backup else ''}")
        else:
            print("NOT deployed — a gate failed. Use --force to override.")


if __name__ == "__main__":
    main()