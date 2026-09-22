"""
backtest_edge.py

Pulls ~1 month of BTC-USD 1-min data from Tiingo and evaluates how well the
model's predicted probabilities and edge signals track reality.

Run from the project root (needs TIINGO_API_KEY in .env or environment):
    python backtest_edge.py

Output:
    - Console summary: calibration buckets, Brier score, edge signal stats
    - backtest_results.csv: per-bar row with all model fields + actual outcome
    - backtest_calibration.png: calibration curve plot

Does NOT connect to Kalshi. Instead it simulates the market as follows:
    - Strike K = close price at the START of each 15-min bar
    - Outcome = 1 if close price 15 min later > K, else 0
    - Simulated yes_ask = model_prob + SYNTHETIC_SPREAD/2
    - Simulated yes_bid = model_prob - SYNTHETIC_SPREAD/2
    - Alternatively, set USE_REALIZED_SPREAD=True to derive the spread from
      the actual Tiingo High/Low spread of each 15-min bar.

This lets us measure:
    1. Raw model accuracy (does prob_above correlate with realized outcome?)
    2. Calibration (is a 70% prediction right ~70% of the time?)
    3. Edge signal quality (do BUY/SELL signals have positive realized PnL?)
"""

from __future__ import annotations

import math
import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from scipy.special import expit, logit
from scipy.stats import t as student_t

warnings.filterwarnings("ignore")
load_dotenv()

# ── Tiingo config ─────────────────────────────────────────────────────────────

TIINGO_TOKEN  = os.environ["TIINGO_API_KEY"]
TIINGO_URL    = "https://api.tiingo.com/tiingo/crypto/prices"
TICKER        = "btcusd"
RESAMPLE      = "1min"
DAYS_BACK     = 32
CHUNK_DAYS    = 7
HTTP_TIMEOUT  = 30
RETRY_WAIT    = 2

# ── Model constants (keep in sync with paper_test_edge.py) ───────────────────

T_DOF               = 5
VOL_SCALE           = 0.8684

VOL_SHORT_BARS      = 4
VOL_MEDIUM_BARS     = 16
VOL_LONG_BARS       = 48
VOL_SHORT_WEIGHT    = 0.50
VOL_MEDIUM_WEIGHT   = 0.30
VOL_LONG_WEIGHT     = 0.20
GK_WEIGHT           = 0.40

BAND_WIDTH_VOL_FRAC = 0.05
MIN_BAND_WIDTH      = 0.05

MIN_NET_EDGE_BUY    = 0.05
MIN_NET_EDGE_SELL   = 0.13
KELLY_FRACTION      = 0.5
MAX_POSITION_FRAC   = 0.10
CONTRACT_VALUE      = 1.00

HORIZON_MINUTES           = 15.0
SETTLEMENT_BUFFER_MINUTES = 1.0
TOTAL_MINUTES             = HORIZON_MINUTES + SETTLEMENT_BUFFER_MINUTES  # 16.0

# ── Per-bucket Platt calibration (keep in sync with paper_test_edge.py) ──────

VOL_BUCKET_LABELS = ["very_low", "low", "medium", "high", "very_high"]

VOL_BUCKET_EDGES = [0.001267, 0.001608, 0.002021, 0.002736]

PLATT_BY_VOL: dict[str, tuple[float, float]] = {
    "very_low":  (1.0926,  0.0484),
    "low":       (1.1277,  0.0002),
    "medium":    (1.2681, -0.0843),
    "high":      (1.2709,  0.0387),
    "very_high": (1.5324,  0.0207),
}

PLATT_SLOPE_GLOBAL     = 1.2386
PLATT_INTERCEPT_GLOBAL = 0.0036

# Synthetic spread to simulate a realistic bid/ask around the true price.
SYNTHETIC_SPREAD    = 0.04
USE_REALIZED_SPREAD = False


# ── Vol bucket assignment ─────────────────────────────────────────────────────

def assign_vol_bucket(sigma_scaled: float) -> str:
    for i, edge in enumerate(VOL_BUCKET_EDGES):
        if sigma_scaled < edge:
            return VOL_BUCKET_LABELS[i]
    return VOL_BUCKET_LABELS[-1]


# ── Model functions ───────────────────────────────────────────────────────────

def calibrate_prob(raw_prob: float, sigma_scaled: float) -> float:
    bucket           = assign_vol_bucket(sigma_scaled)
    slope, intercept = PLATT_BY_VOL.get(
        bucket, (PLATT_SLOPE_GLOBAL, PLATT_INTERCEPT_GLOBAL)
    )
    lo  = float(logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))
    cal = float(expit(slope * lo + intercept))
    return float(np.clip(cal, 1e-6, 1.0 - 1e-6))


def bs_binary_prob_15m(
    S: float, K: float, sigma_eff: float, sigma_scaled: float
) -> tuple[float, float]:
    if sigma_eff <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")
    d2       = math.log(S / K) / sigma_eff
    raw_prob = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1.0 - 1e-6))
    cal_prob = calibrate_prob(raw_prob, sigma_scaled)
    return cal_prob, d2


def kalshi_taker_fee(n: int, price: float) -> float:
    price = max(0.0001, min(0.9999, price))
    raw   = n * 0.07 * CONTRACT_VALUE * price * (1 - price)
    return math.ceil(raw * 100) / 100


def fee_per_contract(price: float) -> float:
    return kalshi_taker_fee(1, price)


# ── Data fetch (Tiingo) ───────────────────────────────────────────────────────

def fetch_tiingo_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    params = {
        "tickers":      TICKER,
        "startDate":    start.strftime("%Y-%m-%d"),
        "endDate":      end.strftime("%Y-%m-%d"),
        "resampleFreq": RESAMPLE,
        "token":        TIINGO_TOKEN,
    }
    resp = requests.get(TIINGO_URL, params=params, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()

    payload = resp.json()
    if not payload or not payload[0].get("priceData"):
        return pd.DataFrame()

    df = pd.DataFrame(payload[0]["priceData"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    df = df.rename(columns={
        "open":           "Open",
        "high":           "High",
        "low":            "Low",
        "close":          "Close",
        "volume":         "Volume",
        "volumeNotional": "VolumeNotional",
        "tradesDone":     "Trades",
    })
    return df[["Open", "High", "Low", "Close", "Volume"]].copy()


def fetch_btc_1m(lookback_days: int = DAYS_BACK) -> pd.DataFrame:
    end   = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)

    print(f"Fetching BTC-USD 1-min data from Tiingo "
          f"({start.strftime('%Y-%m-%d')} → {end.strftime('%Y-%m-%d')})...")

    chunks = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=CHUNK_DAYS), end)
        print(f"  chunk {cursor.strftime('%Y-%m-%d')} → {chunk_end.strftime('%Y-%m-%d')}",
              end="", flush=True)
        try:
            chunk = fetch_tiingo_chunk(cursor, chunk_end)
            print(f"  {len(chunk)} bars")
            if not chunk.empty:
                chunks.append(chunk)
        except Exception as exc:
            print(f"  ERROR: {exc} — skipping chunk")
        cursor = chunk_end
        time.sleep(RETRY_WAIT)

    if not chunks:
        raise RuntimeError("Tiingo returned no data for any chunk.")

    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    print(f"\n  Total: {len(df)} 1-min bars  "
          f"{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}")
    return df


def resample_to_15m(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("15min").agg({
        "Open":   "first",
        "High":   "max",
        "Low":    "min",
        "Close":  "last",
        "Volume": "sum",
    }).dropna()


# ── Per-bar vol estimation ────────────────────────────────────────────────────

def estimate_vol_at(df15: pd.DataFrame, i: int) -> tuple[float, float]:
    """
    Estimate vol using only bars 0..i (no lookahead).
    Returns (sigma_scaled, sigma_uncertainty).
    sigma_scaled = sigma_raw * VOL_SCALE — used for both pricing and bucket
    assignment, matching paper_test_edge.py exactly.
    """
    window = df15.iloc[:i]
    if len(window) < VOL_LONG_BARS + 1:
        return float("nan"), float("nan")

    close = window["Close"].astype(float)
    high  = window["High"].astype(float)
    low   = window["Low"].astype(float)
    open_ = window["Open"].astype(float)

    log_ret    = np.log(close / close.shift(1)).dropna()
    vol_short  = float(log_ret.iloc[-VOL_SHORT_BARS:].std())
    vol_medium = float(log_ret.iloc[-VOL_MEDIUM_BARS:].std())
    vol_long   = float(log_ret.iloc[-VOL_LONG_BARS:].std())

    cc_vol = (
        VOL_SHORT_WEIGHT  * vol_short
        + VOL_MEDIUM_WEIGHT * vol_medium
        + VOL_LONG_WEIGHT   * vol_long
    )

    h = np.log(high  / open_).iloc[-VOL_SHORT_BARS:]
    l = np.log(low   / open_).iloc[-VOL_SHORT_BARS:]
    c = np.log(close / open_).iloc[-VOL_SHORT_BARS:]
    gk_sq      = 0.5 * (h - l) ** 2 - (2 * math.log(2) - 1) * c ** 2
    gk_per_bar = np.sqrt(gk_sq.clip(lower=0.0))
    gk_vol     = float(gk_per_bar.mean())

    sigma_raw    = (1.0 - GK_WEIGHT) * cc_vol + GK_WEIGHT * gk_vol
    sigma_raw    = max(sigma_raw, 1e-8)
    sigma_scaled = sigma_raw * VOL_SCALE

    components        = np.array([vol_short, vol_medium, vol_long, gk_vol])
    sigma_uncertainty = float((components.max() - components.min()) / 2.0)

    return sigma_scaled, sigma_uncertainty


# ── Main backtest loop ────────────────────────────────────────────────────────

def run_backtest(df1m: pd.DataFrame, df15: pd.DataFrame) -> pd.DataFrame:
    min_history = VOL_LONG_BARS + 1
    rows        = []

    print(f"\nRunning backtest over {len(df15) - min_history - 1} 15-min bars...")

    for i in range(min_history, len(df15) - 1):
        bar      = df15.iloc[i]

        K = float(bar["Open"])
        S_next  = float(bar["Close"])
        outcome = 1 if S_next > K else 0

        sigma_scaled, sigma_unc = estimate_vol_at(df15, i)
        if math.isnan(sigma_scaled):
            continue

        bucket = assign_vol_bucket(sigma_scaled)

        for offset in [3, 5, 8, 10, 12]:
            sample_time = bar.name + pd.Timedelta(minutes=offset)
            if sample_time not in df1m.index:
                continue
            S = float(df1m.loc[sample_time, "Close"])
            if S <= 0:
                continue

            remaining   = (HORIZON_MINUTES - offset) + SETTLEMENT_BUFFER_MINUTES
            time_scale  = math.sqrt(remaining / TOTAL_MINUTES)
            time_weight = remaining / TOTAL_MINUTES
            sigma_eff   = sigma_scaled * time_scale

            prob_above, d2 = bs_binary_prob_15m(S, K, sigma_eff, sigma_scaled)
            if math.isnan(prob_above):
                continue

            delta_sigma = BAND_WIDTH_VOL_FRAC * sigma_eff + sigma_unc * time_scale * time_weight
            sigma_lo    = max(sigma_eff - delta_sigma, 1e-8)
            sigma_hi    = sigma_eff + delta_sigma

            prob_lo, _ = bs_binary_prob_15m(S, K, sigma_lo, sigma_scaled)
            prob_hi, _ = bs_binary_prob_15m(S, K, sigma_hi, sigma_scaled)

            raw_low  = min(prob_lo, prob_hi)
            raw_high = max(prob_lo, prob_hi)
            half_min  = MIN_BAND_WIDTH / 2.0
            prob_low  = float(np.clip(min(raw_low,  prob_above - half_min), 0.0, 1.0))
            prob_high = float(np.clip(max(raw_high, prob_above + half_min), 0.0, 1.0))

            if USE_REALIZED_SPREAD:
                hl_frac = (float(bar["High"]) - float(bar["Low"])) / max(K, 1.0)
                spread  = float(np.clip(hl_frac, 0.01, 0.10))
            else:
                spread = SYNTHETIC_SPREAD

            yes_ask = float(np.clip(prob_above + spread / 2, 0.01, 0.99))
            yes_bid = float(np.clip(prob_above - spread / 2, 0.01, 0.99))

            raw_buy  = prob_low  - yes_ask
            raw_sell = yes_bid   - prob_high
            net_buy  = raw_buy  - fee_per_contract(yes_ask)
            net_sell = raw_sell - fee_per_contract(yes_bid)

            buy_q  = net_buy  >= MIN_NET_EDGE_BUY
            sell_q = net_sell >= MIN_NET_EDGE_SELL

            if buy_q and (not sell_q or net_buy >= net_sell):
                decision    = "BUY YES"
                trade_price = yes_ask
                net_edge    = net_buy
            elif sell_q:
                decision    = "SELL YES"
                trade_price = yes_bid
                net_edge    = net_sell
            else:
                decision    = "PASS"
                trade_price = float("nan")
                net_edge    = float("nan")

            if decision == "BUY YES":
                pnl = outcome - yes_ask - fee_per_contract(yes_ask)
            elif decision == "SELL YES":
                pnl = (1 - outcome) - (1 - yes_bid) - fee_per_contract(yes_bid)
            else:
                pnl = float("nan")

            rows.append({
                "bar_time":     bar.name,
                "offset_min":   offset,
                "S":            S,
                "K":            K,
                "S_next":       S_next,
                "outcome":      outcome,
                "vol_bucket":   bucket,
                "sigma_scaled": sigma_scaled,
                "sigma_eff":    sigma_eff,
                "d2":           d2,
                "prob_above":   prob_above,
                "prob_low":     prob_low,
                "prob_high":    prob_high,
                "yes_bid":      yes_bid,
                "yes_ask":      yes_ask,
                "net_buy":      net_buy,
                "net_sell":     net_sell,
                "decision":     decision,
                "trade_price":  trade_price,
                "net_edge":     net_edge,
                "pnl":          pnl,
            })

    df = pd.DataFrame(rows)
    print(f"  {len(df)} samples evaluated  "
          f"({len(df) // 5} windows × 5 offsets approx).")
    return df


# ── Analysis ──────────────────────────────────────────────────────────────────

def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2))


def analyze(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("MODEL ACCURACY REPORT")
    print("=" * 60)

    n              = len(df)
    actual_up_rate = df["outcome"].mean()
    print(f"\nBars evaluated   : {n}")
    print(f"Actual UP rate   : {actual_up_rate:.1%}  (expect ~50%)")

    probs    = df["prob_above"].values
    outcomes = df["outcome"].values.astype(float)

    bs          = brier_score(probs, outcomes)
    bs_baseline = brier_score(np.full(n, 0.5), outcomes)
    bs_skill    = 1.0 - bs / bs_baseline
    print(f"\nBrier score      : {bs:.4f}  (baseline={bs_baseline:.4f}, skill={bs_skill:+.3f})")
    print("  (skill > 0 means model beats naive; skill=1 is perfect)")

    # ── Calibration buckets ──
    print("\nCalibration (predicted vs actual win rate):")
    print(f"  {'Bucket':>12}  {'N':>6}  {'Pred':>7}  {'Actual':>7}  {'Diff':>7}")
    bucket_edges = np.linspace(0, 1, 11)
    for lo, hi in zip(bucket_edges[:-1], bucket_edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        cnt  = mask.sum()
        if cnt == 0:
            continue
        pred_mid = probs[mask].mean()
        act_rate = outcomes[mask].mean()
        diff     = act_rate - pred_mid
        print(f"  {lo:.0%}–{hi:.0%}        {cnt:>6}  {pred_mid:>7.1%}  {act_rate:>7.1%}  {diff:>+7.1%}")

    # ── Calibration by vol bucket ──
    print("\nCalibration by vol bucket:")
    print(f"  {'Bucket':<12}  {'N':>6}  {'Brier':>7}  {'DirAcc':>8}  {'CalErr':>8}")
    for blabel in VOL_BUCKET_LABELS:
        sub = df[df["vol_bucket"] == blabel]
        if len(sub) < 5:
            continue
        p  = sub["prob_above"].values
        o  = sub["outcome"].values.astype(float)
        b  = brier_score(p, o)
        da = float(((p > 0.5) == (o == 1)).mean())
        # mean calibration error across buckets with ≥5 samples
        ce_list = []
        for lo, hi in zip(bucket_edges[:-1], bucket_edges[1:]):
            m = sub[(p >= lo) & (p < hi)]
            if len(m) >= 5:
                ce_list.append(abs(m["outcome"].mean() - m["prob_above"].mean()))
        ce = float(np.mean(ce_list)) if ce_list else float("nan")
        print(f"  {blabel:<12}  {len(sub):>6,}  {b:>7.4f}  {da:>7.2%}  {ce:>8.2%}")

    # ── Directional accuracy ──
    above_50  = df[df["prob_above"] > 0.50]
    below_50  = df[df["prob_above"] <= 0.50]
    acc_above = (above_50["outcome"] == 1).mean() if len(above_50) else float("nan")
    acc_below = (below_50["outcome"] == 0).mean() if len(below_50) else float("nan")
    acc_all   = ((probs > 0.50) == (outcomes == 1)).mean()
    print(f"\nDirectional accuracy:")
    print(f"  Overall                           : {acc_all:.1%}")
    print(f"  When model says UP  (prob > 50%)  : {acc_above:.1%}  (n={len(above_50)})")
    print(f"  When model says DOWN (prob ≤ 50%) : {acc_below:.1%}  (n={len(below_50)})")

    # ── Edge signal stats ──
    trades = df[df["decision"] != "PASS"].copy()
    buys   = df[df["decision"] == "BUY YES"]
    sells  = df[df["decision"] == "SELL YES"]

    spread_label = "realized HL" if USE_REALIZED_SPREAD else f"{SYNTHETIC_SPREAD:.2f} synthetic"
    print(f"\nEdge signal summary  (spread={spread_label}):")
    print(f"  PASS     : {(df['decision']=='PASS').sum():>5}  ({(df['decision']=='PASS').mean():.1%})")
    print(f"  BUY YES  : {len(buys):>5}  ({len(buys)/n:.1%})")
    print(f"  SELL YES : {len(sells):>5}  ({len(sells)/n:.1%})")

    if len(trades) > 0:
        mean_pnl  = trades["pnl"].mean()
        total_pnl = trades["pnl"].sum()
        win_rate  = (trades["pnl"] > 0).mean()
        sharpe    = (trades["pnl"].mean() / trades["pnl"].std()
                     if trades["pnl"].std() > 0 else float("nan"))
        print(f"\n  Trade PnL (per contract, after fees):")
        print(f"    Mean PnL / trade : {mean_pnl:+.4f}  ({mean_pnl/CONTRACT_VALUE:+.2%} of $1)")
        print(f"    Total PnL        : {total_pnl:+.4f}")
        print(f"    Win rate         : {win_rate:.1%}")
        print(f"    Sharpe (per bar) : {sharpe:.3f}")

    if len(buys) > 0:
        print(f"\n  BUY YES trades:")
        print(f"    Mean PnL  : {buys['pnl'].mean():+.4f}")
        print(f"    Win rate  : {(buys['pnl'] > 0).mean():.1%}")
        print(f"    Mean edge : {buys['net_buy'].mean():+.4f}")

    if len(sells) > 0:
        print(f"\n  SELL YES trades:")
        print(f"    Mean PnL  : {sells['pnl'].mean():+.4f}")
        print(f"    Win rate  : {(sells['pnl'] > 0).mean():.1%}")
        print(f"    Mean edge : {sells['net_sell'].mean():+.4f}")

    if len(trades) > 10:
        corr = trades[["net_edge", "pnl"]].corr().iloc[0, 1]
        print(f"\n  Edge ↔ realized PnL correlation : {corr:.3f}")
        print("  (closer to +1 means higher-edge trades actually earn more)")

        # ── Calibration by offset ──
    print("\nCalibration by offset (minutes into window):")
    print(f"  {'Offset':>8}  {'Remaining':>10}  {'N':>6}  "
          f"{'Brier':>7}  {'DirAcc':>8}  {'CalErr':>8}")
    print("  " + "-" * 55)
    for offset in sorted(df["offset_min"].unique()):
        remaining = (HORIZON_MINUTES - offset) + SETTLEMENT_BUFFER_MINUTES
        sub = df[df["offset_min"] == offset]
        p   = sub["prob_above"].values
        o   = sub["outcome"].values.astype(float)
        b   = brier_score(p, o)
        da  = float(((p > 0.5) == (o == 1)).mean())
        ce_list = []
        for lo, hi in zip(bucket_edges[:-1], bucket_edges[1:]):
            m = sub[(p >= lo) & (p < hi)]
            if len(m) >= 5:
                ce_list.append(abs(m["outcome"].mean() - m["prob_above"].mean()))
        ce = float(np.mean(ce_list)) if ce_list else float("nan")
        print(f"  {offset:>5} min  {remaining:>7.0f} min rem  "
              f"{len(sub):>6,}  {b:>7.4f}  {da:>7.2%}  {ce:>8.2%}")
    print("\n" + "=" * 60)


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_calibration(df: pd.DataFrame, out_path: str = "backtest_calibration.png") -> None:
    probs    = df["prob_above"].values
    outcomes = df["outcome"].values.astype(float)

    edges             = np.linspace(0, 1, 11)
    mids, act, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        cnt  = mask.sum()
        if cnt == 0:
            continue
        mids.append(probs[mask].mean())
        act.append(outcomes[mask].mean())
        counts.append(cnt)

    mids   = np.array(mids)
    act    = np.array(act)
    counts = np.array(counts)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("BTC 15-min Binary Model Backtest", fontsize=14, fontweight="bold")

    # Panel 1: Calibration curve
    ax = axes[0]
    ax.scatter(mids, act, s=counts / counts.max() * 400 + 30,
               c=counts, cmap="Blues", edgecolors="navy", zorder=3)
    ax.plot([0, 1], [0, 1], "r--", lw=1.5, label="Perfect calibration")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual win rate")
    ax.set_title("Calibration Curve\n(bubble size = # bars)")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

    # Panel 2: Prob distribution coloured by vol bucket
    ax = axes[1]
    colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2"]
    for blabel, col in zip(VOL_BUCKET_LABELS, colors):
        sub = df[df["vol_bucket"] == blabel]["prob_above"]
        if len(sub) > 0:
            ax.hist(sub, bins=30, alpha=0.6, color=col, label=blabel, edgecolor="white")
    ax.axvline(0.5, color="red", linestyle="--", label="50%")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Count")
    ax.set_title("Probability Distribution by Vol Bucket")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # Panel 3: Cumulative PnL on trades
    trades = df[df["decision"] != "PASS"].copy()
    ax     = axes[2]
    if len(trades) > 0:
        trades  = trades.sort_values("bar_time")
        cum_pnl = trades["pnl"].cumsum().values
        ax.plot(range(len(cum_pnl)), cum_pnl, color="green", lw=1.5)
        ax.axhline(0, color="black", linestyle="--", lw=0.8)
        ax.fill_between(range(len(cum_pnl)), cum_pnl, 0,
                        where=(np.array(cum_pnl) >= 0), alpha=0.2, color="green")
        ax.fill_between(range(len(cum_pnl)), cum_pnl, 0,
                        where=(np.array(cum_pnl) <  0), alpha=0.2, color="red")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative PnL ($)")
        spread_label = "realized HL" if USE_REALIZED_SPREAD else f"synthetic {SYNTHETIC_SPREAD:.2f}"
        ax.set_title(f"Cumulative PnL on Signaled Trades\n(n={len(trades)}, spread={spread_label})")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No trades signaled", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
        ax.set_title("Cumulative PnL")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nCalibration plot saved → {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    # in main(), replace the Tiingo fetch with:
    df1m = pd.read_parquet("data/raw/btc_1m.parquet")
    if df1m.index.tz is None:
        df1m.index = df1m.index.tz_localize("UTC")
    else:
        df1m.index = df1m.index.tz_convert("UTC")
    df15 = resample_to_15m(df1m)
    df   = run_backtest(df1m, df15)
    csv_path = "backtest_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Results saved → {csv_path}")

    analyze(df)
    plot_calibration(df, out_path="backtest_calibration.png")


if __name__ == "__main__":
    main()