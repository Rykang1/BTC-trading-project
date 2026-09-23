"""
threshold_optimizer.py
======================
Grid-searches MIN_NET_EDGE_BUY x MIN_NET_EDGE_SELL using real
Tiingo 1-min BTC data to find optimal thresholds for the KXBTC15M
paper-trading signal (paper_test_edge.py v4 model).

Outputs written to results/threshold_search/:
    threshold_grid.csv    - full (buy, sell) x metric matrix
    threshold_grid.json   - same, for the React visualiser
    bar_signals.csv       - per-bar pre-computed signals (cached, delete to recompute)
    heatmaps.png          - heatmap grid of all metrics
    summary.txt           - top-20 table
"""

from __future__ import annotations

import itertools
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t as student_t

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH   = Path("../data/raw/btc_1m.parquet")
OUT_PATH    = Path("results/threshold_search")

BUY_RANGE   = (1, 12)    # percent integers, inclusive
SELL_RANGE  = (3, 18)

SPREAD           = 0.045  # simulated Kalshi half-spread
MISPRICING_PROB  = 0.10   # fraction of bars where MM mis-prices
ERROR_SIZE       = 0.10   # magnitude of MM pricing error
RNG_SEED         = 42

# Kelly sizing uses this fixed base so compounding doesn't blow up
# across the grid search. P&L is therefore in dollars on a $100 account.
# The live engine still compounds off the real portfolio balance.
BACKTEST_CAPITAL = 100.0

# Minimum number of trades for a combo to appear in the summary / heatmap stars.
# Set high enough that 1-2 lucky trades can't top the rankings.
MIN_TRADES = 30

# ── v4 model constants (must match paper_test_edge.py exactly) ───────────────

VOL_SCALE       = 0.8684
T_DOF_M         = 5
GK_WEIGHT       = 0.40
VOL_SHORT_BARS  = 4
VOL_MEDIUM_BARS = 16
VOL_LONG_BARS   = 48
VOL_SHORT_W     = 0.50
VOL_MEDIUM_W    = 0.30
VOL_LONG_W      = 0.20
MIN_BAND        = 0.05
BAND_WIDTH      = 0.05
TOTAL_MINUTES   = 16.0
KELLY_FRAC      = 0.5
MAX_POS_FRAC    = 0.10
CONTRACT_VALUE  = 1.00

VOL_BUCKET_EDGES  = [0.001267, 0.001608, 0.002021, 0.002736]
VOL_BUCKET_LABELS = ["very_low", "low", "medium", "high", "very_high"]
PLATT_BY_VOL: dict[str, tuple[float, float]] = {
    "very_low":  (1.0926,  0.0484),
    "low":       (1.1277,  0.0002),
    "medium":    (1.2681, -0.0843),
    "high":      (1.2709,  0.0387),
    "very_high": (1.5324,  0.0207),
}
PLATT_GLOBAL = (1.2386, 0.0036)


# ── Model helpers ─────────────────────────────────────────────────────────────

def assign_bucket(sigma_scaled: float) -> str:
    for i, edge in enumerate(VOL_BUCKET_EDGES):
        if sigma_scaled < edge:
            return VOL_BUCKET_LABELS[i]
    return VOL_BUCKET_LABELS[-1]


def calibrate(raw_prob: float, sigma_scaled: float) -> float:
    bucket = assign_bucket(sigma_scaled)
    slope, intercept = PLATT_BY_VOL.get(bucket, PLATT_GLOBAL)
    lo = float(logit(np.clip(raw_prob, 1e-6, 1 - 1e-6)))
    return float(np.clip(expit(slope * lo + intercept), 1e-6, 1 - 1e-6))


def bs_prob(S: float, K: float, sigma_eff: float, sigma_scaled: float) -> float:
    if sigma_eff <= 0 or S <= 0 or K <= 0:
        return float("nan")
    d2  = math.log(S / K) / sigma_eff
    raw = float(np.clip(student_t.cdf(d2, df=T_DOF_M), 1e-6, 1 - 1e-6))
    return calibrate(raw, sigma_scaled)


def estimate_vol_15m(df15: pd.DataFrame) -> tuple[float, float]:
    c = df15["Close"].values.astype(float)
    h = df15["High"].values.astype(float)
    l = df15["Low"].values.astype(float)
    o = df15["Open"].values.astype(float)

    lr = np.log(c[1:] / c[:-1])
    vs = float(lr[-VOL_SHORT_BARS:].std())
    vm = float(lr[-VOL_MEDIUM_BARS:].std())
    vl = float(lr[-VOL_LONG_BARS:].std())
    cc = VOL_SHORT_W * vs + VOL_MEDIUM_W * vm + VOL_LONG_W * vl

    hh  = np.log(h[-VOL_SHORT_BARS:] / o[-VOL_SHORT_BARS:])
    ll  = np.log(l[-VOL_SHORT_BARS:] / o[-VOL_SHORT_BARS:])
    cc2 = np.log(c[-VOL_SHORT_BARS:] / o[-VOL_SHORT_BARS:])
    gk_sq = 0.5 * (hh - ll) ** 2 - (2 * math.log(2) - 1) * cc2 ** 2
    gk = float(np.sqrt(gk_sq.clip(0)).mean())

    sigma_raw    = max((1.0 - GK_WEIGHT) * cc + GK_WEIGHT * gk, 1e-8)
    sigma_scaled = sigma_raw * VOL_SCALE
    sigma_unc    = float((max(vs, vm, vl, gk) - min(vs, vm, vl, gk)) / 2.0)
    return sigma_scaled, sigma_unc


def model_band(
    sigma_scaled: float,
    sigma_unc: float,
    S: float,
    K: float,
    T_minutes: float,
) -> tuple[float | None, float | None, float | None]:
    remaining = max(T_minutes, 0.5)
    ts = math.sqrt(remaining / TOTAL_MINUTES)
    tw = remaining / TOTAL_MINUTES
    se = sigma_scaled * ts

    prob = bs_prob(S, K, se, sigma_scaled)
    if math.isnan(prob):
        return None, None, None

    delta   = BAND_WIDTH * se + sigma_unc * ts * tw
    prob_lo = bs_prob(S, K, max(se - delta, 1e-8), sigma_scaled)
    prob_hi = bs_prob(S, K, se + delta, sigma_scaled)
    half    = MIN_BAND / 2.0
    plow    = float(np.clip(min(prob_lo, prob_hi, prob - half), 0.0, 1.0))
    phigh   = float(np.clip(max(max(prob_lo, prob_hi), prob + half), 0.0, 1.0))
    return plow, prob, phigh


def kalshi_fee(n: int, px: float) -> float:
    px = max(0.0001, min(0.9999, px))
    return math.ceil(n * 0.07 * CONTRACT_VALUE * px * (1 - px) * 100) / 100


def kelly_n(net_edge: float, px: float, direction: str) -> int:
    """
    Size off BACKTEST_CAPITAL (fixed), not the running portfolio.
    This prevents exponential compounding from distorting grid comparisons:
    a 1% threshold that fires 500 times would otherwise compound $100 → $10^34.
    The live engine compounds off the real balance; this is grid-search only.
    """
    px = max(0.0001, min(0.9999, px))
    f  = (net_edge * px / (1 - px) if direction == "buy"
          else net_edge * (1 - px) / px)
    return int(min(max(f, 0.0) * KELLY_FRAC, MAX_POS_FRAC) * BACKTEST_CAPITAL)


def max_drawdown(curve: list[float]) -> float:
    a  = np.array(curve)
    pk = np.maximum.accumulate(a)
    return float(((a - pk) / np.where(pk == 0, 1, pk)).min()) if len(a) > 1 else 0.0


def sharpe(pnls: list[float], trades_per_year: float = 365.0) -> float:
    """
    Annualised Sharpe: (mean / std) * sqrt(trades_per_year).
    Uses 365 as a conservative annual trade count (roughly 1 trade/day on
    a 15-min market that fires occasionally). Adjust if your data shows
    a different empirical rate. sqrt(n) is NOT used — that inflates Sharpe
    for high-frequency configs and makes low-threshold combos look better.
    """
    a = np.array(pnls)
    if len(a) < 2 or a.std() == 0:
        return 0.0
    return float(a.mean() / a.std() * math.sqrt(trades_per_year))


# ── Data loading ──────────────────────────────────────────────────────────────

def load_and_prepare(path: Path) -> pd.DataFrame:
    print(f"Loading {path} …", flush=True)
    df = pd.read_parquet(path)

    df.columns = [c.lower() for c in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        date_cols = [c for c in df.columns if "date" in c or "time" in c]
        if not date_cols:
            raise ValueError("No datetime column found. Expected 'date' or 'datetime'.")
        df = df.set_index(date_cols[0])
        df.index = pd.to_datetime(df.index)

    rename = {"open": "Open", "high": "High", "low": "Low",
              "close": "Close", "volume": "Volume"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    missing = {"Open", "High", "Low", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns after rename: {missing}")

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df.sort_index()
    df = df[df["Close"].notna() & (df["Close"] > 0)]

    print(f"  {len(df):,} 1-min bars  "
          f"{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}",
          flush=True)
    return df


def resample_15m(df1m: pd.DataFrame) -> pd.DataFrame:
    return df1m.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum",
    }).dropna(subset=["Open", "Close"])


# ── Signal pre-computation ────────────────────────────────────────────────────

def precompute_signals(df1m: pd.DataFrame, df15: pd.DataFrame) -> pd.DataFrame:
    WARMUP = VOL_LONG_BARS + 5
    rng     = np.random.default_rng(RNG_SEED)
    windows = df15.index.tolist()
    records = []

    total    = len(windows) - WARMUP - 1
    dots_at  = max(1, total // 40)
    print(f"Pre-computing signals over {total:,} windows …", flush=True)

    for wi in range(WARMUP, len(windows) - 1):
        if (wi - WARMUP) % dots_at == 0:
            print(f"  {(wi - WARMUP) / total * 100:4.0f}%", end="\r", flush=True)

        hist15 = df15.iloc[:wi]
        if len(hist15) < WARMUP:
            continue
        try:
            ss, su = estimate_vol_15m(hist15)
        except Exception:
            continue

        w_open   = windows[wi]
        K        = float(df15["Open"].iloc[wi])
        settle_S = float(df15["Close"].iloc[wi])
        yes_won  = int(settle_S > K)

        t_into    = float(rng.uniform(1.5, 13.0))
        T_minutes = 15.0 + 1.0 - t_into

        signal_ts = w_open + pd.Timedelta(minutes=t_into)
        idx = df1m.index.searchsorted(signal_ts, side="right") - 1
        if idx < 0 or idx >= len(df1m):
            continue
        S = float(df1m["Close"].iloc[idx])

        sig_rem = 0.0033 * math.sqrt(T_minutes / 15.0)
        d2_true = math.log(S / K) / max(sig_rem, 1e-8)
        true_p  = float(student_t.cdf(d2_true, df=5))

        mp    = float(ERROR_SIZE * rng.choice([-1, 1])) if rng.random() < MISPRICING_PROB else 0.0
        qm    = float(np.clip(true_p + mp, 0.03, 0.97))
        noise = float(rng.uniform(-0.005, 0.005))
        yes_ask = min(0.98, qm + SPREAD + noise)
        yes_bid = max(0.02, qm - SPREAD + noise)
        if yes_bid >= yes_ask:
            continue

        plow, prob, phigh = model_band(ss, su, S, K, T_minutes)
        if plow is None:
            continue

        nb = plow  - yes_ask - kalshi_fee(1, yes_ask)
        ns = yes_bid - phigh - kalshi_fee(1, yes_bid)

        records.append({
            "window":     w_open,
            "net_buy":    round(nb,       6),
            "net_sell":   round(ns,       6),
            "yes_ask":    round(yes_ask,  4),
            "yes_bid":    round(yes_bid,  4),
            "prob":       round(prob,     4),
            "plow":       round(plow,     4),
            "phigh":      round(phigh,    4),
            "true_p":     round(true_p,   4),
            "mispricing": round(mp,       4),
            "T_minutes":  round(T_minutes, 2),
            "S":          round(S,        2),
            "K":          round(K,        2),
            "settle_S":   round(settle_S, 2),
            "yes_won":    yes_won,
            "vol_bucket": assign_bucket(ss),
        })

    print(f"  100%", flush=True)
    df_sigs = pd.DataFrame(records)
    print(f"  {len(df_sigs):,} signal opportunities", flush=True)
    for thresh in [0.03, 0.05, 0.07, 0.09, 0.12]:
        nb_cnt = (df_sigs["net_buy"]  >= thresh).sum()
        ns_cnt = (df_sigs["net_sell"] >= thresh).sum()
        print(f"    edge ≥ {thresh:.2f}:  BUY={nb_cnt:5d}  SELL={ns_cnt:5d}")
    return df_sigs


# ── Single backtest run ───────────────────────────────────────────────────────

def run_backtest(signals: pd.DataFrame, buy_thresh: float, sell_thresh: float) -> dict:
    """
    Backtest one threshold pair over all pre-computed signals.

    Kelly sizing is off BACKTEST_CAPITAL (fixed $100), not the running portfolio.
    This means P&L values are directly comparable across threshold combos —
    a config that fires 500 times at 1% edge gets the same per-trade dollar
    bet as one that fires 20 times at 8% edge, so total P&L reflects edge
    quality rather than compounding frequency.

    The running portfolio is still tracked (for drawdown calculation) but
    is only used for that — not fed back into position sizing.
    """
    portfolio = BACKTEST_CAPITAL
    curve     = [BACKTEST_CAPITAL]
    n_buy = n_sell = bw = sw = 0
    bpnl  = spnl  = 0.0
    all_pnls: list[float] = []

    for row in signals.itertuples(index=False):
        nb, ns = row.net_buy, row.net_sell
        buy_q  = nb >= buy_thresh
        sell_q = ns >= sell_thresh

        if buy_q and (not sell_q or nb >= ns):
            dk = "buy";  trade_px = row.yes_ask; ne = nb
        elif sell_q:
            dk = "sell"; trade_px = row.yes_bid; ne = ns
        else:
            continue

        # Fixed-capital sizing — no blowup
        n = kelly_n(ne, trade_px, dk)
        if n == 0:
            continue

        yw = row.yes_won
        if dk == "buy":
            gross   = n * (1 - trade_px) if yw else -n * trade_px
            net_pnl = gross - kalshi_fee(n, trade_px)
            n_buy  += 1
            if net_pnl > 0: bw += 1
            bpnl   += net_pnl
        else:
            gross   = n * trade_px if not yw else -n * (1 - trade_px)
            net_pnl = gross - kalshi_fee(n, trade_px)
            n_sell += 1
            if net_pnl > 0: sw += 1
            spnl   += net_pnl

        portfolio += net_pnl
        curve.append(portfolio)
        all_pnls.append(net_pnl)

    total = n_buy + n_sell
    return {
        "buy_thresh":   buy_thresh,
        "sell_thresh":  sell_thresh,
        "total_trades": total,
        "n_buy":        n_buy,
        "n_sell":       n_sell,
        "buy_wr":       round(bw / n_buy,  4) if n_buy  > 0 else 0.0,
        "sell_wr":      round(sw / n_sell, 4) if n_sell > 0 else 0.0,
        "overall_wr":   round((bw + sw) / total, 4) if total > 0 else 0.0,
        "pnl":          round(portfolio - BACKTEST_CAPITAL, 4),
        "final_port":   round(portfolio, 4),
        "max_dd":       round(max_drawdown(curve), 4),
        "sharpe":       round(sharpe(all_pnls), 4),
        "buy_pnl":      round(bpnl, 4),
        "sell_pnl":     round(spnl, 4),
    }


# ── Grid search ───────────────────────────────────────────────────────────────

def grid_search(signals: pd.DataFrame) -> pd.DataFrame:
    buy_thresholds  = [round(v / 100, 2) for v in range(BUY_RANGE[0],  BUY_RANGE[1]  + 1)]
    sell_thresholds = [round(v / 100, 2) for v in range(SELL_RANGE[0], SELL_RANGE[1] + 1)]
    combos          = list(itertools.product(buy_thresholds, sell_thresholds))

    print(f"\nGrid search: {len(buy_thresholds)} buy × {len(sell_thresholds)} sell "
          f"= {len(combos)} combinations …", flush=True)

    results = []
    for i, (bt, st) in enumerate(combos):
        if i % 20 == 0:
            print(f"  {i}/{len(combos)}", end="\r", flush=True)
        results.append(run_backtest(signals, bt, st))

    print(f"  {len(combos)}/{len(combos)} done   ", flush=True)
    return pd.DataFrame(results)


# ── Reporting ─────────────────────────────────────────────────────────────────

def score(row: pd.Series) -> float:
    return float(row.pnl * row.overall_wr / (abs(row.max_dd) + 0.02))


def print_summary(df: pd.DataFrame, out_path: Path) -> None:
    df_v = df[df.total_trades >= MIN_TRADES].copy()
    df_v["score"] = df_v.apply(score, axis=1)

    best_pnl    = df_v.loc[df_v.pnl.idxmax()]
    best_sharpe = df_v.loc[df_v.sharpe.idxmax()]
    best_score  = df_v.loc[df_v.score.idxmax()]

    lines = []
    lines.append("=" * 72)
    lines.append("THRESHOLD OPTIMIZER — RESULTS SUMMARY")
    lines.append("=" * 72)
    lines.append(f"{'Criterion':<20} {'BUY':>5} {'SELL':>5} {'P&L':>9} "
                 f"{'WR':>7} {'DD':>7} {'trades':>7} {'sharpe':>7}")
    lines.append("-" * 72)
    for label, row in [("Best P&L",      best_pnl),
                        ("Best Sharpe",   best_sharpe),
                        ("Best Balanced", best_score)]:
        lines.append(
            f"{label:<20} {row.buy_thresh:>4.0%} {row.sell_thresh:>4.0%} "
            f"${row.pnl:>8.2f} {row.overall_wr:>7.1%} {row.max_dd:>7.1%} "
            f"{int(row.total_trades):>7d} {row.sharpe:>7.2f}"
        )

    cur = df[(df.buy_thresh == 0.05) & (df.sell_thresh == 0.13)]
    if len(cur):
        r = cur.iloc[0]
        lines.append("-" * 72)
        lines.append(
            f"{'Current(5%/13%)':<20} {r.buy_thresh:>4.0%} {r.sell_thresh:>4.0%} "
            f"${r.pnl:>8.2f} {r.overall_wr:>7.1%} {r.max_dd:>7.1%} "
            f"{int(r.total_trades):>7d} {r.sharpe:>7.2f}"
        )

    lines.append("=" * 72)
    lines.append(f"\nTop 20 by P&L (>={MIN_TRADES} trades):\n")
    top20 = df_v.sort_values("pnl", ascending=False).head(20)
    lines.append(f"{'#':>3} {'BUY':>5} {'SELL':>5} {'P&L':>9} "
                 f"{'WR':>7} {'DD':>7} {'trades':>7} "
                 f"{'buy_t':>7} {'sell_t':>7} {'sharpe':>7}")
    lines.append("-" * 72)
    for rank, (_, row) in enumerate(top20.iterrows(), 1):
        lines.append(
            f"{rank:>3} {row.buy_thresh:>4.0%} {row.sell_thresh:>4.0%} "
            f"${row.pnl:>8.2f} {row.overall_wr:>7.1%} {row.max_dd:>7.1%} "
            f"{int(row.total_trades):>7d} {int(row.n_buy):>7d} {int(row.n_sell):>7d} "
            f"{row.sharpe:>7.2f}"
        )

    text = "\n".join(lines)
    print("\n" + text)
    summary_file = out_path / "summary.txt"
    summary_file.write_text(text)
    print(f"\nSummary saved → {summary_file}")


# ── Heatmap plots ─────────────────────────────────────────────────────────────

def plot_heatmaps(df: pd.DataFrame, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plots.")
        return

    metrics   = {"P&L ($)": "pnl", "Sharpe": "sharpe",
                 "Win Rate": "overall_wr", "Max DD": "max_dd"}
    buy_vals  = sorted(df.buy_thresh.unique())
    sell_vals = sorted(df.sell_thresh.unique())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Threshold Grid Search — KXBTC15M v4 Model"
        f"  (★ = best with ≥{MIN_TRADES} trades,  ✕ = current 5%/13%)",
        fontsize=12, fontweight="bold",
    )

    for ax, (title, col) in zip(axes.flat, metrics.items()):
        matrix = np.full((len(buy_vals), len(sell_vals)), np.nan)
        for _, row in df.iterrows():
            bi = buy_vals.index(row.buy_thresh)
            si = sell_vals.index(row.sell_thresh)
            matrix[bi, si] = row[col]

        cmap = "RdYlGn" if col != "max_dd" else "RdYlGn_r"
        im   = ax.imshow(matrix, aspect="auto", cmap=cmap, origin="lower")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(sell_vals)))
        ax.set_xticklabels([f"{v:.0%}" for v in sell_vals], rotation=45, fontsize=7)
        ax.set_yticks(range(len(buy_vals)))
        ax.set_yticklabels([f"{v:.0%}" for v in buy_vals], fontsize=7)
        ax.set_xlabel("SELL threshold", fontsize=9)
        ax.set_ylabel("BUY threshold", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Only consider cells with enough trades for the star marker
        trade_matrix = np.full_like(matrix, np.nan)
        for _, row in df.iterrows():
            if row.total_trades >= MIN_TRADES:
                bi_ = buy_vals.index(row.buy_thresh)
                si_ = sell_vals.index(row.sell_thresh)
                trade_matrix[bi_, si_] = matrix[bi_, si_]
        masked = trade_matrix if col != "max_dd" else -trade_matrix
        if not np.all(np.isnan(masked)):
            flat_idx = np.nanargmax(masked)
            bi, si   = np.unravel_index(flat_idx, matrix.shape)
            ax.plot(si, bi, "w*", markersize=14)

        if 0.05 in buy_vals and 0.13 in sell_vals:
            ax.plot(sell_vals.index(0.13), buy_vals.index(0.05),
                    "wx", markersize=10, markeredgewidth=2)

    plt.tight_layout()
    plot_file = out_path / "heatmaps.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    print(f"Heatmap saved → {plot_file}")
    plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    OUT_PATH.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        print(f"ERROR: data file not found: {DATA_PATH}", file=sys.stderr)
        sys.exit(1)

    df1m = load_and_prepare(DATA_PATH)
    df15 = resample_15m(df1m)
    print(f"  {len(df15):,} 15-min bars after resample", flush=True)

    sig_cache = OUT_PATH / "bar_signals.csv"
    if sig_cache.exists():
        print(f"\nLoading cached signals from {sig_cache} …", flush=True)
        signals = pd.read_csv(sig_cache)
        print(f"  {len(signals):,} signals loaded", flush=True)
    else:
        signals = precompute_signals(df1m, df15)
        signals.to_csv(sig_cache, index=False)
        print(f"  Signals cached → {sig_cache}", flush=True)

    if len(signals) == 0:
        print("ERROR: No signals generated. Check data quality.", file=sys.stderr)
        sys.exit(1)

    grid = grid_search(signals)

    csv_file  = OUT_PATH / "threshold_grid.csv"
    json_file = OUT_PATH / "threshold_grid.json"
    grid.to_csv(csv_file, index=False)
    grid.to_json(json_file, orient="records", indent=2)
    print(f"\nGrid results saved → {csv_file}")
    print(f"Grid results saved → {json_file}")

    print_summary(grid, OUT_PATH)
    plot_heatmaps(grid, OUT_PATH)

    print("\nDone.")


if __name__ == "__main__":
    main()