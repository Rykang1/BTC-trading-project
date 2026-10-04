"""
live_trading.py

LIVE execution engine for Kalshi KXBTC15M. Trades the edges found by edge.get_signal().

⚠️  THIS TRADES REAL MONEY. Run --dry-run (paper mode) first and compare its results with
    the backtest in the calibration report before going live.

Usage
    python live_trading.py              # live
    python live_trading.py --dry-run    # paper trading: real signals and quotes, simulated
                                        # fills/cash, separate paper_* files
    python live_trading.py --reset      # archive history, reset state from the Kalshi balance
    python live_trading.py --once       # run a single cycle and exit (smoke test)

Telegram commands (accepted only from TELEGRAM_CHAT_ID)
    /status /recent /calib /stop /resume /help
    /settle [trade_id] yes|no   force-resolve a stuck position (verify on Kalshi first)
    /recalc                     rebuild running metrics from the trades CSV

Every minute
    A. settle finished positions (always, even when paused)
    B. reconcile with Kalshi's positions every few minutes (Kalshi is the source of truth)
    C. in minutes 1–12 of each window: get a signal, log it to *_signals.csv (every decision,
       so refit_calibration.py can monitor the live model without selection bias)
    D. if it qualifies: risk checks → re-quote if aged → IOC order → record the fill at
       Kalshi's reported average price and fee

Safety
    • no live orders on unfitted or stale calibration (edge.calibration_block_reason)
    • one position per market, MAX_OPEN_POSITIONS, total open-risk cap, daily loss stop
    • an order whose outcome is unknown (timeout/5xx) is looked up by client_order_id; if it
      still can't be resolved that market is blocked and reconciliation adopts any fill
    • sizing uses the cash on the market's own exchange shard (crypto = shard 2)
Run under a supervisor for crash recovery (e.g. systemd with Restart=always).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import signal as _signal
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT.parent / ".env")
load_dotenv(ROOT / ".env")

import edge  # noqa: E402
from edge import (  # noqa: E402
    DEFAULT_EXCHANGE_INDEX, ENTRY_MINUTES, KALSHI_SERIES, MAX_SPREAD_BUY, MIN_MINUTES_TO_CLOSE,
    MIN_NET_EDGE_BUY, MIN_NET_EDGE_SELL, SELL_MAX_SPREAD, SELL_MIN_BID, SIGNAL_MAX_AGE_SECONDS,
    WINDOW_MINUTES, blend_prob, calibration_age_days, calibration_block_reason,
    evaluate_edges, fetch_market, get_signal, kalshi_get, kalshi_post, kalshi_taker_fee,
    kelly_contracts, load_calibration, market_close_time, market_quote, parse_price,
    parse_time, quote_problem, taker_fee_rate,
)

# ── Config ────────────────────────────────────────────────────────────────────
# ⚠️  Review every constant in this block before deploying.

MARKET_NAME                  = "KXBTC15M"
CYCLE_SECOND                 = 3        # run each cycle at hh:mm:03 (Coinbase candle ready)
RECHECK_AFTER_SECONDS        = 5
STUCK_POSITION_ALERT_MINUTES = 5.0
MAX_CONSECUTIVE_CRASHES      = 10
CRASH_RETRY_SECONDS          = 10
RECONCILE_EVERY_MINUTES      = 5
ADOPT_UNTRACKED_POSITIONS    = True     # take over KXBTC15M positions found on Kalshi
MAX_OPEN_POSITIONS           = 2
MAX_TOTAL_RISK_FRACTION      = 0.20     # Σ max loss of open positions ≤ 20% of bankroll
MAX_DAILY_LOSS_FRACTION      = 0.10     # stop for the UTC day after losing 10% of its start equity
BANKROLL_CAP                 = float(os.getenv("BANKROLL_CAP", "0") or 0)   # 0 = use full equity
DRY_RUN_BANKROLL             = float(os.getenv("DRY_RUN_BANKROLL", "1000") or 1000)
AUTO_SHARD_TOPUP             = True     # (or set a target allocation in Kalshi's portal)
MIN_SHARD_BALANCE            = 50.0     # top up the crypto shard when below this
SHARD_TOPUP_RATIO            = 0.80
SHARD_TOPUP_KEEP             = 20.0
RECENT_SIGNALS_MAX           = 5

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Paths (live and paper never share files) ──────────────────────────────────

RESULTS_DIR = ROOT / "live_results"
TRADES_CSV  = RESULTS_DIR / "live_trades.csv"
SIGNALS_CSV = RESULTS_DIR / "live_signals.csv"
STATE_FILE  = RESULTS_DIR / "live_state.json"
LOG_FILE    = RESULTS_DIR / "live_log.txt"


def configure_paths(dry_run: bool) -> None:
    global TRADES_CSV, SIGNALS_CSV, STATE_FILE, LOG_FILE
    prefix = "paper" if dry_run else "live"
    TRADES_CSV  = RESULTS_DIR / f"{prefix}_trades.csv"
    SIGNALS_CSV = RESULTS_DIR / f"{prefix}_signals.csv"
    STATE_FILE  = RESULTS_DIR / f"{prefix}_state.json"
    LOG_FILE    = RESULTS_DIR / f"{prefix}_log.txt"


# ── Shared runtime state ──────────────────────────────────────────────────────
# The Telegram thread reads (/status) and mutates (/settle, /recalc) state while the
# main loop runs. Every access goes through _state_lock.

_trading_active = threading.Event()
_trading_active.set()
_state_lock     = threading.RLock()
_csv_lock       = threading.Lock()
_state_ref: dict = {}
_last_update_id = 0
_DRY_RUN        = False


def utcnow() -> datetime:
    return edge.utcnow()


def tg(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                      json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
                      timeout=10)
    except Exception:
        pass


def log(msg: str) -> None:
    line = f"[{utcnow():%Y-%m-%d %H:%M:%S UTC}] {msg}"
    print(line, flush=True)
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _num(v, nd=4):
    if isinstance(v, bool) or v is None:
        return "" if v is None else v
    if isinstance(v, (int, float)):
        return round(v, nd) if math.isfinite(v) else ""
    return v


# ── CSVs ──────────────────────────────────────────────────────────────────────

TRADE_COLUMNS = [
    "trade_id", "entered_at", "settled_at", "ticker", "strike", "direction", "n_contracts",
    "trade_price", "fill_price", "fill_count", "dollar_allocation", "total_fee", "fee_source",
    "net_cost", "model_prob", "prob", "market_mid", "raw_edge", "net_edge", "origin_price",
    "settlement_price", "settled_yes", "pnl", "portfolio_before", "portfolio_after",
    "kalshi_order_id", "client_order_id", "exchange_index", "vol_bucket",
    "calibration_version", "settlement_source", "yes_bid", "yes_ask", "minute_in_window",
    "b_open_bps", "sigma_window", "pass_reason",
]
SIGNAL_COLUMNS = [
    "ts", "ticker", "minute_in_window", "minutes_to_close", "strike", "origin_price",
    "b_open_bps", "sigma_window", "vol_bucket", "model_prob", "prob", "market_mid",
    "yes_bid", "yes_ask", "net_buy", "net_sell", "decision", "reason",
    "calibration_version", "venue_dev_bps",
]
_trade_cols: list[str] = list(TRADE_COLUMNS)
_signal_cols: list[str] = list(SIGNAL_COLUMNS)


def _ensure_csv(path: Path, columns: list[str]) -> list[str]:
    """Create, or migrate an older file to include the current columns (keeps extra ones)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=columns).writeheader()
        return list(columns)
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    if all(c in header for c in columns):
        return header
    merged = list(columns) + [c for c in header if c not in columns]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    shutil.copy2(path, path.with_suffix(".csv.bak"))
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=merged)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in merged})
    os.replace(tmp, path)
    log(f"  CSV {path.name} migrated ({len(rows)} rows; backup {path.with_suffix('.csv.bak').name})")
    return merged


def ensure_csvs() -> None:
    global _trade_cols, _signal_cols
    with _csv_lock:
        _trade_cols = _ensure_csv(TRADES_CSV, TRADE_COLUMNS)
        _signal_cols = _ensure_csv(SIGNALS_CSV, SIGNAL_COLUMNS)


def _append(path: Path, cols: list[str], row: dict) -> None:
    with _csv_lock:
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=cols, extrasaction="ignore").writerow(
                {c: _num(row.get(c, "")) for c in cols})


def log_row(row: dict) -> None:
    if not TRADES_CSV.exists():
        ensure_csvs()
    _append(TRADES_CSV, _trade_cols, row)


def log_signal(sig: dict, decision: str | None = None, reason: str | None = None) -> None:
    if not SIGNALS_CSV.exists():
        ensure_csvs()
    now = sig.get("now") or utcnow()
    row = {k: sig.get(k) for k in SIGNAL_COLUMNS}
    row.update(ts=now.isoformat(), decision=decision or sig.get("decision", "PASS"),
               reason=str(reason or sig.get("reason", "")).replace("\n", " ")[:200])
    _append(SIGNALS_CSV, _signal_cols, row)


# ── /recent ───────────────────────────────────────────────────────────────────

def _tail_rows(path: Path, n: int) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 131072))
        lines = f.read().decode(errors="ignore").splitlines()[1:]   # header or partial line
    rows = list(csv.DictReader(io.StringIO("\n".join(lines)), fieldnames=header))
    return rows[-n:]


def _bar(p: float | None, width: int = 14) -> str:
    if p is None:
        return "n/a"
    filled = int(round(max(0.0, min(1.0, p)) * width))
    return "█" * filled + "░" * (width - filled)


def _pf(v) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _fmt_recent_row(r: dict) -> str:
    decision = r.get("decision") or "PASS"
    icon = {"PASS": "⚪", "BUY YES": "🟢", "SELL YES": "🔴"}.get(decision, "⚪")
    ts = (parse_time(r.get("ts")) or utcnow()).strftime("%H:%M:%S UTC")
    p, pm, mid = _pf(r.get("prob")), _pf(r.get("model_prob")), _pf(r.get("market_mid"))
    lines = [f"{icon} <b>{ts}  {decision}</b>  {r.get('ticker', '-')}  m={r.get('minute_in_window', '-')}"]
    if p is not None:
        extra = f" (model {pm:.1%})" if pm is not None and abs(pm - p) > 0.0005 else ""
        lines.append(f"Model:  {p:.1%}{extra}  [{_bar(p)}]  ({r.get('vol_bucket') or '-'})")
    lines.append(f"Kalshi: {mid:.1%}  [{_bar(mid)}]  bid={r.get('yes_bid')} ask={r.get('yes_ask')}"
                 if mid is not None else "Kalshi: no quote reached")
    nb, ns = _pf(r.get("net_buy")), _pf(r.get("net_sell"))
    if nb is not None or ns is not None:
        lines.append(f"Net edge: buy {nb:+.2%} / sell {ns:+.2%}" if nb is not None and ns is not None
                     else "Net edge: n/a")
    if r.get("reason"):
        lines.append(f"Reason: {r['reason'][:110]}")
    return "\n".join(lines)


def recent_signals_text() -> str:
    rows = _tail_rows(SIGNALS_CSV, RECENT_SIGNALS_MAX)
    if not rows:
        return "No signal analyses recorded yet."
    return (f"🔍 <b>Last {len(rows)} decisions [{MARKET_NAME}]</b>\n\n"
            + "\n\n".join(_fmt_recent_row(r) for r in reversed(rows)))


# ── Metrics (O(1) running accumulator) ────────────────────────────────────────

def _empty_acc() -> dict:
    return {"n": 0, "sum_pnl": 0.0, "sum_pnl_sq": 0.0, "sum_brier": 0.0}


def _acc_add(acc: dict, pnl: float, prob: float, yes: float) -> None:
    acc["n"] += 1
    acc["sum_pnl"] += pnl
    acc["sum_pnl_sq"] += pnl * pnl
    acc["sum_brier"] += (prob - yes) ** 2


def acc_from_csv() -> dict:
    acc = _empty_acc()
    if not TRADES_CSV.exists():
        return acc
    with open(TRADES_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("direction") in ("PASS", "", None) or not r.get("settled_at"):
                continue
            p = _pf(r.get("prob")) if _pf(r.get("prob")) is not None else _pf(r.get("model_prob"))
            pnl, y = _pf(r.get("pnl")), _pf(r.get("settled_yes"))
            if None not in (p, pnl, y):
                _acc_add(acc, pnl, p, y)
    return acc


def compute_metrics(state: dict) -> dict:
    acc = state.get("metrics_acc") or _empty_acc()
    n = acc["n"]
    if n < 2:
        return {"n": n}
    mean = acc["sum_pnl"] / n
    var = (acc["sum_pnl_sq"] - n * mean ** 2) / (n - 1)
    sd = max(var, 0.0) ** 0.5
    return {"n": n, "sharpe": round(mean / sd * n ** 0.5, 4) if sd > 0 else 0.0,
            "brier": round(acc["sum_brier"] / n, 4)}


def _metrics_line(state: dict) -> str:
    m = compute_metrics(state)
    return "" if m.get("n", 0) < 2 else \
        f"\n📊 t-stat: {m['sharpe']:+.2f}  Brier: {m['brier']:.4f}  (n={m['n']})"


# ── State ─────────────────────────────────────────────────────────────────────

def _default_state(cash: float) -> dict:
    return {
        "portfolio_value": cash, "available_balance": cash, "cash_total": cash,
        "paper_cash": cash, "trade_count": 0, "win_count": 0, "loss_count": 0,
        "total_pnl": 0.0, "open_positions": [], "next_trade_id": 1,
        "metrics_acc": _empty_acc(), "exchange_index": DEFAULT_EXCHANGE_INDEX,
        "day": "", "day_start_equity": cash, "day_pnl": 0.0, "day_stop_hit": False,
    }


def _migrate_state(state: dict) -> dict:
    if "open_position" in state and "open_positions" not in state:
        op = state.pop("open_position")
        state["open_positions"] = [op] if op else []
    state.setdefault("open_positions", [])
    state.setdefault("next_trade_id", state.get("trade_count", 0) + 1 + len(state["open_positions"]))
    if "metrics_acc" not in state:
        state["metrics_acc"] = acc_from_csv()
    for k, v in _default_state(state.get("portfolio_value", 0.0)).items():
        state.setdefault(k, v)
    for p in state["open_positions"]:            # positions written by the old version
        p.setdefault("dir_key", "buy" if p.get("direction") == "BUY YES" else "sell")
        p.setdefault("prob", p.get("model_prob", 0.5))
        p.setdefault("exchange_index", DEFAULT_EXCHANGE_INDEX)
    return state


def save_state(state: dict) -> None:
    """Atomic write: a crash mid-save can never leave a truncated state file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp, STATE_FILE)


def _initial_cash(dry_run: bool) -> float:
    bal = fetch_balances(quiet=dry_run) if (not dry_run or edge.KALSHI_KEY_ID) else None
    if bal is not None:
        return bal["cash_total"]
    if dry_run:
        return DRY_RUN_BANKROLL
    raise RuntimeError("Could not read the Kalshi balance — check API keys before trading live.")


def load_state(dry_run: bool) -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return _migrate_state(json.load(f))
    cash = _initial_cash(dry_run)
    log(f"First run — starting {'paper' if dry_run else 'live'} state with ${cash:.2f}")
    return _default_state(cash)


def reset_state(dry_run: bool) -> dict:
    stamp = utcnow().strftime("%Y%m%dT%H%M%SZ")
    for p in (TRADES_CSV, SIGNALS_CSV, STATE_FILE):
        if p.exists():
            p.rename(p.with_name(f"{p.stem}_archived_{stamp}{p.suffix}"))   # never delete history
    state = _default_state(_initial_cash(dry_run))
    save_state(state)
    log(f"State reset (old files archived with suffix _archived_{stamp}). "
        f"Starting cash ${state['cash_total']:.2f}")
    return state


# ── Balances (shard-aware) ────────────────────────────────────────────────────

def fetch_balances(quiet: bool = False) -> dict | None:
    """
    Kalshi GET /portfolio/balance → {"cash_total", "breakdown": {exchange_index: dollars}}.
    `balance` is aggregate cash in cents; balance_breakdown[].balance is per-shard dollars.
    """
    try:
        data = kalshi_get("/portfolio/balance", auth=True)
    except Exception as e:
        if not quiet:
            log(f"  WARNING: balance fetch failed: {e}")
        return None
    cash = _pf(data.get("balance_dollars"))
    if cash is None:
        cents = _pf(data.get("balance"))
        cash = cents / 100.0 if cents is not None else None
    if cash is None:
        return None
    breakdown: dict[int, float] = {}
    for b in data.get("balance_breakdown") or []:
        try:
            breakdown[int(b.get("exchange_index"))] = float(b.get("balance"))
        except (TypeError, ValueError):
            continue
    if breakdown and cash > 0 and sum(breakdown.values()) > 1.5 * cash:   # cents, not dollars
        breakdown = {k: v / 100.0 for k, v in breakdown.items()}
    return {"cash_total": cash, "breakdown": breakdown}


def shard_cash(state: dict, shard: int) -> float:
    bd = state.get("shard_breakdown") or {}
    if bd:
        return float(bd.get(str(shard), bd.get(shard, 0.0)))
    return float(state.get("cash_total", 0.0))


def open_cost_basis(state: dict) -> float:
    return sum(p["dollar_allocation"] for p in state.get("open_positions", []))


def open_risk(state: dict) -> float:
    return sum(p["net_cost"] for p in state.get("open_positions", []))


def refresh_balances(state: dict, dry_run: bool) -> bool:
    if dry_run:
        state["cash_total"] = state["paper_cash"]
        state["shard_breakdown"] = {}
    else:
        bal = fetch_balances()
        if bal is None:
            return False
        state["cash_total"] = bal["cash_total"]
        state["shard_breakdown"] = {str(k): v for k, v in bal["breakdown"].items()}
    state["available_balance"] = shard_cash(state, state.get("exchange_index", DEFAULT_EXCHANGE_INDEX))
    state["portfolio_value"] = state["cash_total"] + open_cost_basis(state)
    return True


def bankroll(state: dict) -> float:
    eq = state.get("portfolio_value", 0.0)
    return min(eq, BANKROLL_CAP) if BANKROLL_CAP > 0 else eq


def transfer_to_shard(amount_dollars: float, from_shard: int, to_shard: int) -> bool:
    try:
        resp = kalshi_post("/portfolio/intra_exchange_instance_transfer", {
            "amount": int(amount_dollars * 100),
            "source_exchange_shard": from_shard,
            "destination_exchange_shard": to_shard,
        })
        log(f"  Shard transfer: ${amount_dollars:.2f} shard {from_shard} → {to_shard}  resp={resp}")
        return True
    except Exception as e:
        log(f"  Shard transfer FAILED: {e}")
        tg(f"⚠️ <b>Shard transfer failed</b>\n{e}")
        return False


def maybe_top_up_shard(state: dict, ctx: "CycleContext", force: bool = False) -> None:
    if not AUTO_SHARD_TOPUP:
        return
    now = utcnow()
    if not force and ctx.last_topup and now - ctx.last_topup < timedelta(minutes=30):
        return
    shard = int(state.get("exchange_index", DEFAULT_EXCHANGE_INDEX))
    bd = state.get("shard_breakdown") or {}
    if not bd or shard == 0:
        return
    s_bal, s0 = shard_cash(state, shard), float(bd.get("0", 0.0))
    if s_bal >= MIN_SHARD_BALANCE:
        return
    ctx.last_topup = now
    if s0 > MIN_SHARD_BALANCE:
        amount = min(s0 * SHARD_TOPUP_RATIO, s0 - SHARD_TOPUP_KEEP)
        log(f"  Shard {shard} has ${s_bal:.2f} — moving ${amount:.2f} from shard 0")
        if transfer_to_shard(amount, 0, shard):
            time.sleep(2)
            refresh_balances(state, False)
    else:
        log(f"  WARNING: shard {shard} has ${s_bal:.2f} and shard 0 can't top it up")
        tg(f"⚠️ <b>Shard {shard} underfunded [{MARKET_NAME}]</b> (${s_bal:.2f}) — "
           f"deposit funds or set a target allocation in Kalshi.")


# ── Orders ────────────────────────────────────────────────────────────────────

def lookup_order(ticker: str, client_order_id: str, tries: int = 3) -> dict | None:
    """Find an order by client_order_id. None = lookup failed; fill_count 0 = not placed."""
    for _ in range(tries):
        time.sleep(1.5)
        try:
            data = kalshi_get("/portfolio/orders", {"ticker": ticker, "limit": 100}, auth=True)
        except Exception as e:
            log(f"  ORDER LOOKUP failed: {e}")
            continue
        for o in data.get("orders") or []:
            if o.get("client_order_id") != client_order_id:
                continue
            fc = _pf(o.get("fill_count_fp")) or _pf(o.get("fill_count")) or 0.0
            fee = sum(_pf(o.get(k)) or 0.0 for k in ("taker_fees_dollars", "maker_fees_dollars"))
            cost = sum(_pf(o.get(k)) or 0.0 for k in ("taker_fill_cost_dollars", "maker_fill_cost_dollars"))
            return {"order_id": o.get("order_id", ""), "fill_count": int(round(fc)),
                    "fee": fee, "cost": cost}
        return {"fill_count": 0, "not_found": True}
    return None


def place_order(ticker: str, dir_key: str, n: int, price: float, exchange_index: int,
                dry_run: bool) -> dict:
    """
    IOC limit order via Create Order (V2). Returns
        {"status": "filled"|"none"|"unknown", "fill_count", "fill_price", "fee", "fee_source", ...}
    """
    coid = str(uuid.uuid4())
    body = {
        "ticker": ticker, "client_order_id": coid,
        "side": "bid" if dir_key == "buy" else "ask",      # V2 is YES-only: ask = sell YES / buy NO
        "count": str(int(n)), "price": f"{price:.4f}",
        "time_in_force": "immediate_or_cancel",
        "self_trade_prevention_type": "taker_at_cross",
        "exchange_index": int(exchange_index),
    }
    log(f"  ORDER: {dir_key.upper()} {n} @ {price:.4f}  side={body['side']}  [{ticker}]  "
        f"shard={exchange_index}  dry_run={dry_run}")
    base = {"client_order_id": coid, "order_id": "", "fill_count": 0, "fill_price": price,
            "fee": 0.0, "fee_source": "none"}
    if dry_run:
        return {**base, "status": "filled", "order_id": "DRY-RUN", "fill_count": int(n),
                "fee": kalshi_taker_fee(int(n), price), "fee_source": "estimate"}
    try:
        resp = kalshi_post("/portfolio/events/orders", body)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else None
        text = e.response.text[:300] if e.response is not None else str(e)
        if code is not None and 400 <= code < 500 and code != 408:
            log(f"  ORDER REJECTED: {code} {text}")
            tg(f"⚠️ <b>Order rejected [{MARKET_NAME}]</b>\n{code}: {text[:200]}")
            return {**base, "status": "none", "error": f"{code} {text}"}
        log(f"  ORDER UNCERTAIN ({code} {text}) — looking it up")
        resp = None
    except (requests.Timeout, requests.ConnectionError) as e:
        log(f"  ORDER UNCERTAIN ({type(e).__name__}) — looking it up")
        resp = None

    if resp is None:
        found = lookup_order(ticker, coid)
        if found is None:
            return {**base, "status": "unknown", "error": "order lookup failed"}
        if found.get("not_found") or found["fill_count"] == 0:
            return {**base, "status": "none", "error": "not found / no fill after lookup"}
        fc = found["fill_count"]
        avg = found["cost"] / fc if dir_key == "buy" and fc else 0.0
        fill = avg if dir_key == "buy" and 0.0 < avg <= price + 1e-6 else price
        return {**base, "status": "filled", "order_id": found["order_id"], "fill_count": fc,
                "fill_price": fill, "fee": found["fee"] or kalshi_taker_fee(fc, fill),
                "fee_source": "order_lookup" if found["fee"] else "estimate"}

    fc = int(round(_pf(resp.get("fill_count")) or 0.0))
    log(f"  ORDER RESULT: id={resp.get('order_id')} filled={fc}/{n} "
        f"avg={resp.get('average_fill_price')} fee/contract={resp.get('average_fee_paid')}")
    if fc <= 0:
        return {**base, "status": "none", "order_id": resp.get("order_id", ""),
                "error": "IOC zero fill"}
    fill = parse_price(resp.get("average_fill_price")) or price
    per_fee = _pf(resp.get("average_fee_paid"))
    return {**base, "status": "filled", "order_id": resp.get("order_id", ""), "fill_count": fc,
            "fill_price": fill,
            "fee": per_fee * fc if per_fee is not None else kalshi_taker_fee(fc, fill),
            "fee_source": "kalshi" if per_fee is not None else "estimate"}


# ── Reconciliation with Kalshi ────────────────────────────────────────────────

def fetch_series_positions() -> dict[str, dict] | None:
    out: dict[str, dict] = {}
    cursor = None
    for _ in range(20):
        params = {"count_filter": "position", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        try:
            data = kalshi_get("/portfolio/positions", params, auth=True)
        except Exception as e:
            log(f"  RECONCILE: positions fetch failed: {e}")
            return None
        for p in data.get("market_positions") or []:
            t = p.get("ticker") or p.get("market_ticker") or ""
            if not t.startswith(KALSHI_SERIES + "-"):
                continue
            pos = _pf(p.get("position_fp"))
            if pos is None:
                pos = _pf(p.get("position"))
            if pos is None or abs(pos) < 1e-9:
                continue
            out[t] = {"position": pos, "exposure": _pf(p.get("market_exposure_dollars")) or 0.0,
                      "fees": _pf(p.get("fees_paid_dollars")) or 0.0}
        cursor = data.get("cursor")
        if not cursor:
            break
    return out


def reconcile_positions(state: dict, ctx: "CycleContext", now: datetime) -> None:
    kalshi = fetch_series_positions()
    if kalshi is None:
        return
    expected: dict[str, float] = {}
    for p in state["open_positions"]:
        sign = 1 if p.get("dir_key") == "buy" else -1
        expected[p["ticker"]] = expected.get(p["ticker"], 0) + sign * p["n_contracts"]

    for t, k in kalshi.items():
        exp = expected.get(t, 0)
        if abs(k["position"] - exp) < 1e-6:
            continue
        key = f"{t}:{k['position']:.0f}"
        if t not in expected and ADOPT_UNTRACKED_POSITIONS:
            adopt_position(state, t, k, now)
            ctx.blocked_tickers.discard(t)
        elif key not in ctx.mismatch_alerted:
            msg = (f"Position mismatch on {t}: Kalshi {k['position']:+.0f}, bot {exp:+.0f}. "
                   f"Bot accounting is not changed automatically — check Kalshi.")
            log(f"  RECONCILE: {msg}")
            tg(f"⚠️ <b>Position mismatch [{MARKET_NAME}]</b>\n{msg}")
        ctx.mismatch_alerted.add(key)

    for p in state["open_positions"]:          # bot thinks it holds it, Kalshi shows nothing
        close = parse_time(p["close_time"])
        opened = parse_time(p["entered_at"])
        if (p["ticker"] not in kalshi and close and close > now and opened
                and now - opened > timedelta(minutes=2)
                and f"{p['ticker']}:missing" not in ctx.mismatch_alerted):
            ctx.mismatch_alerted.add(f"{p['ticker']}:missing")
            msg = f"{p['trade_id']} {p['ticker']} is open in the bot but not on Kalshi."
            log(f"  RECONCILE: {msg}")
            tg(f"⚠️ <b>Position missing on Kalshi [{MARKET_NAME}]</b>\n{msg}")


def adopt_position(state: dict, ticker: str, k: dict, now: datetime) -> None:
    try:
        m = fetch_market(ticker)
    except Exception as e:
        log(f"  RECONCILE: can't adopt {ticker}: {e}")
        return
    close = market_close_time(m)
    n = int(round(abs(k["position"])))
    if close is None or n == 0:
        return
    buy = k["position"] > 0
    unit = k["exposure"] / n if n and k["exposure"] > 0 else 0.5
    price = min(max(unit if buy else 1.0 - unit, 0.01), 0.99)
    alloc = n * (price if buy else 1.0 - price)
    pos = {
        "trade_id": f"T{state['next_trade_id']:04d}", "entered_at": now.isoformat(),
        "ticker": ticker, "strike": edge.extract_strike(m) or 0.0, "close_time": close.isoformat(),
        "direction": "BUY YES" if buy else "SELL YES", "dir_key": "buy" if buy else "sell",
        "n_contracts": n, "trade_price": price, "fill_price": price, "fill_count": n,
        "dollar_allocation": alloc, "total_fee": k["fees"], "fee_source": "kalshi_position",
        "net_cost": alloc + k["fees"], "model_prob": 0.5, "prob": 0.5, "market_mid": "",
        "raw_edge": 0.0, "net_edge": 0.0, "origin_price": 0.0, "kalshi_order_id": "ADOPTED",
        "client_order_id": "", "exchange_index": edge.market_exchange_index(m),
        "vol_bucket": "", "calibration_version": "", "untracked": True,
    }
    state["open_positions"].append(pos)
    state["next_trade_id"] += 1
    save_state(state)
    msg = f"Adopted untracked {pos['direction']} {n}x {ticker} @≈{price:.2f} as {pos['trade_id']}."
    log(f"  RECONCILE: {msg}")
    tg(f"⚠️ <b>Untracked position adopted [{MARKET_NAME}]</b>\n{msg}")


# ── Settlement ────────────────────────────────────────────────────────────────

def fetch_market_result(ticker: str) -> tuple[bool | None, str]:
    try:
        m = fetch_market(ticker)
    except Exception as e:
        log(f"  SETTLE: market fetch failed for {ticker}: {e}")
        return None, ""
    result = (m.get("result") or "").lower()
    if result not in ("yes", "no"):
        return None, ""
    return result == "yes", str(m.get("expiration_value") or m.get("settlement_value") or "")


def apply_settlement(state: dict, pos: dict, yes_won: bool, now: datetime, source: str,
                     settlement_value: str = "") -> dict:
    """Shared accounting for automatic and manual settlement. Returns the CSV row."""
    n, q, fee = pos["n_contracts"], pos["trade_price"], pos["total_fee"]
    y = 1.0 if yes_won else 0.0
    buy = pos.get("dir_key", "buy") == "buy"
    net_pnl = (n * (y - q) if buy else n * (q - y)) - fee
    before = state["portfolio_value"]

    state["open_positions"] = [p for p in state["open_positions"] if p["trade_id"] != pos["trade_id"]]
    state["total_pnl"] += net_pnl
    state["trade_count"] += 1
    state["win_count" if net_pnl > 0 else "loss_count"] += 1
    state["day_pnl"] = state.get("day_pnl", 0.0) + net_pnl
    _acc_add(state.setdefault("metrics_acc", _empty_acc()), net_pnl,
             float(pos.get("prob", pos.get("model_prob", 0.5))), y)
    if _DRY_RUN:
        state["paper_cash"] += n * y if buy else n * (1.0 - y)
    if not refresh_balances(state, _DRY_RUN):
        state["portfolio_value"] = before + net_pnl
    after = before + net_pnl

    row = {k: pos.get(k, "") for k in TRADE_COLUMNS}
    row.update(settled_at=now.isoformat(), settlement_price=settlement_value or "N/A",
               settled_yes=int(yes_won), pnl=net_pnl, portfolio_before=before,
               portfolio_after=after, settlement_source=source,
               pass_reason="MANUAL SETTLEMENT" if source == "manual" else "")
    return row


def settle_positions(state: dict, now: datetime) -> list[dict]:
    rows = []
    for pos in list(state.get("open_positions", [])):
        close = parse_time(pos["close_time"])
        if close is None or now < close:
            continue
        yes_won, value = fetch_market_result(pos["ticker"])
        if yes_won is None:
            continue
        rows.append(apply_settlement(state, pos, yes_won, now, "kalshi", value))
    return rows


def announce_settlement(row: dict, state: dict) -> None:
    pnl = row["pnl"]
    manual = row["settlement_source"] == "manual"
    n_left = len(state.get("open_positions", []))
    log(f"  ✓ Settled {row['ticker']}{' (MANUAL)' if manual else ''}  P&L=${pnl:+.2f}  "
        f"Equity=${state['portfolio_value']:,.2f}  Still open: {n_left}")
    tg(f"{'🔧 ' if manual else ''}{'✅ WIN' if pnl > 0 else '❌ LOSS'} <b>Position settled"
       f"{' (manual)' if manual else ''} [{MARKET_NAME}]</b>\n"
       f"Ticker: {row['ticker']}\nDirection: {row['direction']}\n"
       f"YES won: {'Yes' if row['settled_yes'] else 'No'}\nP&L: <b>${pnl:+.2f}</b>\n"
       f"Equity: <b>${state['portfolio_value']:,.2f}</b>\n"
       f"Today: ${state.get('day_pnl', 0):+.2f}  Total: ${state['total_pnl']:+,.2f}  "
       f"W:{state['win_count']} / L:{state['loss_count']}"
       f"{f'{chr(10)}Still open: {n_left}' if n_left else ''}{_metrics_line(state)}")


def roll_day(state: dict, now: datetime) -> None:
    today = now.strftime("%Y-%m-%d")
    if state.get("day") != today:
        state.update(day=today, day_start_equity=state.get("portfolio_value", 0.0),
                     day_pnl=0.0, day_stop_hit=False)


def check_daily_stop(state: dict) -> None:
    limit = MAX_DAILY_LOSS_FRACTION * max(state.get("day_start_equity", 0.0), 1e-9)
    if not state.get("day_stop_hit") and state.get("day_pnl", 0.0) <= -limit:
        state["day_stop_hit"] = True
        log(f"🛑 Daily loss stop: ${state['day_pnl']:+.2f} today (limit −${limit:.2f}).")
        tg(f"🛑 <b>Daily loss stop [{MARKET_NAME}]</b>\nToday's P&L ${state['day_pnl']:+.2f} "
           f"hit the −{MAX_DAILY_LOSS_FRACTION:.0%} limit. No new trades until 00:00 UTC "
           f"(or /resume). Settlement continues.")


def force_settle(selector: str | None, yes_won: bool) -> None:
    """Manual settlement from Telegram — bookkeeping only; Kalshi settles the money itself."""
    with _state_lock:
        state = _state_ref
        positions = state.get("open_positions", [])
        if not positions:
            tg("⚠️ No open positions to settle.")
            return
        listing = "\n".join(f"  {p['trade_id']}: {p['ticker']}" for p in positions)
        if selector:
            matches = [p for p in positions if selector in (p["trade_id"], p["ticker"])]
            if not matches:
                tg(f"⚠️ No position matching <code>{selector}</code>.\nOpen positions:\n{listing}")
                return
            pos = matches[0]
        elif len(positions) == 1:
            pos = positions[0]
        else:
            tg(f"⚠️ Multiple positions open — specify a trade_id:\n{listing}\n\n"
               f"Usage: <b>/settle TRADE_ID yes|no</b>")
            return
        row = apply_settlement(state, pos, yes_won, utcnow(), "manual", "MANUAL")
        log_row(row)
        save_state(state)
        log(f"  MANUAL SETTLEMENT: {pos['ticker']}  yes_won={yes_won}")
        announce_settlement(row, state)


# ── Telegram ──────────────────────────────────────────────────────────────────

HELP_TEXT = (
    "<b>Commands</b>\n"
    "/status — equity, open positions, today's P&L, calibration\n"
    "/recent — last 5 decisions: model vs Kalshi, net edge, reason\n"
    "/calib — calibration version, age and holdout quality\n"
    "/stop — pause new trades (settlement continues)\n"
    "/resume — resume trading (also clears today's loss stop)\n"
    "/settle [trade_id] yes|no — force-resolve a stuck position\n"
    "/recalc — rebuild metrics from the trades CSV"
)


def _calib_text() -> str:
    p = load_calibration()
    age = calibration_age_days(p)
    hm = p.get("holdout_metrics") or {}
    c = hm.get("candidate") or {}
    mk = (hm.get("market") or {}).get("market_mid") or {}
    lk = p["link"]
    block = calibration_block_reason(p)
    return (f"🧪 <b>Calibration</b>\nVersion: {p['version']} "
            f"({'fitted' if p['fitted'] else 'UNFITTED'})\n"
            f"Age: {'n/a' if age is None else f'{age:.1f} days'}\n"
            f"Holdout log-loss: {c.get('log_loss', 'n/a')}  ECE: {c.get('ece', 'n/a')}\n"
            f"Kalshi mid log-loss (same rows): {mk.get('log_loss', 'n/a')}\n"
            f"Market blend: {'ON' if p['market_blend']['enabled'] else 'off'}\n"
            f"scale={lk['scale']:.3f} ρ={lk['rho']:+.2f} ν={lk['nu']:.1f} "
            f"season={p.get('season_mode', 'et_profile')}\n"
            + (f"⛔ {block}" if block else "✅ OK for live trading"))


def _status_text() -> str:
    with _state_lock:
        s = _state_ref
        positions = s.get("open_positions", [])
        pos_text = ("Open positions ({}):\n".format(len(positions)) + "\n".join(
            f"  {p['trade_id']}: {p['direction']} {p['n_contracts']}x [{p['ticker']}] "
            f"@ {p['trade_price']:.4f}" for p in positions)) if positions else "No open positions"
        block = calibration_block_reason(load_calibration())
        return (f"📊 <b>Status [{MARKET_NAME}]{' PAPER' if _DRY_RUN else ''}</b>\n"
                f"Trading: {'▶️ Active' if _trading_active.is_set() else '🛑 Paused'}"
                f"{' (daily loss stop)' if s.get('day_stop_hit') else ''}\n"
                f"Equity: <b>${s.get('portfolio_value', 0):,.2f}</b>  "
                f"(shard cash ${s.get('available_balance', 0):,.2f})\n"
                f"Today: ${s.get('day_pnl', 0):+,.2f}   Total P&L: ${s.get('total_pnl', 0):+,.2f}\n"
                f"Trades: {s.get('trade_count', 0)} (W:{s.get('win_count', 0)} / "
                f"L:{s.get('loss_count', 0)})\n{pos_text}\n"
                f"Calibration: {load_calibration()['version']}"
                f"{' ⛔ ' + block if block else ''}{_metrics_line(s)}")


def handle_command(text: str) -> None:
    parts = text.strip().split()
    cmd = parts[0].lower().split("@")[0] if parts else ""
    if cmd in ("/stop", "stop"):
        _trading_active.clear()
        log("🛑 Trading PAUSED via Telegram.")
        tg("🛑 <b>Trading paused.</b> Settlement continues. Send /resume to restart.")
    elif cmd in ("/resume", "resume"):
        _trading_active.set()
        with _state_lock:
            _state_ref["day_stop_hit"] = False
        log("▶️ Trading RESUMED via Telegram.")
        tg("▶️ <b>Trading resumed.</b>")
    elif cmd in ("/status", "status"):
        tg(_status_text())
    elif cmd in ("/recent", "recent", "/last5", "last5"):
        tg(recent_signals_text())
    elif cmd in ("/calib", "calib"):
        tg(_calib_text())
    elif cmd in ("/settle", "settle"):
        rest = parts[1:]
        if len(rest) == 1 and rest[0].lower() in ("yes", "no"):
            force_settle(None, rest[0].lower() == "yes")
        elif len(rest) == 2 and rest[1].lower() in ("yes", "no"):
            force_settle(rest[0], rest[1].lower() == "yes")
        else:
            tg("Usage: <b>/settle [trade_id] yes|no</b>\ntrade_id is optional when exactly one "
               "position is open. Always verify the result on Kalshi first.")
    elif cmd in ("/recalc", "recalc"):
        with _state_lock:
            _state_ref["metrics_acc"] = acc_from_csv()
            save_state(_state_ref)
        tg(f"🔄 Metrics rebuilt from CSV.{_metrics_line(_state_ref)}")
    elif cmd in ("/help", "help", "/start"):
        tg(HELP_TEXT)


def poll_telegram_commands() -> None:
    global _last_update_id
    backoff = 2.0
    while True:
        try:
            resp = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                                params={"offset": _last_update_id + 1, "timeout": 30}, timeout=40)
            resp.raise_for_status()
            backoff = 2.0
            for update in resp.json().get("result", []):
                _last_update_id = update["update_id"]
                msg = update.get("message") or {}
                if str((msg.get("chat") or {}).get("id", "")) != str(TELEGRAM_CHAT_ID):
                    continue
                text = msg.get("text") or ""
                if text:
                    try:
                        handle_command(text)
                    except Exception as e:
                        log(f"Telegram command error ({text!r}): {type(e).__name__}: {e}")
                        tg(f"⚠️ Command failed: {type(e).__name__}: {e}")
            time.sleep(1)
        except Exception as e:
            log(f"Telegram poll error (retry in {backoff:.0f}s): {e}")
            time.sleep(backoff)
            backoff = min(backoff * 2, 300.0)


# ── One trading cycle ─────────────────────────────────────────────────────────

class CycleContext:
    """State that lives across cycles but is not persisted."""

    def __init__(self) -> None:
        self.stuck_alert_for: set[str] = set()
        self.mismatch_alerted: set[str] = set()
        self.blocked_tickers: set[str] = set()     # markets with an unresolved order
        self.last_reconcile: datetime | None = None
        self.last_topup: datetime | None = None
        self.last_error_alert: dict[str, datetime] = {}
        self.last_pause_log: datetime | None = None


def size_order(prob: float, price: float, dir_key: str, state: dict, cash: float,
               min_edge: float) -> tuple[int, float, float, float, str]:
    """Kelly size → open-risk cap → exact-fee edge check. Returns (n, alloc, fee, edge, why)."""
    n, _ = kelly_contracts(prob, price, bankroll(state), cash, dir_key)
    unit = (price if dir_key == "buy" else 1.0 - price) + taker_fee_rate(price)
    room = MAX_TOTAL_RISK_FRACTION * bankroll(state) - open_risk(state)
    n = min(n, max(int(room / unit), 0)) if unit > 0 else 0
    if n <= 0:
        return 0, 0.0, 0.0, 0.0, "Kelly/risk caps round to 0 contracts"
    fee = kalshi_taker_fee(n, price)
    edge_exact = (prob - price if dir_key == "buy" else price - prob) - fee / n
    if edge_exact < min_edge:
        return 0, 0.0, 0.0, edge_exact, f"edge {edge_exact:+.2%} after exact fee < {min_edge:.0%}"
    return n, n * (price if dir_key == "buy" else 1.0 - price), fee, edge_exact, ""


def run_one_cycle(state: dict, dry_run: bool, ctx: CycleContext) -> str:
    with _state_lock:
        return _cycle_body(state, dry_run, ctx)


def _cycle_body(state: dict, dry_run: bool, ctx: CycleContext) -> str:
    now = utcnow()
    roll_day(state, now)

    # ── A. Settlement (always, even when paused) ──────────────────────────────
    settled = settle_positions(state, now)
    for row in settled:
        log_row(row)
        ctx.stuck_alert_for.discard(row["trade_id"])
        announce_settlement(row, state)
    if settled:
        check_daily_stop(state)
        save_state(state)

    for pos in state.get("open_positions", []):
        close = parse_time(pos["close_time"])
        overdue = (now - close).total_seconds() / 60 if close else 0.0
        if overdue > STUCK_POSITION_ALERT_MINUTES and pos["trade_id"] not in ctx.stuck_alert_for:
            ctx.stuck_alert_for.add(pos["trade_id"])
            log(f"  STUCK POSITION: {pos['ticker']} overdue by {overdue:.1f} min")
            tg(f"⚠️ <b>Stuck position [{MARKET_NAME}]</b>\n{pos['ticker']} closed {overdue:.1f} min "
               f"ago but hasn't settled.\nCheck the result on Kalshi, then send:\n"
               f"<b>/settle {pos['trade_id']} yes</b>  or  <b>/settle {pos['trade_id']} no</b>")

    # ── B. Reconcile with Kalshi ──────────────────────────────────────────────
    if not dry_run and (ctx.last_reconcile is None
                        or now - ctx.last_reconcile >= timedelta(minutes=RECONCILE_EVERY_MINUTES)):
        reconcile_positions(state, ctx, now)
        ctx.last_reconcile = now

    # ── C. Pause / daily stop / window ────────────────────────────────────────
    if not _trading_active.is_set():
        if ctx.last_pause_log is None or now - ctx.last_pause_log > timedelta(minutes=10):
            log("  ⏸ Trading paused — waiting for /resume ...")
            ctx.last_pause_log = now
        return "paused"
    if state.get("day_stop_hit"):
        return "sleep"
    window_start = now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)
    minute = int((now - window_start).total_seconds() // 60)
    if minute not in ENTRY_MINUTES:
        log(f"  Outside entry minutes (minute {minute} of window)  | open positions: "
            f"{len(state['open_positions'])}")
        return "sleep"
    log(f"\n[{now:%H:%M:%S UTC}] Window {window_start:%H:%M} minute {minute}  "
        f"open positions: {len(state['open_positions'])}")

    # ── D. Balances ───────────────────────────────────────────────────────────
    if not refresh_balances(state, dry_run):
        log("  BALANCE: fetch failed — skipping this cycle")
        return "sleep"
    if not dry_run:
        maybe_top_up_shard(state, ctx)

    # ── E. Signal (computed and logged every minute, even when we can't trade) ─
    try:
        sig = get_signal(bankroll(state), state["available_balance"], allow_unfitted=dry_run)
    except Exception as exc:
        msg = f"Signal error: {type(exc).__name__}: {exc}"
        log(f"  ERROR {msg}")
        key = type(exc).__name__
        last = ctx.last_error_alert.get(key)
        if last is None or now - last > timedelta(minutes=30):
            ctx.last_error_alert[key] = now
            tg(f"⚠️ <b>Signal error [{MARKET_NAME}]</b>\n{msg[:300]}")
        return "sleep"

    decision = sig.get("decision", "PASS")
    log(f"  SIGNAL: {decision}  p={sig.get('prob', sig.get('model_prob', float('nan'))):.3f}  "
        f"mid={sig.get('market_mid') or float('nan'):.3f}  ({sig.get('vol_bucket', '-')})  "
        f"{sig.get('reason', '')[:90]}")
    if decision == "PASS":
        log_signal(sig)
        return "sleep"

    def skip(reason: str) -> str:
        log(f"  SKIP: {reason}")
        log_signal(sig, "PASS", reason)
        return "sleep"

    ticker = sig["ticker"]
    if any(p["ticker"] == ticker for p in state["open_positions"]):
        return skip(f"Already holding {ticker}")
    if ticker in ctx.blocked_tickers:
        return skip(f"Unresolved order on {ticker} — waiting for reconciliation")
    if len(state["open_positions"]) >= MAX_OPEN_POSITIONS:
        return skip(f"{len(state['open_positions'])} positions open (max {MAX_OPEN_POSITIONS})")

    dir_key = sig["direction_key"]
    is_buy = dir_key == "buy"
    min_edge = MIN_NET_EDGE_BUY if is_buy else MIN_NET_EDGE_SELL
    prob, price = sig["prob"], sig["trade_price"]
    shard = int(sig.get("exchange_index", DEFAULT_EXCHANGE_INDEX))
    state["exchange_index"] = shard

    # ── F. Re-quote if the signal has aged ────────────────────────────────────
    age = (utcnow() - sig["now"]).total_seconds()
    if age > RECHECK_AFTER_SECONDS:
        try:
            fresh = fetch_market(ticker)
        except Exception as e:
            return skip(f"Recheck quote failed: {e}")
        fb, fa, _, _ = market_quote(fresh)
        problem = quote_problem(fb, fa)
        if problem:
            return skip(f"Recheck: {problem}")
        prob = float(blend_prob(sig["model_prob"], 0.5 * (fb + fa), load_calibration()))
        e = evaluate_edges(prob, fb, fa, fresh)
        spread = fa - fb
        if is_buy:
            price, net = e["limit_buy"], e["net_buy"]
            if spread > MAX_SPREAD_BUY:
                return skip(f"Recheck: spread {spread:.2f} too wide")
        else:
            price, net = e["limit_sell"], e["net_sell"]
            if fb < SELL_MIN_BID or spread > SELL_MAX_SPREAD:
                return skip(f"Recheck: SELL guard (bid {fb:.2f}, spread {spread:.2f})")
        if net < min_edge:
            return skip(f"Edge vanished on recheck ({sig['net_edge']:+.2%} → {net:+.2%})")
        sig.update(yes_bid=fb, yes_ask=fa, market_mid=0.5 * (fb + fa), prob=prob)
        log(f"  RECHECK: age={age:.1f}s bid={fb:.2f} ask={fa:.2f} edge {net:+.2%} @ {price:.2f}")

    # ── G. Size against this shard's cash, the open-risk cap and exact fees ───
    cash = shard_cash(state, shard)
    n, alloc, fee, net_edge, why = size_order(prob, price, dir_key, state, cash, min_edge)
    if n == 0:
        return skip(why)

    age = (utcnow() - sig["now"]).total_seconds()
    if age > sig.get("signal_max_age_seconds", SIGNAL_MAX_AGE_SECONDS):
        return skip(f"Signal too old at order time ({age:.1f}s)")
    close_time = sig["close_time"]
    if (close_time - utcnow()).total_seconds() / 60 < MIN_MINUTES_TO_CLOSE:
        return skip("Too close to expiry at order time")

    # ── H. Order ──────────────────────────────────────────────────────────────
    log(f"  RISK: bankroll=${bankroll(state):.2f} shard_cash=${cash:.2f} "
        f"open_risk=${open_risk(state):.2f}  → {n} @ {price:.4f} (cost ${alloc + fee:.2f})")
    res = place_order(ticker, dir_key, n, price, shard, dry_run)
    if res["status"] == "unknown":
        ctx.blocked_tickers.add(ticker)
        tg(f"⚠️ <b>Order status unknown [{MARKET_NAME}]</b>\n{ticker}: {res.get('error')}. "
           f"Market blocked; reconciliation will adopt any fill.")
        log_signal(sig, sig["decision"], "order status unknown")
        return "sleep"
    if res["status"] != "filled":
        log_signal(sig, "PASS", f"order not filled: {res.get('error', '')}"[:200])
        return "sleep"

    fc, fill = res["fill_count"], res["fill_price"]
    allocation = fc * (fill if is_buy else 1.0 - fill)
    trade_id = f"T{state['next_trade_id']:04d}"
    position = {
        "trade_id": trade_id, "entered_at": utcnow().isoformat(), "ticker": ticker,
        "strike": sig["strike"], "close_time": close_time.isoformat(),
        "direction": sig["decision"], "dir_key": dir_key, "n_contracts": fc,
        "trade_price": fill, "fill_price": fill, "fill_count": fc,
        "dollar_allocation": allocation, "total_fee": res["fee"], "fee_source": res["fee_source"],
        "net_cost": allocation + res["fee"], "model_prob": sig["model_prob"], "prob": prob,
        "market_mid": sig.get("market_mid"), "raw_edge": sig.get("raw_edge"),
        "net_edge": (prob - fill if is_buy else fill - prob) - res["fee"] / fc,
        "origin_price": sig["origin_price"], "kalshi_order_id": res["order_id"],
        "client_order_id": res["client_order_id"], "exchange_index": shard,
        "vol_bucket": sig.get("vol_bucket", ""), "calibration_version": sig["calibration_version"],
        "yes_bid": sig.get("yes_bid"), "yes_ask": sig.get("yes_ask"),
        "minute_in_window": sig.get("minute_in_window"), "b_open_bps": sig.get("b_open_bps"),
        "sigma_window": sig.get("sigma_window"),
    }
    state["open_positions"].append(position)
    state["next_trade_id"] += 1
    if dry_run:
        state["paper_cash"] -= allocation + res["fee"]
    if not refresh_balances(state, dry_run):
        state["available_balance"] -= allocation + res["fee"]
    save_state(state)

    log_signal(sig, sig["decision"], f"FILLED {fc}/{n} @ {fill:.4f} ({trade_id})")
    log_row({**position, "pass_reason": "", "portfolio_before": state["portfolio_value"],
             "portfolio_after": state["portfolio_value"]})
    mode = "PAPER" if dry_run else "LIVE"
    log(f"\n  → FILLED [{mode}]: {sig['decision']} {fc} @ {fill:.4f} [{ticker}]  "
        f"order={res['order_id']}  trade_id={trade_id}  fee=${res['fee']:.2f} ({res['fee_source']})")
    tg(f"📈 <b>Position opened [{mode}] [{MARKET_NAME}]</b>\nTrade ID: {trade_id}\n"
       f"Ticker: {ticker}\nDirection: <b>{sig['decision']}</b>\n"
       f"Strike: ${sig['strike']:,.2f}  |  BTC: ${sig['origin_price']:,.2f}\n"
       f"P(YES): {prob:.1%} (model {sig['model_prob']:.1%})  Kalshi mid "
       f"{(sig.get('market_mid') or 0):.1%}\n"
       f"Fill: {fc} @ {fill:.4f}  fee ${res['fee']:.2f}\nNet edge: {position['net_edge']:+.1%}\n"
       f"Closes: {close_time:%H:%M UTC}  |  Open: {len(state['open_positions'])}")
    return "sleep"


# ── Main loop ─────────────────────────────────────────────────────────────────

def sleep_until_next_cycle() -> None:
    now = utcnow()
    nxt = (now + timedelta(minutes=1)).replace(second=CYCLE_SECOND, microsecond=0)
    time.sleep(max(1.0, (nxt - utcnow()).total_seconds()))


def startup(state: dict, dry_run: bool, ctx: CycleContext) -> None:
    ensure_csvs()
    refresh_balances(state, dry_run)
    if not dry_run:
        maybe_top_up_shard(state, ctx, force=True)
        reconcile_positions(state, ctx, utcnow())
        ctx.last_reconcile = utcnow()
    save_state(state)
    block = calibration_block_reason(load_calibration())
    if block:
        log(f"  CALIBRATION: {block}" + ("  (paper mode trades anyway)" if dry_run else
                                         "  — live orders are blocked until this is fixed."))


def run(state: dict, dry_run: bool = False, once: bool = False) -> None:
    global _state_ref, _DRY_RUN
    _state_ref, _DRY_RUN = state, dry_run
    mode = "PAPER" if dry_run else "LIVE"
    ctx = CycleContext()
    log("=" * 65)
    log(f"TRADER STARTED [{mode}] — {MARKET_NAME}   files: {STATE_FILE.name}, {TRADES_CSV.name}")
    with _state_lock:
        startup(state, dry_run, ctx)
    log(f"Equity: ${state['portfolio_value']:,.2f}  shard cash: ${state['available_balance']:,.2f}")
    log("=" * 65)
    if once:
        run_one_cycle(state, dry_run, ctx)
        return

    block = calibration_block_reason(load_calibration())
    tg(f"🚀 <b>Trader started [{mode}] [{MARKET_NAME}]</b>\n"
       f"Equity: <b>${state['portfolio_value']:,.2f}</b>\n"
       f"Trades so far: {state['trade_count']} (W:{state['win_count']} / L:{state['loss_count']})\n"
       + (f"⛔ {block}\n" if block else "") + "Send /help for commands")
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        threading.Thread(target=poll_telegram_commands, daemon=True).start()
        log("Telegram command polling active")

    crashes = 0
    while True:
        try:
            action = run_one_cycle(state, dry_run, ctx)
            crashes = 0
        except Exception as exc:
            crashes += 1
            log(f"UNHANDLED EXCEPTION ({crashes}/{MAX_CONSECUTIVE_CRASHES}): "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            tg(f"🔥 <b>Cycle crashed [{MARKET_NAME}]</b> ({crashes}/{MAX_CONSECUTIVE_CRASHES})\n"
               f"{type(exc).__name__}: {str(exc)[:300]}")
            try:
                with _state_lock:
                    save_state(state)
            except Exception:
                pass
            if crashes >= MAX_CONSECUTIVE_CRASHES and _trading_active.is_set():
                _trading_active.clear()
                log("🛑 Trading auto-paused after repeated crashes.")
                tg(f"🛑 <b>Trading auto-paused [{MARKET_NAME}]</b> after {crashes} consecutive "
                   f"crashes. Settlement keeps running. Fix the issue, then /resume.")
            time.sleep(CRASH_RETRY_SECONDS)
            continue
        if action == "paused":
            _trading_active.wait(timeout=60)
        else:
            sleep_until_next_cycle()


def _handle_sigterm(signum, frame):
    raise KeyboardInterrupt


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Kalshi trader — {MARKET_NAME}")
    ap.add_argument("--reset", action="store_true", help="archive history and reset state")
    ap.add_argument("--dry-run", action="store_true", help="paper trading (no real orders)")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    args = ap.parse_args()

    configure_paths(args.dry_run)
    _signal.signal(_signal.SIGTERM, _handle_sigterm)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    global _DRY_RUN
    _DRY_RUN = args.dry_run

    state = reset_state(args.dry_run) if args.reset else load_state(args.dry_run)
    log(f"Resuming. Equity: ${state['portfolio_value']:,.2f}  Trades: {state['trade_count']}  "
        f"Next ID: T{state['next_trade_id']:04d}  Open: {len(state['open_positions'])}")
    try:
        run(state, dry_run=args.dry_run, once=args.once)
    except KeyboardInterrupt:
        log("Shutdown requested.")
        with _state_lock:
            save_state(state)
        tg(f"🛑 <b>Trader stopped [{MARKET_NAME}]</b> (shutdown requested).")


if __name__ == "__main__":
    main()