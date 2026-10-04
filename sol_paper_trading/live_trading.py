"""
live_trading.py  —  SOL edition (KXSOL15M)

LIVE trading engine — trades real money via Kalshi API.
Supports multiple simultaneous open positions.

⚠️  THIS TRADES REAL MONEY. Run with --dry-run first.

What changed vs the ETH instance
    * MARKET_NAME comes from edge.KALSHI_SERIES, so logs / Telegram can't
      drift from the market actually traded.
    * Telegram commands use TELEGRAM_BOT_TOKEN_SOL.  It must be a DIFFERENT
      bot from the ETH instance: two processes long-polling getUpdates on one
      token conflict (HTTP 409) and steal each other's commands.  Same
      TELEGRAM_CHAT_ID is fine.
    * The trading window opens at minute 1 of each quarter hour: v3 is only
      calibrated for ≤ 14 min to close, so minute-0 cycles always PASSed.
    * /status and the startup message show the deployed calibration.  The
      bot PASSes until a SOL v3 file is deployed (calibration.py --write).
    * Dynamic error text in Telegram alerts is HTML-escaped (an HTML error
      body from an API would otherwise make Telegram reject the alert).
    * Execution, settlement, CSV, state and metrics are unchanged.

Run this instance from its OWN directory — calibration_params.json,
calibration_edges.json, live_results/ and data_cache/ are all relative to
this file — e.g. ~/bots/eth/  and  ~/bots/sol/  sharing ~/bots/.env.

Usage:
    python live_trading.py
    python live_trading.py --reset
    python live_trading.py --dry-run

Telegram commands (accepted only from TELEGRAM_CHAT_ID):
    /stop  /resume  /status  /recent  /help
    /settle [trade_id] yes | /settle [trade_id] no
        Force-resolve a stuck position. trade_id is optional when only one is open.
        e.g. /settle T0003 yes
    /recalc   rebuild running metrics from the trades CSV

Execution:
    * Every order attempt re-reads the LIVE order book and re-prices from it.
    * Limit prices are whole cents rounded toward crossing (buy = ceil,
      sell = floor), then extended up to edge.MAX_SLIPPAGE_DOLLARS while net
      edge stays above the minimum (see edge.limit_price_for).
    * Orders are immediate-or-cancel. The fill is confirmed by polling the
      order and the fills endpoint — the POST response alone is not trusted.
    * Any order still resting after the confirm window is cancelled.

Run under a supervisor for crash recovery — e.g. a copy of your ETH systemd
unit renamed kxsol_trader.service with WorkingDirectory set to this directory.
"""

from __future__ import annotations

import argparse
import csv
import html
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
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT.parent / ".env")
from edge import (  # noqa: E402
    get_signal, get_calibration, kalshi_get, _sign, KALSHI_BASE_URL,
    fetch_book_quote, quote_problem, limit_price_for,
    kelly_contracts, kalshi_taker_fee,
    COINBASE_PRODUCT, KALSHI_SERIES,
    MIN_NET_EDGE_BUY, MIN_NET_EDGE_SELL, SELL_MIN_BID, SELL_MAX_SPREAD,
    HORIZON_MINUTES, MIN_MINUTES_TO_CLOSE, SIGNAL_MAX_AGE_SECONDS,
    V3_MAX_MINUTES_TO_CLOSE,
)

# ── Paths ─────────────────────────────────────────────────────────────────────

RESULTS_DIR = ROOT / "live_results"
TRADES_CSV  = RESULTS_DIR / "live_trades.csv"
STATE_FILE  = RESULTS_DIR / "live_state.json"
LOG_FILE    = RESULTS_DIR / "live_log.txt"

# ── Config ────────────────────────────────────────────────────────────────────
# ⚠️  Per-market: review every constant in this block before deploying a new instance.

MARKET_NAME                  = KALSHI_SERIES                 # "KXSOL15M"
CONTRACT_VALUE               = 1.00
# First cycle at minute 1: v3 never trades with > V3_MAX_MINUTES_TO_CLOSE left.
RUN_DELAY_SECONDS            = int(round((HORIZON_MINUTES - V3_MAX_MINUTES_TO_CLOSE) * 60))
WINDOW_CLOSE_MINUTES         = HORIZON_MINUTES - MIN_MINUTES_TO_CLOSE   # derived
STUCK_POSITION_ALERT_MINUTES = 5.0
MAX_CONSECUTIVE_CRASHES      = 10
CRASH_RETRY_SECONDS          = 10
MIN_SHARD2_BALANCE           = 50.0
SHARD2_TOPUP_RATIO           = 0.80
SHARD2_TOPUP_KEEP            = 20.0
CRYPTO_EXCHANGE_INDEX        = 2      # same crypto shard as the ETH instance — verify
RECENT_SIGNALS_MAX           = 5

# Order execution
ORDER_TIME_IN_FORCE          = "immediate_or_cancel"   # match the value your working build uses
ORDER_MAX_ATTEMPTS           = 3      # each attempt re-reads the live book
ORDER_RETRY_DELAY_SECONDS    = 0.5
FILL_CONFIRM_INITIAL_DELAY   = 0.3    # let matching/fill records land before polling
FILL_CONFIRM_POLL_SECONDS    = 0.5
FILL_CONFIRM_TIMEOUT_SECONDS = 3.0
TERMINAL_ORDER_STATUSES      = {"executed", "filled", "canceled", "cancelled", "expired"}

# ── Telegram ──────────────────────────────────────────────────────────────────
# Must NOT be the ETH bot's token (getUpdates long-polling conflicts).

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN_SOL", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Shared runtime state ──────────────────────────────────────────────────────

_trading_active = threading.Event()
_trading_active.set()
_state_lock     = threading.RLock()
_state_ref: dict = {}
_last_update_id = 0
_DRY_RUN        = False


def _esc(x) -> str:
    """HTML-escape dynamic text for Telegram's HTML parse mode."""
    return html.escape(str(x), quote=False)


def tg_async(message: str) -> None:
    """Fire-and-forget Telegram message so order flow never waits on the network."""
    threading.Thread(target=tg, args=(message,), daemon=True).start()


def tg(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception:
        pass


def log(msg: str) -> None:
    ts   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


# ── CSV ───────────────────────────────────────────────────────────────────────

TRADE_COLUMNS = [
    "trade_id", "entered_at", "settled_at", "ticker", "strike",
    "direction", "n_contracts", "trade_price", "dollar_allocation",
    "total_fee", "net_cost", "model_prob", "prob_low", "prob_high",
    "raw_edge", "net_edge", "origin_price", "settlement_price",
    "settled_yes", "pnl", "portfolio_before", "portfolio_after",
    "kalshi_order_id", "fill_price", "fill_count", "pass_reason",
    "sigma_raw", "vol_bucket", "calibration_version", "settlement_source",
    "yes_bid", "yes_ask", "net_buy", "net_sell",
    "limit_price", "touch_price", "quote_source",
]


def ensure_csv() -> None:
    """Create the CSV, or migrate an older CSV to the current column set."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not TRADES_CSV.exists():
        with open(TRADES_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=TRADE_COLUMNS).writeheader()
        return

    with open(TRADES_CSV, newline="") as f:
        header = next(csv.reader(f), [])
    if header == TRADE_COLUMNS:
        return

    with open(TRADES_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    shutil.copy2(TRADES_CSV, TRADES_CSV.with_suffix(".csv.bak"))
    tmp = TRADES_CSV.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in TRADE_COLUMNS})
    os.replace(tmp, TRADES_CSV)
    log(f"  CSV migrated to new column set ({len(rows)} rows, backup at "
        f"{TRADES_CSV.with_suffix('.csv.bak').name})")


def log_row(row: dict) -> None:
    if not TRADES_CSV.exists():
        ensure_csv()
    with open(TRADES_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=TRADE_COLUMNS).writerow(
            {col: row.get(col, "") for col in TRADE_COLUMNS}
        )


def log_pass(
    now: datetime, signal: dict, reason: str, state: dict,
    net_edge: float | None = None,
) -> None:
    def _r(key, nd=4):
        v = signal.get(key)
        return round(v, nd) if isinstance(v, (int, float)) else ""
    log_row({
        "trade_id":            f"PASS-{now.strftime('%Y%m%d%H%M')}",
        "entered_at":          now.isoformat(),
        "direction":           "PASS",
        "ticker":              signal.get("ticker", ""),
        "strike":              signal.get("strike", ""),
        "model_prob":          _r("model_prob"),
        "prob_low":            _r("prob_low"),
        "prob_high":           _r("prob_high"),
        "sigma_raw":           _r("sigma_raw", 6),
        "vol_bucket":          signal.get("vol_bucket", ""),
        "calibration_version": signal.get("calibration_version", ""),
        "pass_reason":         reason,
        "portfolio_before":    round(state["portfolio_value"], 2),
        "portfolio_after":     round(state["portfolio_value"], 2),
        "yes_bid":             _r("yes_bid"),
        "yes_ask":             _r("yes_ask"),
        "net_buy":             _r("net_buy"),
        "net_sell":            _r("net_sell"),
        "net_edge":            round(net_edge, 4) if net_edge is not None else "",
        "limit_price":         _r("trade_price"),
        "touch_price":         _r("touch_price"),
        "quote_source":        signal.get("quote_source", ""),
    })


def log_trade_opened(state: dict, signal: dict, position: dict) -> None:
    log_row({
        "trade_id":            position["trade_id"],
        "entered_at":          position["entered_at"],
        "ticker":              position["ticker"],
        "strike":              position["strike"],
        "direction":           position["direction"],
        "n_contracts":         position["n_contracts"],
        "trade_price":         round(position["trade_price"], 4),
        "dollar_allocation":   round(position["dollar_allocation"], 2),
        "total_fee":           round(position["total_fee"], 4),
        "net_cost":            round(position["net_cost"], 2),
        "model_prob":          round(position["model_prob"], 4),
        "prob_low":            round(position["prob_low"], 4),
        "prob_high":           round(position["prob_high"], 4),
        "raw_edge":            round(position["raw_edge"], 4),
        "net_edge":            round(position["net_edge"], 4),
        "origin_price":        round(position["origin_price"], 4),
        "kalshi_order_id":     position.get("kalshi_order_id", ""),
        "fill_price":          position.get("fill_price", ""),
        "fill_count":          position.get("fill_count", ""),
        "sigma_raw":           position.get("sigma_raw", ""),
        "vol_bucket":          position.get("vol_bucket", ""),
        "calibration_version": position.get("calibration_version", ""),
        "yes_bid":             signal.get("yes_bid", ""),
        "yes_ask":             signal.get("yes_ask", ""),
        "portfolio_before":    round(state["portfolio_value"], 2),
        "portfolio_after":     round(state["portfolio_value"], 2),
        "limit_price":         position.get("limit_price", ""),
        "touch_price":         signal.get("touch_price", ""),
        "quote_source":        signal.get("quote_source", ""),
    })


# ── Recent signals (/recent) — read from TRADES_CSV ──────────────────────────

def _parse_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _load_recent_decision_rows(n: int = RECENT_SIGNALS_MAX) -> list[dict]:
    if not TRADES_CSV.exists():
        return []
    matches: list[dict] = []
    with open(TRADES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("pnl", "") != "":
                continue
            if not row.get("model_prob"):
                continue
            matches.append(row)
    return matches[-n:]


def _prob_bar(p: float | None, width: int = 14) -> str:
    if p is None:
        return "n/a"
    p = max(0.0, min(1.0, p))
    filled = int(round(p * width))
    return "█" * filled + "░" * (width - filled)


def _fmt_recent_row(row: dict) -> str:
    decision = row.get("direction") or "PASS"
    icon = {"PASS": "⚪", "BUY YES": "🟢", "SELL YES": "🔴"}.get(decision, "⚪")
    try:
        ts = datetime.fromisoformat(row["entered_at"]).strftime("%H:%M:%S UTC")
    except (KeyError, ValueError):
        ts = (row.get("entered_at") or "")[:19]

    mp, lo, hi = (_parse_float(row.get(k)) for k in ("model_prob", "prob_low", "prob_high"))
    bucket = row.get("vol_bucket") or "-"

    lines = [f"{icon} <b>{ts}  {decision}</b>  {_esc(row.get('ticker', '-'))}"]
    band = f"[{lo:.1%}, {hi:.1%}]" if lo is not None and hi is not None else "n/a"
    mp_text = f"{mp:.1%}" if mp is not None else "n/a"
    lines.append(f"Model:  {mp_text}  [{_prob_bar(mp)}]  band {band}  ({bucket})")

    bid, ask = _parse_float(row.get("yes_bid")), _parse_float(row.get("yes_ask"))
    if bid is not None and ask is not None:
        mkt = (bid + ask) / 2.0
        lines.append(f"Kalshi: {mkt:.1%}  [{_prob_bar(mkt)}]  bid={bid:.2f} ask={ask:.2f}")
    else:
        lines.append("Kalshi: no quote reached")

    net_edge = _parse_float(row.get("net_edge"))
    net_buy, net_sell = _parse_float(row.get("net_buy")), _parse_float(row.get("net_sell"))

    if decision == "PASS":
        if net_edge is not None:
            lines.append(f"Net edge: {net_edge:+.2%}")
        elif net_buy is not None or net_sell is not None:
            nb = f"{net_buy:+.2%}" if net_buy is not None else "n/a"
            ns = f"{net_sell:+.2%}" if net_sell is not None else "n/a"
            lines.append(f"Net edge:  buy {nb}  /  sell {ns}")
        reason = row.get("pass_reason", "")
        if reason:
            lines.append(f"Reason: {_esc(reason[:100])}")
    elif net_edge is not None:
        lines.append(f"Net edge: <b>{net_edge:+.2%}</b>")

    return "\n".join(lines)


def recent_signals_text() -> str:
    rows = _load_recent_decision_rows(RECENT_SIGNALS_MAX)
    if not rows:
        return "No signal analyses recorded yet."
    blocks = [_fmt_recent_row(r) for r in reversed(rows)]
    return f"🔍 <b>Last {len(rows)} opportunities [{MARKET_NAME}]</b>\n\n" + "\n\n".join(blocks)


# ── Metrics (O(1) running accumulator) ────────────────────────────────────────

def _empty_acc() -> dict:
    return {"n": 0, "sum_pnl": 0.0, "sum_pnl_sq": 0.0, "sum_brier": 0.0}


def _acc_add(acc: dict, pnl: float, prob: float, yes: float) -> None:
    acc["n"]          += 1
    acc["sum_pnl"]    += pnl
    acc["sum_pnl_sq"] += pnl * pnl
    acc["sum_brier"]  += (prob - yes) ** 2


def acc_from_csv() -> dict:
    acc = _empty_acc()
    if not TRADES_CSV.exists():
        return acc
    with open(TRADES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("direction") in ("PASS", ""):
                continue
            try:
                _acc_add(acc, float(row["pnl"]), float(row["model_prob"]),
                         float(row["settled_yes"]))
            except (ValueError, KeyError, TypeError):
                continue
    return acc


def compute_metrics(state: dict) -> dict:
    acc = state.get("metrics_acc") or _empty_acc()
    n   = acc["n"]
    if n < 2:
        return {"n": n}
    mean_pnl = acc["sum_pnl"] / n
    variance = (acc["sum_pnl_sq"] - n * mean_pnl ** 2) / (n - 1)
    std_pnl  = max(variance, 0.0) ** 0.5
    sharpe   = (mean_pnl / std_pnl * n ** 0.5) if std_pnl > 0 else 0.0
    return {"n": n, "sharpe": round(sharpe, 4), "brier": round(acc["sum_brier"] / n, 4)}


def _metrics_line(state: dict) -> str:
    m = compute_metrics(state)
    if m.get("n", 0) < 2:
        return ""
    return f"\n📊 Sharpe: {m['sharpe']:+.3f}  Brier: {m['brier']:.4f}  (n={m['n']})"


def _calibration_line() -> str:
    calib = get_calibration()
    if calib is None:
        return (f"⚠️ No {COINBASE_PRODUCT}/{KALSHI_SERIES} calibration deployed — "
                f"bot will PASS until calibration.py --write")
    labels = calib.get("labels", "?")
    warn   = "" if labels == "kalshi" else f"  ⚠ {labels} labels"
    return f"Calibration: {_esc(calib['version'])}{warn}"


# ── State ─────────────────────────────────────────────────────────────────────

def _default_state(balance: float) -> dict:
    return {
        "portfolio_value":   balance,
        "available_balance": balance,
        "trade_count":       0,
        "win_count":         0,
        "loss_count":        0,
        "total_pnl":         0.0,
        "open_positions":    [],
        "next_trade_id":     1,
        "metrics_acc":       _empty_acc(),
    }


def _migrate_state(state: dict) -> dict:
    if "open_position" in state and "open_positions" not in state:
        op = state.pop("open_position")
        state["open_positions"] = [op] if op is not None else []
    elif "open_positions" not in state:
        state["open_positions"] = []

    if "next_trade_id" not in state:
        state["next_trade_id"] = (state.get("trade_count", 0) + 1
                                  + len(state.get("open_positions", [])))
    if "metrics_acc" not in state:
        state["metrics_acc"] = acc_from_csv()
    return state


def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return _migrate_state(json.load(f))
    balance = fetch_kalshi_balance()
    log(f"First run — fetched Kalshi balance: ${balance:.2f}")
    return _default_state(balance)


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp, STATE_FILE)


def reset_state() -> dict:
    state = _default_state(fetch_kalshi_balance())
    save_state(state)
    if TRADES_CSV.exists():
        TRADES_CSV.unlink()
    log(f"State reset. Kalshi balance: ${state['portfolio_value']:.2f}")
    return state


# ── Kalshi API ────────────────────────────────────────────────────────────────

def kalshi_post(endpoint: str, body: dict) -> dict:
    url  = f"{KALSHI_BASE_URL}/{endpoint.lstrip('/')}"
    path = urlparse(url).path
    hdrs = _sign("POST", path)
    hdrs["Content-Type"] = "application/json"
    resp = requests.post(url, headers=hdrs, json=body, timeout=20)
    resp.raise_for_status()
    return resp.json()


def kalshi_delete(endpoint: str) -> dict:
    url  = f"{KALSHI_BASE_URL}/{endpoint.lstrip('/')}"
    path = urlparse(url).path
    hdrs = _sign("DELETE", path)
    resp = requests.delete(url, headers=hdrs, timeout=20)
    resp.raise_for_status()
    return resp.json()


def fetch_kalshi_balance() -> float:
    try:
        data = kalshi_get("/portfolio/balance", auth=True)
        balance_cents = (
            data.get("balance")
            or data.get("available_balance")
            or data.get("cash", {}).get("available")
            or 0
        )
        return float(balance_cents) / 100.0
    except Exception as e:
        log(f"WARNING: Could not fetch Kalshi balance: {e}")
        return 0.0


def transfer_to_shard(amount_dollars: float, from_shard: int, to_shard: int) -> bool:
    amount_cents = int(amount_dollars * 100)
    try:
        resp = kalshi_post(
            "/portfolio/intra_exchange_instance_transfer",
            {
                "amount":                     amount_cents,
                "source_exchange_shard":      from_shard,
                "destination_exchange_shard": to_shard,
            },
        )
        log(f"  Shard transfer: ${amount_dollars:.2f} from shard {from_shard} → "
            f"shard {to_shard}  resp={resp}")
        return True
    except Exception as e:
        log(f"  Shard transfer FAILED: {e}")
        tg(f"⚠️ <b>Shard transfer failed [{MARKET_NAME}]</b>\n{_esc(e)}")
        return False


# ── Order helpers ─────────────────────────────────────────────────────────────

def format_order_price(price_dollars: float, action: str) -> str:
    """
    Whole-cent price string, rounded in the direction that still crosses:
    buys round UP, sells round DOWN. Plain round() pushed sells above a
    sub-cent bid (e.g. bid 0.4350 → "0.44"), so IOC sells could never fill.
    """
    cents = price_dollars * 100.0
    cents = math.ceil(cents - 1e-6) if action == "buy" else math.floor(cents + 1e-6)
    cents = min(max(int(cents), 1), 99)
    return f"{cents / 100:.2f}"


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _first_num(d: dict, *keys) -> float | None:
    for k in keys:
        v = _num(d.get(k))
        if v is not None:
            return v
    return None


def _norm_price(p: float | None) -> float | None:
    if p is None or p <= 0:
        return None
    return p / 100.0 if p > 1.0 else p


def fetch_order(order_id: str) -> dict:
    data = kalshi_get(f"/portfolio/orders/{order_id}", auth=True)
    return data.get("order", data)


def fetch_order_fills(order_id: str) -> tuple[int, float | None]:
    """Sum fills for one order → (contracts, average YES price)."""
    data  = kalshi_get("/portfolio/fills", params={"order_id": order_id}, auth=True)
    total = notional = priced = 0.0
    for f in data.get("fills", []):
        if f.get("order_id") and f["order_id"] != order_id:
            continue
        c = _first_num(f, "count_fp", "count") or 0.0
        p = _norm_price(_first_num(f, "yes_price_dollars", "price_dollars",
                                   "yes_price", "price"))
        total += c
        if p is not None:
            notional += c * p
            priced   += c
    avg = notional / priced if priced > 0 else None
    return int(round(total)), avg


def confirm_fill(order_id: str) -> tuple[int, float | None, str, dict]:
    """
    Poll until the order is terminal (or timeout), then reconcile against the
    fills endpoint. Returns (fill_count, avg_fill_price, status, raw_order).
    """
    time.sleep(FILL_CONFIRM_INITIAL_DELAY)
    deadline = time.time() + FILL_CONFIRM_TIMEOUT_SECONDS
    order: dict = {}
    status = ""
    while True:
        try:
            order = fetch_order(order_id)
        except Exception as e:
            log(f"  CONFIRM: order fetch failed ({e})")
        status    = (order.get("status") or "").lower()
        remaining = _first_num(order, "remaining_count_fp", "remaining_count")
        if status in TERMINAL_ORDER_STATUSES or remaining == 0 or time.time() >= deadline:
            break
        time.sleep(FILL_CONFIRM_POLL_SECONDS)

    # Safety: an IOC should never rest, but cancel anything that did.
    if status not in TERMINAL_ORDER_STATUSES and (
        _first_num(order, "remaining_count_fp", "remaining_count") or 0
    ) > 0:
        try:
            kalshi_delete(f"/portfolio/orders/{order_id}")
            log(f"  CONFIRM: order {order_id} still resting (status={status!r}) — cancelled")
        except Exception as e:
            log(f"  CONFIRM: cancel failed for {order_id}: {e}")
            tg(f"⚠️ <b>Could not cancel resting order [{MARKET_NAME}]</b>\n"
               f"{_esc(order_id)}\n{_esc(e)}")
        try:
            order  = fetch_order(order_id)
            status = (order.get("status") or status).lower()
        except Exception:
            pass

    order_fill = int(round(_first_num(order, "fill_count_fp", "fill_count") or 0))
    try:
        fills_n, fills_px = fetch_order_fills(order_id)
    except Exception as e:
        log(f"  CONFIRM: fills fetch failed ({e}) — relying on order record")
        fills_n, fills_px = 0, None

    fill_count = max(order_fill, fills_n)
    avg_price  = fills_px or _norm_price(_first_num(
        order, "average_price_dollars", "average_price", "average_fill_price"))
    return fill_count, avg_price, status, order


# ── Order placement ───────────────────────────────────────────────────────────

def place_order(
    ticker: str,
    action: str,
    n_contracts: int,
    price_dollars: float,
    dry_run: bool = False,
) -> dict | None:
    side      = "bid" if action == "buy" else "ask"
    price_str = format_order_price(price_dollars, action)
    body = {
        "ticker":                     ticker,
        "client_order_id":            str(uuid.uuid4()),
        "side":                       side,
        "count":                      str(int(n_contracts)),
        "price":                      price_str,
        "time_in_force":              ORDER_TIME_IN_FORCE,
        "self_trade_prevention_type": "taker_at_cross",
        "exchange_index":             CRYPTO_EXCHANGE_INDEX,
    }

    log(f"  ORDER: {action.upper()} {n_contracts} @ {price_str} (from {price_dollars:.4f})  "
        f"side={side}  tif={ORDER_TIME_IN_FORCE}  [{ticker}]  dry_run={dry_run}")

    if dry_run:
        log("  DRY RUN — order not submitted")
        return {
            "order_id":           "DRY-RUN",
            "fill_count":         int(n_contracts),
            "remaining_count":    0,
            "average_fill_price": float(price_str),
        }

    try:
        resp     = kalshi_post("/portfolio/events/orders", body)
        order_id = (resp.get("order") or {}).get("order_id") or resp.get("order_id", "unknown")
        log(f"  ORDER SUBMITTED: id={order_id}  confirming fill...")

        fill_count, avg_price, status, order = confirm_fill(order_id)
        fill_count = min(fill_count, int(n_contracts))

        if fill_count > 0:
            fill_price = avg_price if avg_price is not None else float(price_str)
            log(f"  ORDER FILLED: {fill_count}/{n_contracts} @ {fill_price:.4f}  "
                f"(limit {price_str}, status={status!r})")
            return {
                "order_id":           order_id,
                "fill_count":         fill_count,
                "remaining_count":    n_contracts - fill_count,
                "average_fill_price": fill_price,
                "price":              fill_price,
            }

        log(f"  ORDER NOT FILLED: status={status!r}  limit={price_str}  raw={order}")
        return None

    except requests.HTTPError as e:
        log(f"  ORDER ERROR: {e.response.status_code} {e.response.text}")
        tg(f"⚠️ <b>Order error [{MARKET_NAME}]</b>\n"
           f"{e.response.status_code}: {_esc(e.response.text[:200])}")
        return None
    except Exception as e:
        log(f"  ORDER ERROR: {type(e).__name__}: {e}")
        tg(f"⚠️ <b>Order error [{MARKET_NAME}]</b>\n{type(e).__name__}: {_esc(e)}")
        return None


def price_attempt(
    signal: dict, state: dict, is_buy: bool, dir_key: str,
) -> tuple[dict | None, str]:
    """
    Re-read the live book and re-price one order attempt.
    Returns (pricing_dict, "") or (None, reason_to_stop).
    """
    book = fetch_book_quote(signal["ticker"])
    bid, ask = book["yes_bid"], book["yes_ask"]

    problem = quote_problem(bid, ask)
    if problem:
        return None, problem

    if not is_buy and (bid < SELL_MIN_BID or (ask - bid) > SELL_MAX_SPREAD):
        return None, f"SELL guard failed (bid={bid:.4f}, spread={ask - bid:.4f})"

    min_edge = signal.get("min_acceptable_net_edge",
                          MIN_NET_EDGE_BUY if is_buy else MIN_NET_EDGE_SELL)
    px = limit_price_for(dir_key, signal["prob_low"], signal["prob_high"], bid, ask, min_edge)
    if px["limit"] is None:
        return None, (f"edge gone at live book: {px['edge_at_touch']:+.2%} at "
                      f"{px['touch']:.2f} < {min_edge:+.2%} (bid={bid:.4f} ask={ask:.4f})")

    kelly_prob = signal["prob_low"] if is_buy else signal["prob_high"]
    n, alloc = kelly_contracts(kelly_prob, px["limit"],
                               state["portfolio_value"], state["available_balance"], dir_key)
    if n == 0:
        return None, "Kelly rounds to 0 contracts at live price"

    fee = kalshi_taker_fee(n, px["limit"])
    raw = (signal["prob_low"] - px["touch"]) if is_buy else (px["touch"] - signal["prob_high"])
    return {
        "yes_bid":           bid,
        "yes_ask":           ask,
        "bid_size":          book["bid_size"],
        "ask_size":          book["ask_size"],
        "quote_source":      book["source"],
        "trade_price":       px["limit"],
        "touch_price":       px["touch"],
        "net_edge":          px["edge_at_touch"],
        "net_edge_at_limit": px["edge_at_limit"],
        "raw_edge":          raw,
        "n_contracts":       n,
        "dollar_allocation": alloc,
        "total_fee":         fee,
        "net_cost":          alloc + fee,
    }, ""


# ── Settlement ────────────────────────────────────────────────────────────────

def fetch_market_result(ticker: str) -> tuple[bool | None, str]:
    try:
        data = kalshi_get(f"/markets/{ticker}")
    except Exception as e:
        log(f"  SETTLE: market fetch failed for {ticker}: {e}")
        return None, ""
    m      = data.get("market", data)
    result = (m.get("result") or "").lower()
    if result not in ("yes", "no"):
        return None, ""
    value = m.get("expiration_value") or m.get("settlement_value") or ""
    return result == "yes", str(value)


def gross_pnl(direction: str, n: int, price: float, yes_won: bool) -> float:
    if direction == "BUY YES":
        return n * (CONTRACT_VALUE - price) if yes_won else -n * price
    return n * price if not yes_won else -n * (CONTRACT_VALUE - price)


def apply_settlement(
    state: dict,
    pos: dict,
    yes_won: bool,
    now: datetime,
    source: str,
    settlement_value: str = "",
) -> dict:
    net_pnl          = gross_pnl(pos["direction"], pos["n_contracts"],
                                 pos["trade_price"], yes_won) - pos["total_fee"]
    portfolio_before = state["portfolio_value"]
    portfolio_after  = portfolio_before + net_pnl

    state["open_positions"] = [
        p for p in state.get("open_positions", [])
        if p["trade_id"] != pos["trade_id"]
    ]

    state["total_pnl"]  += net_pnl
    state["trade_count"] += 1
    state["win_count" if net_pnl > 0 else "loss_count"] += 1
    _acc_add(state.setdefault("metrics_acc", _empty_acc()),
             net_pnl, pos["model_prob"], int(yes_won))

    if not _DRY_RUN:
        real_balance = fetch_kalshi_balance()
        if real_balance > 0:
            state["available_balance"] = real_balance
            if not state["open_positions"]:
                portfolio_after = real_balance

    state["portfolio_value"] = portfolio_after
    if not state["open_positions"]:
        state["available_balance"] = portfolio_after

    return {
        "trade_id":            pos["trade_id"],
        "entered_at":          pos["entered_at"],
        "settled_at":          now.isoformat(),
        "ticker":              pos["ticker"],
        "strike":              pos["strike"],
        "direction":           pos["direction"],
        "n_contracts":         pos["n_contracts"],
        "trade_price":         round(pos["trade_price"], 4),
        "dollar_allocation":   round(pos["dollar_allocation"], 2),
        "total_fee":           round(pos["total_fee"], 4),
        "net_cost":            round(pos["net_cost"], 2),
        "model_prob":          round(pos["model_prob"], 4),
        "prob_low":            round(pos.get("prob_low", 0), 4),
        "prob_high":           round(pos.get("prob_high", 0), 4),
        "raw_edge":            round(pos["raw_edge"], 4),
        "net_edge":            round(pos["net_edge"], 4),
        "origin_price":        round(pos["origin_price"], 4),
        "settlement_price":    settlement_value or "N/A",
        "settled_yes":         int(yes_won),
        "pnl":                 round(net_pnl, 4),
        "portfolio_before":    round(portfolio_before, 2),
        "portfolio_after":     round(portfolio_after, 2),
        "kalshi_order_id":     pos.get("kalshi_order_id", ""),
        "fill_price":          pos.get("fill_price", ""),
        "fill_count":          pos.get("fill_count", ""),
        "pass_reason":         "MANUAL SETTLEMENT" if source == "manual" else "",
        "sigma_raw":           pos.get("sigma_raw", ""),
        "vol_bucket":          pos.get("vol_bucket", ""),
        "calibration_version": pos.get("calibration_version", ""),
        "settlement_source":   source,
        "limit_price":         pos.get("limit_price", ""),
    }


def settle_positions(state: dict, now: datetime) -> list[dict]:
    settled = []
    for pos in list(state.get("open_positions", [])):
        close_time = datetime.fromisoformat(pos["close_time"])
        if close_time.tzinfo is None:
            close_time = close_time.replace(tzinfo=timezone.utc)
        if now < close_time:
            continue
        yes_won, value = fetch_market_result(pos["ticker"])
        if yes_won is None:
            continue
        row = apply_settlement(state, pos, yes_won, now, "kalshi", value)
        settled.append(row)
    return settled


def announce_settlement(row: dict, state: dict) -> None:
    pnl         = row["pnl"]
    manual      = row["settlement_source"] == "manual"
    outcome     = "✅ WIN" if pnl > 0 else "❌ LOSS"
    n_remaining = len(state.get("open_positions", []))
    log(f"  ✓ Settled {row['ticker']}{' (MANUAL)' if manual else ''}  "
        f"P&L=${pnl:+.2f}  Portfolio=${state['portfolio_value']:,.2f}  "
        f"Still open: {n_remaining}")
    m = compute_metrics(state)
    if m.get("n", 0) >= 2:
        log(f"  📊 Metrics (n={m['n']}): Sharpe={m['sharpe']:+.3f}  Brier={m['brier']:.4f}")
    remaining_line = f"\nStill open: {n_remaining} position(s)" if n_remaining else ""
    tg(
        f"{'🔧 ' if manual else ''}{outcome} <b>Position settled"
        f"{' (manual)' if manual else ''} [{MARKET_NAME}]</b>\n"
        f"Ticker: {row['ticker']}\n"
        f"Direction: {row['direction']}\n"
        f"YES won: {'Yes' if row['settled_yes'] else 'No'}\n"
        f"P&L: <b>${pnl:+.2f}</b>\n"
        f"Portfolio: <b>${state['portfolio_value']:,.2f}</b>\n"
        f"Total P&L: ${state['total_pnl']:+,.2f}  "
        f"W:{state['win_count']} / L:{state['loss_count']}"
        f"{remaining_line}"
        f"{_metrics_line(state)}"
    )


def force_settle(selector: str | None, yes_won: bool) -> None:
    with _state_lock:
        state     = _state_ref
        positions = state.get("open_positions", [])

        if not positions:
            tg("⚠️ No open positions to settle.")
            return

        if selector:
            matches = [p for p in positions
                       if p["trade_id"] == selector or p["ticker"] == selector]
            if not matches:
                listing = "\n".join(
                    f"  {p['trade_id']}: {p['ticker']}" for p in positions
                )
                tg(f"⚠️ No position matching <code>{_esc(selector)}</code>.\n"
                   f"Open positions:\n{listing}")
                return
            pos = matches[0]
        elif len(positions) == 1:
            pos = positions[0]
        else:
            listing = "\n".join(
                f"  {p['trade_id']}: {p['ticker']}" for p in positions
            )
            tg(f"⚠️ Multiple positions open — specify a trade_id:\n{listing}\n\n"
               f"Usage: <b>/settle TRADE_ID yes|no</b>")
            return

        now = datetime.now(timezone.utc)
        row = apply_settlement(state, pos, yes_won, now, "manual", "MANUAL")
        log_row(row)
        save_state(state)
        log(f"  MANUAL SETTLEMENT: {pos['ticker']}  yes_won={yes_won}")
        announce_settlement(row, state)


# ── Telegram commands ─────────────────────────────────────────────────────────

HELP_TEXT = (
    f"<b>Commands [{MARKET_NAME}]</b>\n"
    "/status — portfolio, open positions, metrics, calibration\n"
    "/recent — last 5 signal analyses: model vs Kalshi, net edge\n"
    "/stop — pause new trades (settlement continues)\n"
    "/resume — resume trading\n"
    "/settle [trade_id] yes|no — force-resolve a stuck position\n"
    "  trade_id is optional when only one position is open\n"
    "  e.g. /settle T0003 yes\n"
    "/recalc — rebuild metrics from the trades CSV"
)


def _status_text() -> str:
    with _state_lock:
        s         = _state_ref
        positions = s.get("open_positions", [])
        if positions:
            pos_lines = "\n".join(
                f"  {p['trade_id']}: {p['direction']} {p['n_contracts']}x "
                f"[{p['ticker']}] @ {p['trade_price']:.4f}"
                for p in positions
            )
            pos_text = f"Open positions ({len(positions)}):\n{pos_lines}"
        else:
            pos_text = "No open positions"
        metrics = _metrics_line(s) or "\n📊 Metrics: not enough trades yet"
        return (
            f"📊 <b>Status [{MARKET_NAME}]</b>\n"
            f"Trading: {'▶️ Active' if _trading_active.is_set() else '🛑 Paused'}\n"
            f"{_calibration_line()}\n"
            f"Portfolio: <b>${s.get('portfolio_value', 0):,.2f}</b>\n"
            f"Total P&L: ${s.get('total_pnl', 0):+,.2f}\n"
            f"Trades: {s.get('trade_count', 0)} "
            f"(W:{s.get('win_count', 0)} / L:{s.get('loss_count', 0)})\n"
            f"{pos_text}{metrics}"
        )


def handle_command(text: str) -> None:
    parts = text.strip().split()
    cmd   = parts[0].lower() if parts else ""

    if cmd in ("/stop", "stop"):
        _trading_active.clear()
        log("🛑 Trading PAUSED via Telegram command.")
        tg(f"🛑 <b>Trading paused [{MARKET_NAME}].</b> Settlement continues. "
           f"Send /resume to restart.")

    elif cmd in ("/resume", "resume"):
        _trading_active.set()
        log("▶️ Trading RESUMED via Telegram command.")
        tg(f"▶️ <b>Trading resumed [{MARKET_NAME}].</b>")

    elif cmd in ("/status", "status"):
        tg(_status_text())

    elif cmd in ("/recent", "recent", "/last5", "last5"):
        tg(recent_signals_text())

    elif cmd in ("/settle", "settle"):
        rest = parts[1:]
        if len(rest) == 1 and rest[0].lower() in ("yes", "no"):
            force_settle(None, rest[0].lower() == "yes")
        elif len(rest) == 2 and rest[1].lower() in ("yes", "no"):
            force_settle(rest[0], rest[1].lower() == "yes")
        else:
            tg("Usage: <b>/settle [trade_id] yes|no</b>\n"
               "trade_id is optional when exactly one position is open.\n"
               "Always verify the result on Kalshi first.")

    elif cmd in ("/recalc", "recalc"):
        with _state_lock:
            _state_ref["metrics_acc"] = acc_from_csv()
            save_state(_state_ref)
        tg(f"🔄 Metrics rebuilt from CSV.{_metrics_line(_state_ref)}")

    elif cmd in ("/help", "help", "/start"):
        tg(HELP_TEXT)


def poll_telegram_commands() -> None:
    global _last_update_id
    backoff, max_backoff = 2.0, 300.0
    while True:
        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                params={"offset": _last_update_id + 1, "timeout": 30},
                timeout=40,
            )
            resp.raise_for_status()
            updates = resp.json().get("result", [])
            backoff = 2.0
            for update in updates:
                _last_update_id = update["update_id"]
                msg     = update.get("message") or {}
                chat_id = str((msg.get("chat") or {}).get("id", ""))
                if chat_id != str(TELEGRAM_CHAT_ID):
                    log(f"Telegram: ignored message from unauthorized chat {chat_id}")
                    continue
                text = msg.get("text") or ""
                if not text:
                    continue
                try:
                    handle_command(text)
                except Exception as e:
                    log(f"Telegram command error ({text!r}): {type(e).__name__}: {e}")
                    tg(f"⚠️ Command failed: {type(e).__name__}: {_esc(e)}")
            time.sleep(1)
        except Exception as e:
            log(f"Telegram poll error (retry in {backoff:.0f}s): {e}")
            time.sleep(backoff)
            backoff = min(backoff * 2, max_backoff)


# ── Scheduling ────────────────────────────────────────────────────────────────

def current_market_window(now: datetime) -> tuple[datetime, datetime]:
    bucket   = (now.minute // 15) * 15
    boundary = now.replace(minute=bucket, second=0, microsecond=0)
    return (boundary + timedelta(seconds=RUN_DELAY_SECONDS),
            boundary + timedelta(minutes=WINDOW_CLOSE_MINUTES))


def sleep_until_next_minute() -> None:
    now        = datetime.now(timezone.utc)
    next_check = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    time.sleep(max(1.0, (next_check - datetime.now(timezone.utc)).total_seconds()))


# ── Startup ───────────────────────────────────────────────────────────────────

def startup_sync(state: dict) -> None:
    real_balance = fetch_kalshi_balance()
    if real_balance > 0:
        if not state.get("open_positions"):
            state["portfolio_value"]   = real_balance
            state["available_balance"] = real_balance
            log(f"  Startup: balance synced to ${real_balance:.2f}")
        else:
            n = len(state["open_positions"])
            state["available_balance"] = real_balance
            log(f"  Startup: {n} open position(s) — available_balance=${real_balance:.2f}, "
                f"portfolio_value held at ${state['portfolio_value']:.2f} until settlement")

    try:
        balance_data = kalshi_get("/portfolio/balance", auth=True)
        # NOTE: fetch_kalshi_balance() treats the top-level "balance" as CENTS,
        # but these breakdown values are compared to MIN_SHARD2_BALANCE (dollars)
        # unconverted — same as the ETH build.  Verify the unit before relying
        # on the auto top-up.
        breakdown = {
            b["exchange_index"]: float(b["balance"])
            for b in balance_data.get("balance_breakdown", [])
        }
        shard2_balance = breakdown.get(CRYPTO_EXCHANGE_INDEX, 0.0)
        shard0_balance = breakdown.get(0, 0.0)
        log(f"  Shard balances: shard0=${shard0_balance:.2f}  "
            f"shard{CRYPTO_EXCHANGE_INDEX}=${shard2_balance:.2f}")

        if shard2_balance < MIN_SHARD2_BALANCE and shard0_balance > MIN_SHARD2_BALANCE:
            transfer_amount = min(
                shard0_balance * SHARD2_TOPUP_RATIO,
                shard0_balance - SHARD2_TOPUP_KEEP,
            )
            log(f"  Shard {CRYPTO_EXCHANGE_INDEX} underfunded — "
                f"transferring ${transfer_amount:.2f} from shard 0")
            transfer_to_shard(transfer_amount,
                              from_shard=0, to_shard=CRYPTO_EXCHANGE_INDEX)
            time.sleep(2)
        elif shard2_balance < MIN_SHARD2_BALANCE:
            log(f"  WARNING: shard {CRYPTO_EXCHANGE_INDEX} underfunded and shard 0 cannot top up")
            tg(f"⚠️ <b>Shard {CRYPTO_EXCHANGE_INDEX} underfunded [{MARKET_NAME}]</b>"
               f" — deposit more funds and restart.")
    except Exception as e:
        log(f"  Shard balance check failed: {e}")


# ── One trading cycle ─────────────────────────────────────────────────────────

class CycleContext:
    """State that lives across cycles but is not persisted to disk."""
    def __init__(self) -> None:
        self.stuck_alert_for: set[str] = set()


def run_one_cycle(state: dict, dry_run: bool, ctx: CycleContext) -> str:
    with _state_lock:
        return _cycle_body(state, dry_run, ctx)


def _cycle_body(state: dict, dry_run: bool, ctx: CycleContext) -> str:
    now = datetime.now(timezone.utc)
    window_open, window_close = current_market_window(now)
    in_window = window_open <= now < window_close

    # ── A. Always attempt settlement (even when paused) ───────────────────────
    settled_rows = settle_positions(state, now)
    for row in settled_rows:
        log_row(row)
        ctx.stuck_alert_for.discard(row["trade_id"])
        announce_settlement(row, state)
    if settled_rows:
        save_state(state)

    # ── A2. Stuck-position alerts ─────────────────────────────────────────────
    for pos in state.get("open_positions", []):
        pos_close = datetime.fromisoformat(pos["close_time"])
        if pos_close.tzinfo is None:
            pos_close = pos_close.replace(tzinfo=timezone.utc)
        overdue = (now - pos_close).total_seconds() / 60
        if overdue > STUCK_POSITION_ALERT_MINUTES and pos["trade_id"] not in ctx.stuck_alert_for:
            log(f"  STUCK POSITION: {pos['ticker']} overdue by {overdue:.1f} min")
            tg(f"⚠️ <b>Stuck position [{MARKET_NAME}]</b>\n"
               f"{pos['ticker']} closed {overdue:.1f} min ago but hasn't settled.\n"
               f"Check the result on Kalshi, then send:\n"
               f"<b>/settle {pos['trade_id']} yes</b>  or  "
               f"<b>/settle {pos['trade_id']} no</b>")
            ctx.stuck_alert_for.add(pos["trade_id"])

    # ── B. Pause ──────────────────────────────────────────────────────────────
    if not _trading_active.is_set():
        log("  ⏸ Trading paused — waiting for /resume ...")
        return "paused"

    # ── C. Window ─────────────────────────────────────────────────────────────
    if not in_window:
        n_open = len(state.get("open_positions", []))
        log(f"  Outside window "
            f"({'opens ' + window_open.strftime('%H:%M UTC') if now < window_open else 'closed'})"
            f"  | open positions: {n_open}")
        return "sleep"

    n_open = len(state.get("open_positions", []))
    log(f"\n[{now.strftime('%H:%M:%S UTC')}] "
        f"Window {window_open.strftime('%H:%M')}–{window_close.strftime('%H:%M UTC')}  "
        f"open positions: {n_open}")

    # ── E. Reconcile available_balance with Kalshi before sizing ─────────────
    if not dry_run:
        real_balance = fetch_kalshi_balance()
        if real_balance <= 0:
            log("  BALANCE: fetch failed or zero — skipping this cycle")
            return "sleep"
        drift = real_balance - state["available_balance"]
        if abs(drift) > 0.01:
            log(f"  BALANCE: reconciled available ${state['available_balance']:.2f} → "
                f"${real_balance:.2f} (drift {drift:+.2f})")
        state["available_balance"] = real_balance
        if not state.get("open_positions"):
            state["portfolio_value"] = real_balance

    # ── F. Signal ─────────────────────────────────────────────────────────────
    try:
        signal = get_signal(
            portfolio_value=state["portfolio_value"],
            available_balance=state["available_balance"],
        )
    except Exception as exc:
        msg = f"Signal error: {type(exc).__name__}: {exc}"
        log(f"  ERROR {msg}\n{traceback.format_exc()}")
        tg(f"⚠️ <b>Signal error [{MARKET_NAME}]</b>\n{_esc(msg)}")
        return "sleep"

    decision = signal.get("decision", "PASS")
    log(f"  SIGNAL: {decision}  prob={signal.get('model_prob', 0):.1%}  "
        f"bucket={signal.get('vol_bucket', '-')}  "
        f"reason={signal.get('reason', '')[:80]}")

    if decision == "PASS":
        log_pass(now, signal, signal.get("reason", ""), state)
        return "sleep"

    # ── D. Per-ticker dedup ───────────────────────────────────────────────────
    ticker = signal["ticker"]
    if any(p["ticker"] == ticker for p in state.get("open_positions", [])):
        reason = f"Already holding {ticker}"
        log(f"  {reason} — skipping")
        log_pass(now, signal, reason, state)
        return "sleep"

    direction = decision
    dir_key   = signal["direction_key"]
    is_buy    = dir_key == "buy"

    # ── G. Hard staleness cutoff on the model inputs ──────────────────────────
    signal_age = (datetime.now(timezone.utc) - signal["now"]).total_seconds()
    max_age    = signal.get("signal_max_age_seconds", SIGNAL_MAX_AGE_SECONDS)
    if signal_age > max_age:
        reason = f"Signal too old at order time ({signal_age:.1f}s > {max_age}s)"
        log(f"  {reason} — skipping trade")
        log_pass(now, signal, reason, state)
        return "sleep"

    log(f"  SIGNAL PRICING: touch={signal.get('touch_price')}  limit={signal['trade_price']:.2f}  "
        f"edge_at_prices={signal.get('edge_at_prices')}")

    # ── H. Price every attempt from the LIVE book, then send an IOC order ─────
    order_resp   = None
    attempt_info = None
    last_reason  = "no attempt made"
    attempt      = 0
    for attempt in range(1, ORDER_MAX_ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(ORDER_RETRY_DELAY_SECONDS)

        try:
            info, reason = price_attempt(signal, state, is_buy, dir_key)
        except Exception as e:
            last_reason = f"book fetch failed: {type(e).__name__}: {e}"
            log(f"  ATTEMPT {attempt}: {last_reason} — stopping")
            break
        if info is None:
            last_reason = reason
            log(f"  ATTEMPT {attempt}: {reason} — stopping")
            break

        if info["net_cost"] > state["available_balance"] + 1e-9:
            last_reason = (f"net cost ${info['net_cost']:.2f} exceeds available "
                           f"${state['available_balance']:.2f}")
            log(f"  ATTEMPT {attempt}: {last_reason} — stopping")
            break

        attempt_info = info
        log(f"  ATTEMPT {attempt}/{ORDER_MAX_ATTEMPTS} [{info['quote_source']}]: "
            f"bid={info['yes_bid']:.4f} x{info['bid_size']:.0f}  "
            f"ask={info['yes_ask']:.4f} x{info['ask_size']:.0f}  "
            f"touch={info['touch_price']:.2f}  limit={info['trade_price']:.2f}  "
            f"n={info['n_contracts']}  edge@touch={info['net_edge']:+.2%}  "
            f"edge@limit={info['net_edge_at_limit']:+.2%}")

        order_resp = place_order(
            ticker=ticker, action=dir_key, n_contracts=info["n_contracts"],
            price_dollars=info["trade_price"], dry_run=dry_run,
        )

        # alert only when a submitted order fails to fill
        if order_resp is None:
            tg_async(
                f"⚪ <b>Order not filled [{MARKET_NAME}]</b>  "
                f"attempt {attempt}/{ORDER_MAX_ATTEMPTS}\n"
                f"{direction} {info['n_contracts']}x  {ticker}\n"
                f"Limit: {info['trade_price']:.2f}  "
                f"(bid {info['yes_bid']:.4f} / ask {info['yes_ask']:.4f})\n"
                f"Edge at touch: {info['net_edge']:+.2%}"
            )

        if order_resp is not None:
            break
        last_reason = f"IOC unfilled at limit {info['trade_price']:.2f}"

    if attempt_info is not None:
        signal.update(attempt_info)

    if order_resp is None:
        reason = f"Order unfilled after {attempt} attempt(s): {last_reason}"
        log(f"  {reason}")
        log_pass(now, signal, reason, state,
                 net_edge=attempt_info["net_edge"] if attempt_info else signal.get("net_edge"))
        return "sleep"

    order_id   = order_resp.get("order_id", "unknown")
    fill_count = int(float(order_resp.get("fill_count", 0)))
    if fill_count <= 0:
        reason = f"Order reported zero fill after {attempt} attempt(s)"
        log(f"  {reason}")
        log_pass(now, signal, reason, state, net_edge=signal.get("net_edge"))
        return "sleep"

    raw_fill   = order_resp.get("average_fill_price") or order_resp.get("price") or signal["trade_price"]
    fill_price = float(raw_fill)
    if fill_price > 1.0:
        fill_price /= 100.0
    actual_allocation = fill_count * (fill_price if is_buy else (1.0 - fill_price))
    actual_fee        = kalshi_taker_fee(fill_count, fill_price)
    slippage          = (fill_price - signal["touch_price"]) if is_buy else (signal["touch_price"] - fill_price)

    trade_id = f"T{state['next_trade_id']:04d}"
    position = {
        "trade_id":            trade_id,
        "entered_at":          now.isoformat(),
        "ticker":              ticker,
        "strike":              signal["strike"],
        "close_time":          signal["close_time"].isoformat(),
        "direction":           direction,
        "n_contracts":         fill_count,
        "trade_price":         fill_price,
        "limit_price":         signal["trade_price"],
        "dollar_allocation":   actual_allocation,
        "total_fee":           actual_fee,
        "net_cost":            actual_allocation + actual_fee,
        "model_prob":          signal["model_prob"],
        "prob_low":            signal["prob_low"],
        "prob_high":           signal["prob_high"],
        "raw_edge":            signal["raw_edge"],
        "net_edge":            signal["net_edge"],
        "origin_price":        signal["origin_price"],
        "kalshi_order_id":     order_id,
        "fill_price":          fill_price,
        "fill_count":          fill_count,
        "sigma_raw":           signal.get("sigma_raw", ""),
        "vol_bucket":          signal.get("vol_bucket", ""),
        "calibration_version": signal.get("calibration_version", ""),
    }

    state["open_positions"].append(position)
    state["next_trade_id"] += 1

    # ── K. Post-fill balance reconciliation ───────────────────────────────────
    if dry_run:
        state["available_balance"] -= position["net_cost"]
    else:
        real_balance = fetch_kalshi_balance()
        state["available_balance"] = (real_balance if real_balance > 0
                                      else state["available_balance"] - position["net_cost"])
    save_state(state)

    mode = "DRY RUN" if dry_run else "LIVE"
    log_trade_opened(state, signal, position)
    log(f"\n  → ORDER FILLED [{mode}]: {direction}  {fill_count} contracts @ {fill_price:.4f}  "
        f"(limit {signal['trade_price']:.2f}, touch {signal['touch_price']:.2f}, "
        f"slippage {slippage * 100:+.1f}c)  [{ticker}]  order_id={order_id}  "
        f"trade_id={trade_id}  total open: {len(state['open_positions'])}")
    tg(
        f"📈 <b>Position opened [{mode}] [{MARKET_NAME}]</b>\n"
        f"Trade ID: {trade_id}\n"
        f"Ticker: {ticker}\n"
        f"Direction: <b>{direction}</b>\n"
        f"Strike: ${signal['strike']:,.4f}  |  Spot: ${signal['origin_price']:,.4f}\n"
        f"Model P(YES): {signal['model_prob']:.1%}  "
        f"[{signal['prob_low']:.1%}, {signal['prob_high']:.1%}]  ({signal.get('vol_bucket', '-')})\n"
        f"Fill: {fill_count} contracts @ {fill_price:.4f}  "
        f"(limit {signal['trade_price']:.2f}, slippage {slippage * 100:+.1f}c)\n"
        f"Net edge: {signal['net_edge']:+.1%}\n"
        f"Order ID: {order_id}\n"
        f"Closes: {signal['close_time'].strftime('%H:%M UTC')}\n"
        f"Total open: {len(state['open_positions'])}"
    )
    return "sleep"


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(state: dict, dry_run: bool = False) -> None:
    global _state_ref, _DRY_RUN
    _state_ref = state
    _DRY_RUN   = dry_run

    mode = "DRY RUN" if dry_run else "LIVE"
    log(f"{'=' * 65}")
    log(f"LIVE TRADER STARTED [{mode}]  —  {MARKET_NAME}  ({COINBASE_PRODUCT})")
    log(f"Portfolio : ${state['portfolio_value']:,.2f}")
    log(f"Results   : {TRADES_CSV}")
    log(f"{_calibration_line()}")
    log(f"{'=' * 65}")

    ensure_csv()
    with _state_lock:
        if not dry_run:
            startup_sync(state)
        save_state(state)

    tg(
        f"🚀 <b>Live trader started [{mode}] [{MARKET_NAME}]</b>\n"
        f"Portfolio: <b>${state['portfolio_value']:,.2f}</b>\n"
        f"Trades so far: {state['trade_count']} "
        f"(W:{state['win_count']} / L:{state['loss_count']})\n"
        f"{_calibration_line()}\n"
        f"Send /help for commands"
    )

    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        threading.Thread(target=poll_telegram_commands, daemon=True).start()
        log("Telegram command polling active")

    ctx     = CycleContext()
    crashes = 0

    while True:
        try:
            action  = run_one_cycle(state, dry_run, ctx)
            crashes = 0
        except Exception as exc:
            crashes += 1
            log(f"UNHANDLED EXCEPTION ({crashes}/{MAX_CONSECUTIVE_CRASHES}): "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            tg(f"🔥 <b>Cycle crashed [{MARKET_NAME}]</b> "
               f"({crashes}/{MAX_CONSECUTIVE_CRASHES})\n"
               f"{type(exc).__name__}: {_esc(str(exc)[:300])}")
            try:
                with _state_lock:
                    save_state(state)
            except Exception:
                pass
            if crashes >= MAX_CONSECUTIVE_CRASHES and _trading_active.is_set():
                _trading_active.clear()
                log("🛑 Trading auto-paused after repeated crashes.")
                tg(f"🛑 <b>Trading auto-paused [{MARKET_NAME}]</b> after {crashes} "
                   f"consecutive crashes.\n"
                   f"Settlement keeps running. Fix the issue, then /resume.")
            time.sleep(CRASH_RETRY_SECONDS)
            continue

        if action == "paused":
            _trading_active.wait(timeout=60)
        else:
            sleep_until_next_minute()


# ── Entry point ───────────────────────────────────────────────────────────────

def _handle_sigterm(signum, frame):
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Live trader — {MARKET_NAME}")
    parser.add_argument("--reset",   action="store_true",
                        help="Wipe state and re-sync balance from Kalshi.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate signals but do not place real orders.")
    args = parser.parse_args()

    _signal.signal(_signal.SIGTERM, _handle_sigterm)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.reset:
        state = reset_state()
    else:
        state = load_state()
        log(f"Resuming. Portfolio: ${state['portfolio_value']:,.2f}  "
            f"Trades: {state['trade_count']}  Next ID: T{state['next_trade_id']:04d}  "
            f"Open positions: {len(state.get('open_positions', []))}")

    try:
        run(state, dry_run=args.dry_run)
    except KeyboardInterrupt:
        log("Shutdown requested.")
        with _state_lock:
            save_state(state)
        tg(f"🛑 <b>Trader stopped [{MARKET_NAME}]</b> (shutdown requested).")


if __name__ == "__main__":
    main()