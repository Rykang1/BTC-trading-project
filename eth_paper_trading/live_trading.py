"""
live_trading.py

LIVE trading engine — trades real money via Kalshi API.
Supports multiple simultaneous open positions.

⚠️  THIS TRADES REAL MONEY. Verify paper trading is profitable before use.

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

Run under a supervisor for crash recovery — see deploy/kxbtc_trader.service.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    get_signal, kalshi_get, _sign, KALSHI_BASE_URL,
    fetch_quote, quote_problem, compute_edges,
    kelly_contracts, kalshi_taker_fee,
    MIN_NET_EDGE_BUY, MIN_NET_EDGE_SELL, SELL_MIN_BID, SELL_MAX_SPREAD,
    HORIZON_MINUTES, MIN_MINUTES_TO_CLOSE, SIGNAL_MAX_AGE_SECONDS,
)

# ── Paths ─────────────────────────────────────────────────────────────────────

RESULTS_DIR = ROOT / "live_results"
TRADES_CSV  = RESULTS_DIR / "live_trades.csv"
STATE_FILE  = RESULTS_DIR / "live_state.json"
LOG_FILE    = RESULTS_DIR / "live_log.txt"

# ── Config ────────────────────────────────────────────────────────────────────
# ⚠️  Per-market: review every constant in this block before deploying a new instance.

MARKET_NAME                  = "KXETH15M"   # ← rename for each market instance
CONTRACT_VALUE               = 1.00          # $1.00 per contract — standard Kalshi binary
RUN_DELAY_SECONDS            = 15            # wait after window boundary before first signal
WINDOW_CLOSE_MINUTES         = HORIZON_MINUTES - MIN_MINUTES_TO_CLOSE   # derived
RECHECK_AFTER_SECONDS        = 4
ORDER_FILL_TIMEOUT_SECONDS   = 5    # how long each attempt rests
ORDER_MAX_ATTEMPTS           = 5    # max repricing attempts per signal
STUCK_POSITION_ALERT_MINUTES = 5.0
MAX_CONSECUTIVE_CRASHES      = 10
CRASH_RETRY_SECONDS          = 10
MIN_SHARD2_BALANCE           = 50.0          # top up crypto shard when below this
SHARD2_TOPUP_RATIO           = 0.80          # fraction of shard 0 to move (was inline * 0.80)
SHARD2_TOPUP_KEEP            = 20.0          # minimum to always leave in shard 0 (was inline - 20.0)
CRYPTO_EXCHANGE_INDEX        = 2             # Kalshi shard for crypto markets (was inline 2)
RECENT_SIGNALS_MAX           = 5

# ── Telegram ──────────────────────────────────────────────────────────────────

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN_2", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Shared runtime state ──────────────────────────────────────────────────────
# The Telegram thread can read (/status) and mutate (/settle, /recalc) state
# while the main loop runs. Every access goes through _state_lock.

_trading_active = threading.Event()
_trading_active.set()
_state_lock     = threading.RLock()
_state_ref: dict = {}
_last_update_id = 0
_DRY_RUN        = False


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
    })


def log_trade_opened(state: dict, signal: dict, position: dict) -> None:
    """
    Write a CSV row the moment a trade is placed. pnl/settled_yes/settlement_price/
    settled_at are left blank — that's what marks it as a decision-moment row for
    /recent (vs the outcome row apply_settlement writes later under the same trade_id).
    """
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
        "origin_price":        round(position["origin_price"], 2),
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
    })


# ── Recent signals (/recent) — read from TRADES_CSV ──────────────────────────

def _parse_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _load_recent_decision_rows(n: int = RECENT_SIGNALS_MAX) -> list[dict]:
    """
    Last n decision-moment rows (PASS rows, or a trade's opened row).
    Outcome rows written by apply_settlement have pnl filled in and are excluded.
    """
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

    lines = [f"{icon} <b>{ts}  {decision}</b>  {row.get('ticker', '-')}"]
    band = f"[{lo:.1%}, {hi:.1%}]" if lo is not None and hi is not None else "n/a"
    lines.append(f"Model:  {mp:.1%}  [{_prob_bar(mp)}]  band {band}  ({bucket})")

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
            lines.append(f"Reason: {reason[:100]}")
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
    """Full CSV scan — used only for /recalc, never in the hot path."""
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


# ── State ─────────────────────────────────────────────────────────────────────

def _default_state(balance: float) -> dict:
    return {
        "portfolio_value":   balance,
        "available_balance": balance,
        "trade_count":       0,
        "win_count":         0,
        "loss_count":        0,
        "total_pnl":         0.0,
        "open_positions":    [],     # list of position dicts; replaces open_position: None
        "next_trade_id":     1,
        "metrics_acc":       _empty_acc(),
    }


def _migrate_state(state: dict) -> dict:
    """Bring state files from older versions up to date."""
    # v1→v2: single open_position → open_positions list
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
    """Atomic write: a crash mid-save can never leave a truncated state file."""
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
        tg(f"⚠️ <b>Shard transfer failed</b>\n{e}")
        return False


# ── Order placement ───────────────────────────────────────────────────────────

def place_order(
    ticker: str,
    action: str,
    n_contracts: int,
    price_dollars: float,
    dry_run: bool = False,
) -> dict | None:
    side      = "bid" if action == "buy" else "ask"
    price_str = f"{price_dollars:.2f}"
    body = {
        "ticker":                     ticker,
        "client_order_id":            str(uuid.uuid4()),
        "side":                       side,
        "count":                      str(int(n_contracts)),
        "price":                      price_str,
        "time_in_force":              "good_till_canceled",
        "expiration_time":            int(time.time()) + ORDER_FILL_TIMEOUT_SECONDS,
        "self_trade_prevention_type": "taker_at_cross",
        "exchange_index":             CRYPTO_EXCHANGE_INDEX,
    }

    log(f"  ORDER: {action.upper()} {n_contracts} @ {price_str}  "
        f"side={side}  [{ticker}]  dry_run={dry_run}")

    if dry_run:
        log("  DRY RUN — order not submitted")
        return {
            "order_id":           "DRY-RUN",
            "fill_count":         int(n_contracts),
            "remaining_count":    0,
            "average_fill_price": price_dollars,
        }

    try:
        resp     = kalshi_post("/portfolio/events/orders", body)
        order_id = resp.get("order_id", "unknown")
        log(f"  ORDER PLACED: id={order_id}  waiting {ORDER_FILL_TIMEOUT_SECONDS}s for fill...")
        time.sleep(ORDER_FILL_TIMEOUT_SECONDS)

        status     = kalshi_get(f"/portfolio/orders/{order_id}", auth=True)
        order      = status.get("order", status)
        log(f"  ORDER STATUS RAW: {order}")
        fill_count = int(float(order.get("fill_count_fp") or order.get("fill_count") or 0))
        fill_price = order.get("average_price") or order.get("yes_price_dollars") or price_str

        if fill_count > 0:
            log(f"  ORDER FILLED: {fill_count}/{n_contracts} @ {fill_price}")
            return {
                "order_id":           order_id,
                "fill_count":         fill_count,
                "remaining_count":    n_contracts - fill_count,
                "average_fill_price": fill_price,
                "price":              fill_price,
            }

        log(f"  ORDER EXPIRED: no fill in {ORDER_FILL_TIMEOUT_SECONDS}s")
        return None

    except requests.HTTPError as e:
        log(f"  ORDER ERROR: {e.response.status_code} {e.response.text}")
        tg(f"⚠️ <b>Order error [{MARKET_NAME}]</b>\n"
           f"{e.response.status_code}: {e.response.text[:200]}")
        return None
    except Exception as e:
        log(f"  ORDER ERROR: {type(e).__name__}: {e}")
        tg(f"⚠️ <b>Order error [{MARKET_NAME}]</b>\n{type(e).__name__}: {e}")
        return None

# ── Settlement ────────────────────────────────────────────────────────────────

def fetch_market_result(ticker: str) -> tuple[bool | None, str]:
    """
    Returns (yes_won, settlement_value). yes_won is None if not yet settled or
    the fetch failed. Uses Kalshi's `result` field as the authoritative outcome.
    """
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
    """
    Shared accounting for automatic and manual settlement. Returns the CSV row.

    portfolio_value tracks analytically between settlements and re-anchors to
    Kalshi once all positions are cleared. available_balance always syncs from
    Kalshi so sizing is correct even when multiple positions are open.
    """
    net_pnl          = gross_pnl(pos["direction"], pos["n_contracts"],
                                 pos["trade_price"], yes_won) - pos["total_fee"]
    portfolio_before = state["portfolio_value"]
    portfolio_after  = portfolio_before + net_pnl

    # Remove this position before the balance fetch so the Kalshi call reflects
    # its absence (margin released).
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
            # Re-anchor portfolio_value to Kalshi only when all positions have cleared;
            # otherwise keep the analytical running total so we don't undercount equity
            # that's still tied up in open positions.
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
        "origin_price":        round(pos["origin_price"], 2),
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
    }


def settle_positions(state: dict, now: datetime) -> list[dict]:
    """
    Try to settle every overdue open position. Returns a list of settled CSV rows.
    Iterates a snapshot of the list so mutations inside apply_settlement are safe.
    """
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
    """
    Manual settlement from Telegram. Only fixes the bot's bookkeeping — Kalshi
    settles the real money on its own. Verify the result on Kalshi first.

    selector: trade_id (e.g. 'T0003') or full ticker string.
              May be None when exactly one position is open.
    """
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
                tg(f"⚠️ No position matching <code>{selector}</code>.\n"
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
    "<b>Commands</b>\n"
    "/status — portfolio, open positions, metrics\n"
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
        tg("🛑 <b>Trading paused.</b> Settlement continues. Send /resume to restart.")

    elif cmd in ("/resume", "resume"):
        _trading_active.set()
        log("▶️ Trading RESUMED via Telegram command.")
        tg("▶️ <b>Trading resumed.</b>")

    elif cmd in ("/status", "status"):
        tg(_status_text())

    elif cmd in ("/recent", "recent", "/last5", "last5"):
        tg(recent_signals_text())

    elif cmd in ("/settle", "settle"):
        # Accepted forms:
        #   /settle yes
        #   /settle no
        #   /settle T0003 yes
        #   /settle KXBTC-24DEC99-T12345 no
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
                    tg(f"⚠️ Command failed: {type(e).__name__}: {e}")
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
        self.stuck_alert_for: set[str] = set()   # trade_ids already alerted


def run_one_cycle(state: dict, dry_run: bool, ctx: CycleContext) -> str:
    """Runs one cycle under the state lock. Returns 'paused' or 'sleep'.
    All sleeping happens in run(), outside the lock."""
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
    # No "already holding → skip" block; the balance check (step I) naturally
    # prevents over-allocation. Per-ticker dedup happens after the signal (step F).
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
        log(f"  ERROR {msg}")
        tg(f"⚠️ <b>Signal error [{MARKET_NAME}]</b>\n{msg}")
        return "sleep"

    decision = signal.get("decision", "PASS")
    log(f"  SIGNAL: {decision}  prob={signal.get('model_prob', 0):.1%}  "
        f"bucket={signal.get('vol_bucket', '-')}  "
        f"reason={signal.get('reason', '')[:80]}")

    if decision == "PASS":
        log_pass(now, signal, signal.get("reason", ""), state)
        return "sleep"

    # ── D. Per-ticker dedup ───────────────────────────────────────────────────
    # Prevents doubling up if the same ticker is already open (e.g. settlement
    # is delayed from the previous window).
    ticker = signal["ticker"]
    if any(p["ticker"] == ticker for p in state.get("open_positions", [])):
        reason = f"Already holding {ticker}"
        log(f"  {reason} — skipping")
        log_pass(now, signal, reason, state)
        return "sleep"

    direction   = decision
    dir_key     = signal["direction_key"]
    is_buy      = dir_key == "buy"
    n_contracts = signal["n_contracts"]
    trade_price = signal["trade_price"]

    # ── G. Recheck quote if the signal has aged ───────────────────────────────
    signal_age = (datetime.now(timezone.utc) - signal["now"]).total_seconds()
    if signal_age > RECHECK_AFTER_SECONDS:
        try:
            fresh_bid, fresh_ask = fetch_quote(signal["ticker"])
        except Exception as e:
            log(f"  RECHECK: quote fetch failed ({e}) — skipping trade")
            return "sleep"

        problem = quote_problem(fresh_bid, fresh_ask)
        if problem:
            log(f"  RECHECK: {problem} — skipping trade")
            return "sleep"

        raw_buy, net_buy, raw_sell, net_sell = compute_edges(
            signal["prob_low"], signal["prob_high"], fresh_bid, fresh_ask
        )
        min_edge = signal.get("min_acceptable_net_edge",
                              MIN_NET_EDGE_BUY if is_buy else MIN_NET_EDGE_SELL)

        if is_buy:
            fresh_raw, fresh_net = raw_buy, net_buy
            new_price = min(fresh_ask + 0.01, 0.99)
        else:
            fresh_raw, fresh_net = raw_sell, net_sell
            new_price = fresh_bid
            if fresh_bid < SELL_MIN_BID or (fresh_ask - fresh_bid) > SELL_MAX_SPREAD:
                reason = (f"SELL guard failed on recheck (bid={fresh_bid:.4f}, "
                          f"spread={fresh_ask - fresh_bid:.4f})")
                log(f"  RECHECK: {reason} — skipping trade")
                log_pass(now, signal, reason, state, net_edge=fresh_net)
                return "sleep"

        if fresh_net < min_edge:
            reason = f"Edge vanished on recheck ({signal['net_edge']:+.2%} → {fresh_net:+.2%})"
            log(f"  RECHECK: {reason} — skipping trade")
            log_pass(now, signal, reason, state, net_edge=fresh_net)
            return "sleep"

        kelly_prob = signal["prob_low"] if is_buy else signal["prob_high"]
        n_contracts, dollar_allocation = kelly_contracts(
            kelly_prob, new_price,
            state["portfolio_value"], state["available_balance"], dir_key,
        )
        if n_contracts == 0:
            reason = "Kelly rounds to 0 contracts after reprice"
            log(f"  RECHECK: {reason} — skipping")
            log_pass(now, signal, reason, state, net_edge=fresh_net)
            return "sleep"

        trade_price = new_price
        total_fee   = kalshi_taker_fee(n_contracts, trade_price)
        signal.update(
            n_contracts=n_contracts, dollar_allocation=dollar_allocation,
            total_fee=total_fee, net_cost=dollar_allocation + total_fee,
            trade_price=trade_price, net_edge=fresh_net, raw_edge=fresh_raw,
            yes_bid=fresh_bid, yes_ask=fresh_ask,
        )
        log(f"  RECHECK: age={signal_age:.1f}s  bid={fresh_bid:.4f} ask={fresh_ask:.4f}  "
            f"edge → {fresh_net:+.2%}  resized to {n_contracts} @ {trade_price:.4f}")
    else:
        log(f"  RECHECK: skipped (signal age={signal_age:.1f}s — still fresh)")

    # ── H. Hard staleness cutoff on the model inputs ──────────────────────────
    signal_age = (datetime.now(timezone.utc) - signal["now"]).total_seconds()
    max_age    = signal.get("signal_max_age_seconds", SIGNAL_MAX_AGE_SECONDS)
    if signal_age > max_age:
        reason = f"Signal too old at order time ({signal_age:.1f}s > {max_age}s)"
        log(f"  {reason} — skipping trade")
        log_pass(now, signal, reason, state)
        return "sleep"

    # ── I. Final affordability check (after any reprice) ──────────────────────
    log(f"  BALANCE CHECK: available=${state['available_balance']:.2f}  "
        f"net_cost=${signal['net_cost']:.2f}  n={n_contracts}  price={trade_price:.4f}  "
        f"edge_at_prices={signal.get('edge_at_prices')}")
    if signal["net_cost"] > state["available_balance"] + 1e-9:
        reason = (f"Net cost ${signal['net_cost']:.2f} exceeds available "
                  f"${state['available_balance']:.2f}")
        log(f"  Skipping — {reason}")
        log_pass(now, signal, reason, state)
        return "sleep"

    # ── J. Place order ────────────────────────────────────────────────────────
    order_resp = None
    for attempt in range(1, ORDER_MAX_ATTEMPTS + 1):

        # Reprice on attempts after the first
        if attempt > 1:
            try:
                fresh_bid, fresh_ask = fetch_quote(signal["ticker"])
            except Exception as e:
                log(f"  REPRICE: quote fetch failed ({e}) — stopping attempts")
                break

            problem = quote_problem(fresh_bid, fresh_ask)
            if problem:
                log(f"  REPRICE: {problem} — stopping attempts")
                break

            raw_buy, net_buy, raw_sell, net_sell = compute_edges(
                signal["prob_low"], signal["prob_high"], fresh_bid, fresh_ask
            )
            min_edge = signal.get("min_acceptable_net_edge",
                                  MIN_NET_EDGE_BUY if is_buy else MIN_NET_EDGE_SELL)

            if is_buy:
                fresh_net = net_buy
                new_price = min(fresh_ask + 0.01, 0.99)
            else:
                fresh_net = net_sell
                new_price = fresh_bid
                if fresh_bid < SELL_MIN_BID or (fresh_ask - fresh_bid) > SELL_MAX_SPREAD:
                    log(f"  REPRICE: SELL guard failed (bid={fresh_bid:.4f}) — stopping")
                    break

            if fresh_net < min_edge:
                log(f"  REPRICE: edge gone ({fresh_net:+.2%} < {min_edge:+.2%}) — stopping")
                log_pass(now, signal, f"Edge gone on reprice attempt {attempt}", state,
                         net_edge=fresh_net)
                break

            trade_price = new_price
            n_contracts, dollar_allocation = kelly_contracts(
                signal["prob_low"] if is_buy else signal["prob_high"],
                trade_price,
                state["portfolio_value"], state["available_balance"], dir_key,
            )
            if n_contracts == 0:
                log(f"  REPRICE: Kelly=0 after reprice — stopping")
                break

            log(f"  REPRICE attempt {attempt}: bid={fresh_bid:.4f} ask={fresh_ask:.4f}  "
                f"new_price={trade_price:.4f}  edge={fresh_net:+.2%}")

        order_resp = place_order(
            ticker=signal["ticker"], action=dir_key, n_contracts=n_contracts,
            price_dollars=trade_price, dry_run=dry_run,
        )
        if order_resp is not None:
            break
        log(f"  ATTEMPT {attempt}/{ORDER_MAX_ATTEMPTS} unfilled")

    if order_resp is None:
        reason = f"Order unfilled after {ORDER_MAX_ATTEMPTS} attempts"
        log(f"  {reason}")
        log_pass(now, signal, reason, state, net_edge=signal.get("net_edge"))
        return "sleep"

    order_id   = order_resp.get("order_id", "unknown")
    fill_count = int(float(order_resp.get("fill_count", n_contracts)))
    if fill_count <= 0:
        reason = f"Order unfilled after {ORDER_MAX_ATTEMPTS} attempts"
        log(f"  {reason}")
        log_pass(now, signal, reason, state, net_edge=signal.get("net_edge"))
        return "sleep"
    raw_fill   = order_resp.get("average_fill_price") or order_resp.get("price") or trade_price
    fill_price = float(raw_fill)
    if fill_price > 1.0:
        fill_price /= 100.0
    actual_allocation = fill_count * (fill_price if is_buy else (1.0 - fill_price))
    actual_fee        = kalshi_taker_fee(fill_count, fill_price)

    trade_id = f"T{state['next_trade_id']:04d}"
    position = {
        "trade_id":            trade_id,
        "entered_at":          now.isoformat(),
        "ticker":              signal["ticker"],
        "strike":              signal["strike"],
        "close_time":          signal["close_time"].isoformat(),
        "direction":           direction,
        "n_contracts":         fill_count,
        "trade_price":         fill_price,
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
    log(f"\n  → ORDER PLACED [{mode}]: {direction}  {fill_count} contracts @ {fill_price:.4f}  "
        f"[{signal['ticker']}]  order_id={order_id}  trade_id={trade_id}  "
        f"total open: {len(state['open_positions'])}")
    tg(
        f"📈 <b>Position opened [{mode}] [{MARKET_NAME}]</b>\n"
        f"Trade ID: {trade_id}\n"
        f"Ticker: {signal['ticker']}\n"
        f"Direction: <b>{direction}</b>\n"
        f"Strike: ${signal['strike']:,.2f}  |  BTC: ${signal['origin_price']:,.2f}\n"
        f"Model P(YES): {signal['model_prob']:.1%}  "
        f"[{signal['prob_low']:.1%}, {signal['prob_high']:.1%}]  ({signal.get('vol_bucket', '-')})\n"
        f"Fill: {fill_count} contracts @ {fill_price:.4f}\n"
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
    log(f"LIVE TRADER STARTED [{mode}]  —  {MARKET_NAME}")
    log(f"Portfolio : ${state['portfolio_value']:,.2f}")
    log(f"Results   : {TRADES_CSV}")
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
               f"{type(exc).__name__}: {str(exc)[:300]}")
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