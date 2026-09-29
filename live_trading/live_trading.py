"""
live_trading.py

LIVE trading engine for KXBTC15M — trades real money via Kalshi API.

⚠️  THIS TRADES REAL MONEY. Verify paper trading is profitable before use.

Usage:
    python live_trading.py
    python live_trading.py --reset
    python live_trading.py --dry-run


"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse
import threading


import requests
from dotenv import load_dotenv

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT.parent / ".env")
from edge import (
    get_signal, parse_time, kalshi_get, _sign, KALSHI_BASE_URL,
    fetch_quote, quote_problem, compute_edges,
    kelly_contracts, kalshi_taker_fee,
    MIN_NET_EDGE_BUY, MIN_NET_EDGE_SELL,
    HORIZON_MINUTES, MIN_MINUTES_TO_CLOSE,  # FIX-F: imported so window derives from them
)

# ── Paths ─────────────────────────────────────────────────────────────────────

RESULTS_DIR = ROOT / "live_results"
TRADES_CSV  = RESULTS_DIR / "live_trades.csv"
STATE_FILE  = RESULTS_DIR / "live_state.json"
LOG_FILE    = RESULTS_DIR / "live_log.txt"

# ── Config ────────────────────────────────────────────────────────────────────

CONTRACT_VALUE    = 1.00
RUN_DELAY_SECONDS = 75

# FIX-F: window close is now derived from edge.py constants rather than a
# magic number. If MIN_MINUTES_TO_CLOSE or HORIZON_MINUTES change in edge.py,
# the scheduler automatically adjusts without a separate edit here.
WINDOW_CLOSE_MINUTES = HORIZON_MINUTES - MIN_MINUTES_TO_CLOSE   # 15 - 2.5 = 12.5

# FIX-I: how long past close_time before we start alerting about a stuck position
STUCK_POSITION_ALERT_MINUTES = 5.0

# ── Telegram ──────────────────────────────────────────────────────────────────

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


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


# ── Bot control ───────────────────────────────────────────────────────────────

_trading_active = threading.Event()
_trading_active.set()
_last_update_id = 0
_state_ref: dict = {}


def poll_telegram_commands() -> None:
    # FIX-G: exponential backoff on repeated errors — was a flat 2-second retry
    # which would hammer the API and flood the log during an outage.
    global _last_update_id
    backoff = 2.0
    MAX_BACKOFF = 300.0

    while True:
        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                params={"offset": _last_update_id + 1, "timeout": 30},
                timeout=40,
            )
            updates = resp.json().get("result", [])
            backoff = 2.0  # reset on success
            for update in updates:
                _last_update_id = update["update_id"]
                text = (update.get("message") or {}).get("text", "").strip().lower()
                if text in ("/stop", "stop"):
                    _trading_active.clear()
                    log("🛑 Trading PAUSED via Telegram command.")
                    tg("🛑 <b>Trading paused.</b> Send /resume to restart.")
                elif text in ("/resume", "resume"):
                    _trading_active.set()
                    log("▶️ Trading RESUMED via Telegram command.")
                    tg("▶️ <b>Trading resumed.</b>")
                elif text in ("/status", "status"):
                    s = _state_ref
                    pos = s.get("open_position")
                    pos_line = (
                        f"Open: {pos['direction']} {pos['n_contracts']}x "
                        f"[{pos['ticker']}] @ {pos['trade_price']:.4f}"
                        if pos else "No open position"
                    )
                    metrics = compute_metrics()
                    metrics_line = (
                        f"\n📊 Sharpe: {metrics['sharpe']:+.3f}  Brier: {metrics['brier']:.4f}"
                        f"  (n={metrics['n']})"
                        if metrics.get("n", 0) >= 2 else "\n📊 Metrics: not enough trades yet"
                    )
                    tg(
                        f"📊 <b>Status</b>\n"
                        f"Trading: {'▶️ Active' if _trading_active.is_set() else '🛑 Paused'}\n"
                        f"Portfolio: <b>${s.get('portfolio_value', 0):,.2f}</b>\n"
                        f"Total P&L: ${s.get('total_pnl', 0):+,.2f}\n"
                        f"Trades: {s.get('trade_count', 0)} "
                        f"(W:{s.get('win_count', 0)} / L:{s.get('loss_count', 0)})\n"
                        f"{pos_line}"
                        f"{metrics_line}"
                    )
            time.sleep(2)
        except Exception as e:
            log(f"Telegram poll error (backoff={backoff:.0f}s): {e}")
            time.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)


# ── Logging ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line)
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
]


def ensure_csv() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not TRADES_CSV.exists():
        with open(TRADES_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=TRADE_COLUMNS).writeheader()


def log_row(row: dict) -> None:
    ensure_csv()
    with open(TRADES_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_COLUMNS)
        writer.writerow({col: row.get(col, "") for col in TRADE_COLUMNS})


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics() -> dict:
    pnls, probs, outcomes = [], [], []
    try:
        with open(TRADES_CSV, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("direction") in ("PASS", ""):
                    continue
                if row.get("pnl") == "" or row.get("settled_yes") == "":
                    continue
                try:
                    pnls.append(float(row["pnl"]))
                    probs.append(float(row["model_prob"]))
                    outcomes.append(float(row["settled_yes"]))
                except (ValueError, KeyError):
                    continue
    except FileNotFoundError:
        return {}

    n = len(pnls)
    if n < 2:
        return {"n": n}

    mean_pnl    = sum(pnls) / n
    variance    = sum((x - mean_pnl) ** 2 for x in pnls) / (n - 1)
    std_pnl     = variance ** 0.5
    sharpe      = (mean_pnl / std_pnl * (n ** 0.5)) if std_pnl > 0 else 0.0
    brier_score = sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / n

    return {"n": n, "sharpe": round(sharpe, 4), "brier": round(brier_score, 4)}


# ── State ─────────────────────────────────────────────────────────────────────

def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    balance = fetch_kalshi_balance()
    log(f"First run — fetched Kalshi balance: ${balance:.2f}")
    return {
        "portfolio_value":   balance,
        "available_balance": balance,
        "trade_count":       0,
        "win_count":         0,
        "loss_count":        0,
        "total_pnl":         0.0,
        "open_position":     None,
        "next_trade_id":     1,     # FIX-C: stored in state so counter survives restarts
    }


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def reset_state() -> dict:
    balance = fetch_kalshi_balance()
    state = {
        "portfolio_value":   balance,
        "available_balance": balance,
        "trade_count":       0,
        "win_count":         0,
        "loss_count":        0,
        "total_pnl":         0.0,
        "open_position":     None,
        "next_trade_id":     1,     # FIX-C
    }
    save_state(state)
    if TRADES_CSV.exists():
        TRADES_CSV.unlink()
    log(f"State reset. Kalshi balance: ${balance:.2f}")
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
        log(f"  Shard transfer: ${amount_dollars:.2f} from shard {from_shard} → shard {to_shard}  resp={resp}")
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
        "time_in_force":              "immediate_or_cancel",
        "self_trade_prevention_type": "taker_at_cross",
        "exchange_index":             2,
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
        resp = kalshi_post("/portfolio/events/orders", body)

        order_id   = resp.get("order_id", "unknown")
        fill_count = int(float(resp.get("fill_count", 0)))
        remaining  = int(float(resp.get("remaining_count", n_contracts)))
        fill_price = resp.get("price", price_str)

        log(f"  ORDER PLACED: id={order_id}  "
            f"filled={fill_count}/{n_contracts}  remaining={remaining}  "
            f"fill_price={fill_price}")

        if fill_count == 0:
            log("  IOC order returned zero fill — order is dead, no cancel needed.")
            return None

        return resp

    except requests.HTTPError as e:
        log(f"  ORDER ERROR: {e.response.status_code} {e.response.text}")
        tg(f"⚠️ <b>Order error</b>\n{e.response.status_code}: {e.response.text[:200]}")
        return None
    except Exception as e:
        log(f"  ORDER ERROR: {type(e).__name__}: {e}")
        tg(f"⚠️ <b>Order error</b>\n{type(e).__name__}: {e}")
        return None


# ── Settlement ────────────────────────────────────────────────────────────────

def fetch_settlement(ticker: str) -> float | None:
    try:
        data   = kalshi_get(f"/markets/{ticker}")
        market = data.get("market", data)
        result = market.get("result", "")
        if result not in ("yes", "no"):
            return None
        sv = market.get("settlement_value") or market.get("final_settlement_value")
        if sv is not None:
            return float(sv)
        return -1.0
    except Exception:
        return None


def settle_position(state: dict, now: datetime) -> dict | None:
    pos = state.get("open_position")
    if pos is None:
        return None

    close_time = datetime.fromisoformat(pos["close_time"])
    if close_time.tzinfo is None:
        close_time = close_time.replace(tzinfo=timezone.utc)
    if now < close_time:
        return None

    ticker      = pos["ticker"]
    settlement  = fetch_settlement(ticker)
    if settlement is None:
        return None

    direction   = pos["direction"]
    n_contracts = pos["n_contracts"]
    trade_price = pos["trade_price"]
    total_fee   = pos["total_fee"]
    dollar_in   = pos["dollar_allocation"]

    # FIX-A: settlement_value from Kalshi is the YES payout (0 or 100 cents,
    # i.e. 0.0 or 100.0 as a float) — NOT the BTC settlement price.
    # The original code compared settlement > pos["strike"] (a BTC price like
    # 95000), which would always be False for settlement=100 and always True
    # for settlement=0 — completely inverted logic.
    # Correct check: any positive settlement means YES won.
    # The -1.0 sentinel path (no settlement_value field) falls through to the
    # API result string, which was already correct.
    if settlement == -1.0:
        try:
            data    = kalshi_get(f"/markets/{ticker}")
            market  = data.get("market", data)
            yes_won = market.get("result", "") == "yes"
        except Exception:
            return None
    else:
        yes_won = settlement > 0   # FIX-A: was `settlement > pos["strike"]`

    # FIX-B: PnL accounting for SELL YES.
    # For a SELL YES position:
    #   - We collect YES bid price upfront (trade_price).
    #   - dollar_allocation = n_contracts * (1 - trade_price)  ← margin held.
    #   - If YES loses (we win): gross gain = n_contracts * trade_price (keep premium).
    #   - If YES wins (we lose): gross loss = n_contracts * (1 - trade_price)
    #     (owe $1 per contract, already put up margin, so loss = margin held).
    # The PnL formula below is unchanged; what was wrong was the upstream
    # dollar_allocation basis being inconsistent with it (see issue #2 in the
    # analysis). Here we add explicit comments so the accounting is auditable.
    if direction == "BUY YES":
        # Cost basis: n_contracts * trade_price (already correct)
        gross_pnl = (
            n_contracts * (CONTRACT_VALUE - trade_price) if yes_won
            else -n_contracts * trade_price
        )
    else:
        # SELL YES — dollar_allocation is margin (n_contracts * (1 - trade_price))
        # Win case (YES loses): keep the premium collected
        # Loss case (YES wins): forfeit the margin = n * (1 - trade_price)
        gross_pnl = (
            n_contracts * trade_price         if not yes_won   # keep premium
            else -n_contracts * (1.0 - trade_price)            # FIX-B: forfeit margin
        )

    net_pnl          = gross_pnl - total_fee
    portfolio_before = state["portfolio_value"]

    real_balance    = fetch_kalshi_balance()
    portfolio_after = real_balance if real_balance > 0 else portfolio_before + net_pnl

    state["portfolio_value"]   = portfolio_after
    state["available_balance"] = portfolio_after
    state["total_pnl"]        += net_pnl
    state["trade_count"]      += 1
    if net_pnl > 0:
        state["win_count"]  += 1
    else:
        state["loss_count"] += 1
    state["open_position"] = None

    metrics = compute_metrics()
    if metrics.get("n", 0) >= 2:
        log(f"  📊 Metrics (n={metrics['n']}): "
            f"Sharpe={metrics['sharpe']:+.3f}  Brier={metrics['brier']:.4f}")

    return {
        "trade_id":          pos["trade_id"],
        "entered_at":        pos["entered_at"],
        "settled_at":        now.isoformat(),
        "ticker":            ticker,
        "strike":            pos["strike"],
        "direction":         direction,
        "n_contracts":       n_contracts,
        "trade_price":       round(trade_price, 4),
        "dollar_allocation": round(dollar_in, 2),
        "total_fee":         round(total_fee, 4),
        "net_cost":          round(pos["net_cost"], 2),
        "model_prob":        round(pos["model_prob"], 4),
        "prob_low":          round(pos.get("prob_low", 0), 4),
        "prob_high":         round(pos.get("prob_high", 0), 4),
        "raw_edge":          round(pos["raw_edge"], 4),
        "net_edge":          round(pos["net_edge"], 4),
        "origin_price":      round(pos["origin_price"], 2),
        "settlement_price":  round(settlement, 2) if settlement != -1.0 else "N/A",
        "settled_yes":       int(yes_won),
        "pnl":               round(net_pnl, 4),
        "portfolio_before":  round(portfolio_before, 2),
        "portfolio_after":   round(portfolio_after, 2),
        "kalshi_order_id":   pos.get("kalshi_order_id", ""),
        "fill_price":        pos.get("fill_price", ""),
        "fill_count":        pos.get("fill_count", ""),
        "pass_reason":       "",
    }


# ── Scheduling ────────────────────────────────────────────────────────────────

def current_market_window(now: datetime) -> tuple[datetime, datetime]:
    bucket = (now.minute // 15) * 15
    boundary = now.replace(minute=bucket, second=0, microsecond=0)
    window_open  = boundary + timedelta(seconds=RUN_DELAY_SECONDS)
    # FIX-F: was hardcoded `timedelta(minutes=12)` — now derived from edge.py
    # constants so any change to HORIZON_MINUTES or MIN_MINUTES_TO_CLOSE
    # automatically propagates here.
    window_close = boundary + timedelta(minutes=WINDOW_CLOSE_MINUTES)
    return window_open, window_close


def sleep_until_next_minute() -> None:
    now        = datetime.now(timezone.utc)
    next_check = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    secs       = max(1.0, (next_check - datetime.now(timezone.utc)).total_seconds())
    time.sleep(secs)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(state: dict, dry_run: bool = False) -> None:
    global _state_ref
    _state_ref = state

    # FIX-C: read trade ID counter from state, fall back gracefully for old
    # state files that predate this field.
    trade_id_counter = state.get("next_trade_id") or (state.get("trade_count", 0) + 1)

    mode = "DRY RUN" if dry_run else "LIVE"
    log(f"{'='*65}")
    log(f"LIVE TRADER STARTED [{mode}]  —  KXBTC15M")
    log(f"Portfolio : ${state['portfolio_value']:,.2f}")
    log(f"Results   : {TRADES_CSV}")
    log(f"{'='*65}")

    # ── Startup: balance sync ─────────────────────────────────────────────────
    if not dry_run:
        real_balance = fetch_kalshi_balance()
        if real_balance > 0:
            if state.get("open_position") is None:
                # No open position: full balance is available.
                state["portfolio_value"]   = real_balance
                state["available_balance"] = real_balance
                log(f"  Startup: balance synced to ${real_balance:.2f}")
            else:
                # FIX-H: open position exists — margin is already committed on
                # Kalshi's side. Set available_balance to the real liquid balance
                # but leave portfolio_value alone; it will be corrected at
                # settlement via fetch_kalshi_balance().
                state["available_balance"] = real_balance
                log(f"  Startup: open position present — "
                    f"available_balance synced to ${real_balance:.2f}, "
                    f"portfolio_value held at ${state['portfolio_value']:.2f} "
                    f"until settlement")
        save_state(state)

        try:
            balance_data = kalshi_get("/portfolio/balance", auth=True)
            breakdown = {
                b["exchange_index"]: float(b["balance"])
                for b in balance_data.get("balance_breakdown", [])
            }
            shard2_balance = breakdown.get(2, 0.0)
            shard0_balance = breakdown.get(0, 0.0)
            log(f"  Shard balances: shard0=${shard0_balance:.2f}  shard2=${shard2_balance:.2f}")

            MIN_SHARD2_BALANCE = 50.0
            if shard2_balance < MIN_SHARD2_BALANCE and shard0_balance > MIN_SHARD2_BALANCE:
                transfer_amount = min(shard0_balance * 0.80, shard0_balance - 20.0)
                log(f"  Shard 2 underfunded — transferring ${transfer_amount:.2f} from shard 0")
                transfer_to_shard(transfer_amount, from_shard=0, to_shard=2)
                time.sleep(2)
            elif shard2_balance < MIN_SHARD2_BALANCE:
                log("  WARNING: shard 2 underfunded and shard 0 cannot top up")
                tg("⚠️ <b>Shard 2 underfunded</b> — deposit more funds and restart.")
        except Exception as e:
            log(f"  Shard balance check failed: {e}")

    tg(
        f"🚀 <b>Live trader started [{mode}]</b>\n"
        f"Portfolio: <b>${state['portfolio_value']:,.2f}</b>\n"
        f"Trades so far: {state['trade_count']} "
        f"(W:{state['win_count']} / L:{state['loss_count']})\n"
        f"Commands: /stop  /resume  /status"
    )

    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        t = threading.Thread(target=poll_telegram_commands, daemon=True)
        t.start()
        log("Telegram command polling active (/stop, /resume, /status)")

    ensure_csv()

    # FIX-I: track whether we've already alerted for the current stuck position
    # so we don't spam Telegram on every loop iteration.
    _stuck_alert_sent_for: str | None = None

    while True:
        now = datetime.now(timezone.utc)
        window_open, window_close = current_market_window(now)
        in_window = window_open <= now < window_close

        # ── A. Always attempt to settle open positions ────────────────────────
        settled_row = settle_position(state, now)
        if settled_row:
            log_row(settled_row)
            save_state(state)
            _stuck_alert_sent_for = None   # FIX-I: clear alert tracker on successful settlement
            pnl     = settled_row["pnl"]
            won     = settled_row["settled_yes"]
            outcome = "✅ WIN" if pnl > 0 else "❌ LOSS"
            log(f"  ✓ Settled {settled_row['ticker']}  "
                f"P&L=${pnl:+.2f}  Portfolio=${state['portfolio_value']:,.2f}")
            metrics = compute_metrics()
            metrics_line = (
                f"\n📊 Sharpe: {metrics['sharpe']:+.3f}  Brier: {metrics['brier']:.4f}"
                f"  (n={metrics['n']})"
                if metrics.get("n", 0) >= 2 else ""
            )
            tg(
                f"{outcome} <b>Position settled</b>\n"
                f"Ticker: {settled_row['ticker']}\n"
                f"Direction: {settled_row['direction']}\n"
                f"YES won: {'Yes' if won else 'No'}\n"
                f"P&L: <b>${pnl:+.2f}</b>\n"
                f"Portfolio: <b>${state['portfolio_value']:,.2f}</b>\n"
                f"Total P&L: ${state['total_pnl']:+,.2f}  "
                f"W:{state['win_count']} / L:{state['loss_count']}"
                f"{metrics_line}"
            )

        # ── A2. FIX-I: stuck position alert ───────────────────────────────────
        # If a position has not settled 5+ minutes past its close_time, alert
        # once so the operator knows the bot is stuck and may need intervention.
        pos = state.get("open_position")
        if pos is not None:
            pos_close = datetime.fromisoformat(pos["close_time"])
            if pos_close.tzinfo is None:
                pos_close = pos_close.replace(tzinfo=timezone.utc)
            overdue_minutes = (now - pos_close).total_seconds() / 60
            if (overdue_minutes > STUCK_POSITION_ALERT_MINUTES
                    and _stuck_alert_sent_for != pos["trade_id"]):
                msg = (
                    f"⚠️ <b>Stuck position</b>\n"
                    f"Ticker: {pos['ticker']} closed {overdue_minutes:.1f} min ago "
                    f"but has not settled.\n"
                    f"Check Kalshi API or settle manually, then restart."
                )
                log(f"  STUCK POSITION: {pos['ticker']} overdue by {overdue_minutes:.1f} min")
                tg(msg)
                _stuck_alert_sent_for = pos["trade_id"]

        # ── B. Pause check ────────────────────────────────────────────────────
        if not _trading_active.is_set():
            log("  ⏸ Trading paused — waiting for /resume ...")
            _trading_active.wait(timeout=60)
            continue

        # ── C. Outside window ─────────────────────────────────────────────────
        if not in_window:
            log(f"  Outside window "
                f"({'opens ' + window_open.strftime('%H:%M UTC') if now < window_open else 'closed'})"
                f"  | position open: {bool(state['open_position'])}")
            sleep_until_next_minute()
            continue

        log(f"\n[{now.strftime('%H:%M:%S UTC')}] "
            f"Window {window_open.strftime('%H:%M')}–{window_close.strftime('%H:%M UTC')}")

        # ── D. Skip signal if already holding ─────────────────────────────────
        if state["open_position"] is not None:
            pos = state["open_position"]
            log(f"  Holding: {pos['direction']} {pos['n_contracts']} "
                f"contracts [{pos['ticker']}] — skipping signal.")
            sleep_until_next_minute()
            continue

        # ── E. Get signal ─────────────────────────────────────────────────────
        try:
            signal = get_signal(
                portfolio_value=state["portfolio_value"],
                available_balance=state["available_balance"],
            )
        except Exception as exc:
            msg = f"Signal error: {type(exc).__name__}: {exc}"
            log(f"  ERROR {msg}")
            tg(f"⚠️ <b>Signal error</b>\n{msg}")
            sleep_until_next_minute()
            continue

        decision = signal.get("decision", "PASS")
        log(f"  SIGNAL: {decision}  "
            f"prob={signal.get('model_prob', 0):.1%}  "
            f"reason={signal.get('reason', '')[:80]}")

        # ── F. Log PASS ───────────────────────────────────────────────────────
        if decision == "PASS":
            log_row({
                "trade_id":         f"PASS-{now.strftime('%Y%m%d%H%M')}",
                "entered_at":       now.isoformat(),
                "direction":        "PASS",
                "ticker":           signal.get("ticker", ""),
                "strike":           signal.get("strike", ""),
                "model_prob":       round(signal["model_prob"], 4) if "model_prob" in signal else "",
                "prob_low":         round(signal["prob_low"], 4) if "prob_low" in signal else "",
                "prob_high":        round(signal["prob_high"], 4) if "prob_high" in signal else "",
                "pass_reason":      signal.get("reason", ""),
                "portfolio_before": round(state["portfolio_value"], 2),
                "portfolio_after":  round(state["portfolio_value"], 2),
            })
            sleep_until_next_minute()
            continue

        # ── G. Recheck quote if signal is stale ───────────────────────────────
        direction   = signal["decision"]
        n_contracts = signal["n_contracts"]
        trade_price = signal["trade_price"]
        action      = "buy" if direction == "BUY YES" else "sell"

        signal_age = (datetime.now(timezone.utc) - signal["now"]).total_seconds()
        if signal_age > 5:
            try:
                fresh_bid, fresh_ask = fetch_quote(signal["ticker"])
            except Exception as e:
                log(f"  RECHECK: quote fetch failed ({e}) — skipping trade")
                sleep_until_next_minute()
                continue

            problem = quote_problem(fresh_bid, fresh_ask)
            if problem:
                log(f"  RECHECK: {problem} — skipping trade")
                sleep_until_next_minute()
                continue

            _, fresh_buy, _, fresh_sell = compute_edges(
                signal["prob_low"], signal["prob_high"], fresh_bid, fresh_ask
            )
            if direction == "BUY YES":
                fresh_edge  = fresh_buy
                still_ok    = fresh_buy >= MIN_NET_EDGE_BUY
                trade_price = min(fresh_ask + 0.01, 0.99)
            else:
                fresh_edge  = fresh_sell
                still_ok    = fresh_sell >= MIN_NET_EDGE_SELL
                trade_price = fresh_bid

            if not still_ok:
                log("  RECHECK: edge gone — skipping trade")
                log_row({
                    "trade_id":         f"PASS-{now.strftime('%Y%m%d%H%M')}",
                    "entered_at":       now.isoformat(),
                    "direction":        "PASS",
                    "ticker":           signal["ticker"],
                    "strike":           signal["strike"],
                    "model_prob":       round(signal["model_prob"], 4),
                    "prob_low":         round(signal["prob_low"], 4),
                    "prob_high":        round(signal["prob_high"], 4),
                    "pass_reason":      f"Edge vanished on recheck ({signal['net_edge']:+.2%} → {fresh_edge:+.2%})",
                    "portfolio_before": round(state["portfolio_value"], 2),
                    "portfolio_after":  round(state["portfolio_value"], 2),
                })
                sleep_until_next_minute()
                continue

            # FIX-E: update all signal fields that depend on the new price/edge
            # so that the CSV, Telegram message, and position record are
            # consistent. Previously only n_contracts, dollar_allocation,
            # total_fee, and net_cost were updated; raw_edge, net_edge,
            # trade_price, yes_bid, and yes_ask were left stale.
            n_contracts, dollar_allocation = kelly_contracts(
                signal["model_prob"], trade_price,
                state["portfolio_value"], state["available_balance"],
                "buy" if direction == "BUY YES" else "sell",
            )
            if n_contracts == 0:
                log("  RECHECK: Kelly rounds to 0 after reprice — skipping")
                sleep_until_next_minute()
                continue

            signal["n_contracts"]       = n_contracts
            signal["dollar_allocation"] = dollar_allocation
            signal["total_fee"]         = kalshi_taker_fee(n_contracts, trade_price)
            signal["net_cost"]          = dollar_allocation + signal["total_fee"]
            signal["trade_price"]       = trade_price      # FIX-E
            signal["net_edge"]          = fresh_edge        # FIX-E
            signal["raw_edge"]          = (
                fresh_buy - (kalshi_taker_fee(1, trade_price))
                if direction == "BUY YES"
                else fresh_sell - (kalshi_taker_fee(1, trade_price))
            )                                               # FIX-E (approximate raw)
            signal["yes_bid"]           = fresh_bid        # FIX-E
            signal["yes_ask"]           = fresh_ask        # FIX-E

            log(f"  RECHECK: signal_age={signal_age:.1f}s  "
                f"bid={fresh_bid:.4f} ask={fresh_ask:.4f}  "
                f"edge → {fresh_edge:+.2%}  "
                f"resized to {n_contracts} contracts @ {trade_price:.4f}")
        else:
            log(f"  RECHECK: skipped (signal age={signal_age:.1f}s — still fresh)")

        # ── H. Balance check (AFTER recheck so net_cost is final) ────────────
        # FIX-D: was above the recheck block in the original, meaning the check
        # used the pre-recheck net_cost. If the ask moved up during recheck,
        # the bot could submit an order it couldn't afford.
        real_balance = fetch_kalshi_balance()
        log(f"  BALANCE CHECK: real=${real_balance:.2f}  net_cost=${signal['net_cost']:.2f}  "
            f"n_contracts={signal['n_contracts']}  trade_price={signal['trade_price']:.4f}  "
            f"direction={signal['decision']}")
        if real_balance < signal["net_cost"]:
            log(f"  Skipping — real balance ${real_balance:.2f} < net cost ${signal['net_cost']:.2f}")
            sleep_until_next_minute()
            continue

        # ── I. Place order ────────────────────────────────────────────────────
        order_resp = place_order(
            ticker        = signal["ticker"],
            action        = action,
            n_contracts   = n_contracts,
            price_dollars = trade_price,
            dry_run       = dry_run,
        )

        if order_resp is None:
            log("  Order failed or zero fill — skipping position record.")
            sleep_until_next_minute()
            continue

        order_id   = order_resp.get("order_id", "unknown")
        fill_count = int(float(order_resp.get("fill_count", n_contracts)))
        raw_fill   = order_resp.get("average_fill_price") or order_resp.get("price") or trade_price
        fill_price = float(raw_fill)
        if fill_price > 1.0:
            fill_price /= 100.0

        if direction == "BUY YES":
            actual_allocation = fill_count * fill_price
        else:
            actual_allocation = fill_count * (1.0 - fill_price)

        actual_fee = signal["total_fee"] * (fill_count / n_contracts) if n_contracts > 0 else 0

        position = {
            "trade_id":          f"T{trade_id_counter:04d}",
            "entered_at":        now.isoformat(),
            "ticker":            signal["ticker"],
            "strike":            signal["strike"],
            "close_time":        signal["close_time"].isoformat(),
            "direction":         direction,
            "n_contracts":       fill_count,
            "trade_price":       fill_price,
            "dollar_allocation": actual_allocation,
            "total_fee":         actual_fee,
            "net_cost":          actual_allocation + actual_fee,
            "model_prob":        signal["model_prob"],
            "prob_low":          signal["prob_low"],
            "prob_high":         signal["prob_high"],
            "raw_edge":          signal["raw_edge"],    # FIX-E: now always current
            "net_edge":          signal["net_edge"],    # FIX-E: now always current
            "origin_price":      signal["origin_price"],
            "kalshi_order_id":   order_id,
            "fill_price":        fill_price,
            "fill_count":        fill_count,
        }

        state["available_balance"] -= position["net_cost"]
        state["open_position"]      = position
        # FIX-C: persist the incremented counter so restarts don't reuse IDs
        trade_id_counter += 1
        state["next_trade_id"] = trade_id_counter
        save_state(state)

        log(f"\n  → ORDER PLACED [{mode}]: {direction}  "
            f"{fill_count} contracts @ {fill_price:.4f}  "
            f"[{signal['ticker']}]  order_id={order_id}")

        tg(
            f"📈 <b>Position opened [{mode}]</b>\n"
            f"Ticker: {signal['ticker']}\n"
            f"Direction: <b>{direction}</b>\n"
            f"Strike: ${signal['strike']:,.2f}  |  BTC: ${signal['origin_price']:,.2f}\n"
            f"Model P(YES): {signal['model_prob']:.1%}  "
            f"[{signal['prob_low']:.1%}, {signal['prob_high']:.1%}]\n"
            f"Fill: {fill_count} contracts @ {fill_price:.4f}\n"
            f"Net edge: {signal['net_edge']:+.1%}\n"   # FIX-E: always post-recheck value
            f"Order ID: {order_id}\n"
            f"Closes: {signal['close_time'].strftime('%H:%M UTC')}"
        )

        sleep_until_next_minute()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="KXBTC15M live trader")
    parser.add_argument("--reset",   action="store_true",
                        help="Wipe state and re-sync balance from Kalshi.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate signals but do not place real orders.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.reset:
        state = reset_state()
    else:
        state = load_state()
        log(f"Resuming. Portfolio: ${state['portfolio_value']:,.2f}  "
            f"Trades: {state['trade_count']}")

    run(state, dry_run=args.dry_run)


if __name__ == "__main__":
    main()