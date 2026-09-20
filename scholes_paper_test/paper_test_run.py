"""
paper_test/paper_test_run.py

Paper trading engine for KXBTC15M using the 15-minute NGBoost model.

- Starts with $1,000
- Runs from market open until 10 minutes before close, every 1-min candle
- Calls get_signal() from paper_test_edge.py
- Settles open positions when the market closes
- Tracks every trade and P&L in paper_test/results/paper_trades.csv
- Prints a running summary after each cycle

Usage:
    python paper_test/paper_test_run.py
    python paper_test/paper_test_run.py --reset
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_test_edge import get_signal, parse_time, kalshi_get

# ── Paths ─────────────────────────────────────────────────────────────────────

PAPER_TEST_DIR = Path(__file__).resolve().parent
RESULTS_DIR    = PAPER_TEST_DIR / "v2_results"
TRADES_CSV     = RESULTS_DIR / "paper_trades.csv"
STATE_FILE     = RESULTS_DIR / "state.json"

# ── Config ────────────────────────────────────────────────────────────────────

STARTING_BALANCE  = 1_000.00
CONTRACT_VALUE    = 1.00
RUN_DELAY_SECONDS = 75


# ── CSV columns ───────────────────────────────────────────────────────────────

TRADE_COLUMNS = [
    "trade_id",
    "entered_at",
    "settled_at",
    "ticker",
    "strike",
    "direction",
    "n_contracts",
    "trade_price",
    "dollar_allocation",
    "total_fee",
    "net_cost",
    "model_prob",
    "prob_low",
    "prob_high",
    "raw_edge",
    "net_edge",
    "origin_price",
    "settlement_price",
    "settled_yes",
    "pnl",
    "portfolio_before",
    "portfolio_after",
    "pass_reason",
]


# ── State management ──────────────────────────────────────────────────────────

def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {
        "portfolio_value":   STARTING_BALANCE,
        "available_balance": STARTING_BALANCE,
        "trade_count":       0,
        "win_count":         0,
        "loss_count":        0,
        "total_pnl":         0.0,
        "open_position":     None,
    }


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def reset_state() -> dict:
    state = {
        "portfolio_value":   STARTING_BALANCE,
        "available_balance": STARTING_BALANCE,
        "trade_count":       0,
        "win_count":         0,
        "loss_count":        0,
        "total_pnl":         0.0,
        "open_position":     None,
    }
    save_state(state)
    if TRADES_CSV.exists():
        TRADES_CSV.unlink()
    print("State reset. Starting fresh with $1,000.")
    return state


# ── CSV logging ───────────────────────────────────────────────────────────────

def ensure_csv() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not TRADES_CSV.exists():
        with open(TRADES_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=TRADE_COLUMNS).writeheader()


def log_row(row: dict) -> None:
    ensure_csv()
    with open(TRADES_CSV, "a", newline="") as f:
        writer   = csv.DictWriter(f, fieldnames=TRADE_COLUMNS)
        full_row = {col: row.get(col, "") for col in TRADE_COLUMNS}
        writer.writerow(full_row)


# ── Settlement ────────────────────────────────────────────────────────────────

def fetch_settlement_price(ticker: str) -> float | None:
    try:
        data   = kalshi_get(f"/markets/{ticker}")
        market = data.get("market", data)

        result = market.get("result", "")
        if result not in ("yes", "no"):
            return None

        settlement_value = (
            market.get("settlement_value")
            or market.get("final_settlement_value")
        )
        if settlement_value is not None:
            return float(settlement_value)

        return -1.0  # settled but no exact price available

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

    ticker     = pos["ticker"]
    settlement = fetch_settlement_price(ticker)

    if settlement is None:
        return None

    direction   = pos["direction"]
    n_contracts = pos["n_contracts"]
    trade_price = pos["trade_price"]
    strike      = pos["strike"]
    total_fee   = pos["total_fee"]
    dollar_in   = pos["dollar_allocation"]

    if settlement == -1.0:
        try:
            data    = kalshi_get(f"/markets/{ticker}")
            market  = data.get("market", data)
            result  = market.get("result", "")
            yes_won = result == "yes"
        except Exception:
            return None
    else:
        yes_won = settlement > strike

    if direction == "BUY YES":
        gross_pnl = (
            n_contracts * (CONTRACT_VALUE - trade_price) if yes_won
            else -n_contracts * trade_price
        )
    else:  # SELL YES
        gross_pnl = (
            n_contracts * trade_price if not yes_won
            else -n_contracts * (CONTRACT_VALUE - trade_price)
        )

    net_pnl          = gross_pnl - total_fee
    portfolio_before = state["portfolio_value"]
    portfolio_after  = portfolio_before + net_pnl

    state["portfolio_value"]   = portfolio_after
    state["available_balance"] = portfolio_after
    state["total_pnl"]        += net_pnl
    state["trade_count"]      += 1

    if net_pnl > 0:
        state["win_count"]  += 1
    else:
        state["loss_count"] += 1

    state["open_position"] = None

    return {
        "trade_id":          pos["trade_id"],
        "entered_at":        pos["entered_at"],
        "settled_at":        now.isoformat(),
        "ticker":            ticker,
        "strike":            strike,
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
        "pass_reason":       "",
    }


# ── Scheduling ────────────────────────────────────────────────────────────────

def current_market_window(now: datetime) -> tuple[datetime, datetime]:
    bucket        = (now.minute // 15) * 15
    boundary      = now.replace(minute=bucket, second=0, microsecond=0)
    next_boundary = boundary + timedelta(minutes=15)
    window_open   = boundary + timedelta(seconds=RUN_DELAY_SECONDS)
    window_close  = next_boundary - timedelta(minutes=1)
    return window_open, window_close


def next_window_open(now: datetime) -> datetime:
    _, window_close = current_market_window(now)
    if now >= window_close:
        bucket        = (now.minute // 15) * 15
        boundary      = now.replace(minute=bucket, second=0, microsecond=0)
        next_boundary = boundary + timedelta(minutes=15)
        return next_boundary + timedelta(seconds=RUN_DELAY_SECONDS)
    window_open, _ = current_market_window(now)
    return window_open


# ── Summary printer ───────────────────────────────────────────────────────────

def print_summary(state: dict, signal: dict, now: datetime) -> None:
    print()
    print("=" * 65)
    print(f"PAPER TRADE  —  {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print("=" * 65)

    decision = signal.get("decision", "PASS")

    if decision == "PASS":
        print(f"DECISION      : PASS")
        print(f"Reason        : {signal.get('reason', '')}")
        if "model_prob" in signal:
            print(f"Model P(YES)  : {signal['model_prob']:.2%}")
        if "prob_low" in signal:
            print(f"Uncertainty   : [{signal['prob_low']:.2%}, {signal['prob_high']:.2%}]")
        if "yes_bid" in signal:
            print(f"YES bid/ask   : {signal['yes_bid']:.2%} / {signal['yes_ask']:.2%}")
        if "net_buy" in signal:
            print(f"Net buy edge  : {signal['net_buy']:+.2%}")
            print(f"Net sell edge : {signal['net_sell']:+.2%}")
    else:
        print(f"DECISION      : {decision}")
        print(f"Ticker        : {signal['ticker']}")
        print(f"Strike        : ${signal['strike']:,.2f}")
        print(f"BTC now       : ${signal['origin_price']:,.2f}")
        print(f"Closes at     : {signal['close_time'].strftime('%H:%M UTC')}  "
              f"({signal['minutes_to_close']:.1f} min)")
        print()
        print(f"  Model P(YES)  : {signal['model_prob']:.2%}")
        print(f"  Uncertainty   : [{signal['prob_low']:.2%}, {signal['prob_high']:.2%}]")
        print(f"  Trade price   : {signal['trade_price']:.2%}  "
              f"({'below band' if signal['direction_key'] == 'buy' else 'above band'})")
        print(f"  Raw edge      : {signal['raw_edge']:+.2%}")
        print(f"  Net edge      : {signal['net_edge']:+.2%}")
        print()
        print(f"  Contracts     : {signal['n_contracts']:,}")
        print(f"  Allocation    : ${signal['dollar_allocation']:,.2f}")
        print(f"  Fees          : ${signal['total_fee']:.4f}")
        print(f"  Net cost      : ${signal['net_cost']:,.2f}")

    print()
    print("-" * 65)
    print(f"Portfolio     : ${state['portfolio_value']:,.2f}")
    print(f"Available     : ${state['available_balance']:,.2f}")
    print(f"Total P&L     : ${state['total_pnl']:+,.2f}")
    print(f"Trades        : {state['trade_count']}  "
          f"(W:{state['win_count']} / L:{state['loss_count']})")
    if state["trade_count"] > 0:
        win_rate = state["win_count"] / state["trade_count"] * 100
        print(f"Win rate      : {win_rate:.1f}%")
    if state.get("open_position"):
        pos = state["open_position"]
        print(f"Open position : {pos['direction']}  {pos['n_contracts']} contracts "
              f"@ {pos['trade_price']:.2%}  [{pos['ticker']}]")
    print("=" * 65)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(state: dict) -> None:
    print("=" * 65)
    print("PAPER TRADER STARTED  —  KXBTC15M  —  15-minute horizon")
    print(f"Starting balance : ${state['portfolio_value']:,.2f}")
    print(f"Results file     : {TRADES_CSV}")
    print("=" * 65)

    ensure_csv()
    trade_id_counter = state.get("trade_count", 0) + 1

    while True:
        now = datetime.now(timezone.utc)
        window_open, window_close = current_market_window(now)

        # ── Outside trading window ────────────────────────────────────────────
        if now < window_open or now >= window_close:
            wake_at = next_window_open(now)
            sleep   = max(0.0, (wake_at - now).total_seconds())
            print(f"\nOutside trading window. "
                  f"Next window opens: {wake_at.strftime('%H:%M:%S UTC')} "
                  f"(sleeping {sleep/60:.1f} min)")
            time.sleep(sleep)
            continue

        # ── Inside trading window ─────────────────────────────────────────────
        print(f"\n[{now.strftime('%H:%M:%S UTC')}] "
              f"Window {window_open.strftime('%H:%M')}–{window_close.strftime('%H:%M UTC')} "
              f"| {(window_close - now).seconds // 60} min remaining")

        # ── A. Try to settle any open position ────────────────────────────────
        settled_row = settle_position(state, now)
        if settled_row:
            log_row(settled_row)
            save_state(state)
            print(f"  ✓ Position settled: {settled_row['ticker']}  "
                  f"P&L = ${settled_row['pnl']:+.2f}  "
                  f"Portfolio = ${state['portfolio_value']:,.2f}")

        # ── B. Skip signal if already in a position ───────────────────────────
        if state["open_position"] is not None:
            pos = state["open_position"]
            print(f"  Holding: {pos['direction']} "
                  f"{pos['n_contracts']} contracts [{pos['ticker']}] — skipping signal.")
            next_candle = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
            time.sleep(max(1.0, (next_candle - datetime.now(timezone.utc)).total_seconds()))
            continue

        # ── C. Get signal ─────────────────────────────────────────────────────
        try:
            signal = get_signal(
                portfolio_value=state["portfolio_value"],
                available_balance=state["available_balance"],
            )
        except Exception as exc:
            print(f"  ERROR getting signal: {type(exc).__name__}: {exc}")
            next_candle = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
            time.sleep(max(1.0, (next_candle - datetime.now(timezone.utc)).total_seconds()))
            continue

        print_summary(state, signal, now)
        decision = signal.get("decision", "PASS")

        # ── D. Log PASS rows ──────────────────────────────────────────────────
        if decision == "PASS":
            log_row({
                "trade_id":         f"PASS-{now.strftime('%Y%m%d%H%M')}",
                "entered_at":       now.isoformat(),
                "settled_at":       "",
                "ticker":           signal.get("ticker", ""),
                "strike":           signal.get("strike", ""),
                "direction":        "PASS",
                "model_prob":       round(signal["model_prob"], 4) if "model_prob" in signal else "",
                "prob_low":         round(signal["prob_low"], 4) if "prob_low" in signal else "",
                "prob_high":        round(signal["prob_high"], 4) if "prob_high" in signal else "",
                "pass_reason":      signal.get("reason", ""),
                "portfolio_before": round(state["portfolio_value"], 2),
                "portfolio_after":  round(state["portfolio_value"], 2),
            })
            next_candle = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
            time.sleep(max(1.0, (next_candle - datetime.now(timezone.utc)).total_seconds()))
            continue

        # ── E. Open position ──────────────────────────────────────────────────
        position = {
            "trade_id":          f"T{trade_id_counter:04d}",
            "entered_at":        now.isoformat(),
            "ticker":            signal["ticker"],
            "strike":            signal["strike"],
            "close_time":        signal["close_time"].isoformat(),
            "direction":         signal["decision"],
            "n_contracts":       signal["n_contracts"],
            "trade_price":       signal["trade_price"],
            "dollar_allocation": signal["dollar_allocation"],
            "total_fee":         signal["total_fee"],
            "net_cost":          signal["net_cost"],
            "model_prob":        signal["model_prob"],
            "prob_low":          signal["prob_low"],
            "prob_high":         signal["prob_high"],
            "raw_edge":          signal["raw_edge"],
            "net_edge":          signal["net_edge"],
            "origin_price":      signal["origin_price"],
        }

        state["available_balance"] -= signal["net_cost"]
        state["open_position"]      = position
        save_state(state)
        trade_id_counter += 1

        print(f"\n  → Position opened: {signal['decision']}  "
              f"{signal['n_contracts']} contracts  "
              f"${signal['dollar_allocation']:,.2f}  [{signal['ticker']}]")

        next_candle = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
        time.sleep(max(1.0, (next_candle - datetime.now(timezone.utc)).total_seconds()))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="KXBTC15M paper trader")
    parser.add_argument(
        "--reset", action="store_true",
        help="Wipe all state and start fresh from $1,000.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.reset:
        state = reset_state()
    else:
        state = load_state()
        print(f"Resuming. Portfolio: ${state['portfolio_value']:,.2f}  "
              f"Trades: {state['trade_count']}")

    run(state)


if __name__ == "__main__":
    main()