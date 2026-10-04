"""
refit_calibration.py

Scheduled refit + promotion gate + live-model monitor for the KXBTC15M model.
Run it from cron, or let it loop on its own (--every-days); it only deploys parameters
that pass every gate, and live_trading.py hot-reloads them on its next signal.

Each run
    1. Fits on the trailing --train-days that end --holdout-days ago and scores on the most
       recent --holdout-days, which the fit never saw — against the deployed parameters and
       against Kalshi's own prices.
    2. Gates (all must pass for --auto-promote):
         vs_current   holdout log-loss not worse than the deployed params by > --max-degradation
                      (skipped only if the deployed params were fitted on part of this holdout)
         ece          holdout calibration error ≤ --max-ece
         scale_jump   vol scale moved ≤ --max-scale-jump (a big jump usually means bad data)
         sanity       parameters in plausible ranges
         consistency  samples replayed through the live code path give identical probabilities
    3. On promotion the parameters refit on all data (incl. the holdout) are deployed
       atomically, with the previous file backed up to calibration_history/.
    4. Live monitor: scores every prediction the live/paper bot logged (live_signals.csv /
       paper_signals.csv — all decisions, not just trades, so no selection bias) against the
       settled outcomes, and compares with what the deployed model scored on the same period.
       A gap means live inputs differ from calibration inputs — check the data feeds.

Usage
    python refit_calibration.py                          # report only
    python refit_calibration.py --auto-promote           # deploy if gates pass (cron this)
    python refit_calibration.py --auto-promote --every-days 7    # run forever, weekly
    python refit_calibration.py --promote                # deploy regardless (manual override)
    python refit_calibration.py --rollback               # restore the previous parameters
    python refit_calibration.py --status                 # what is deployed, how old, how good

Cron (Mondays 06:00 UTC):
    0 6 * * 1 cd /path/to/project && /path/to/venv/bin/python refit_calibration.py --auto-promote >> live_results/refit.log 2>&1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT.parent / ".env")
load_dotenv(ROOT / ".env")

import edge  # noqa: E402
from calibration import (  # noqa: E402
    CANDIDATE_FILE, DEFAULT_GATES, HISTORY_DIR, deploy_calibration, evaluate_gates,
    log_loss, print_report, reliability, run_calibration, write_json_atomic,
)
from edge import CALIBRATION_FILE, VOL_BUCKET_LABELS, parse_time, validate_calibration  # noqa: E402

RESULTS_DIR = ROOT / "live_results"
TRADES_CSVS = [RESULTS_DIR / "live_trades.csv", RESULTS_DIR / "paper_trades.csv"]
SIGNAL_CSVS = [RESULTS_DIR / "live_signals.csv", RESULTS_DIR / "paper_signals.csv"]
LOCK_FILE   = ROOT / ".refit.lock"
LOCK_MAX_AGE_HOURS = 6

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def tg(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                      json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
                      timeout=10)
    except Exception:
        pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _f(v) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


# ── Lock (prevents overlapping runs from cron + loop) ─────────────────────────

def acquire_lock() -> bool:
    if LOCK_FILE.exists() and time.time() - LOCK_FILE.stat().st_mtime > LOCK_MAX_AGE_HOURS * 3600:
        LOCK_FILE.unlink(missing_ok=True)        # stale lock from a crashed run
    try:
        fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(f"{os.getpid()} {_utcnow().isoformat()}\n")
    return True


def release_lock() -> None:
    LOCK_FILE.unlink(missing_ok=True)


# ── Live monitors ─────────────────────────────────────────────────────────────

def live_signal_monitor(markets: pd.DataFrame, since: datetime, until: datetime) -> dict:
    """Score every logged live/paper prediction in [since, until) against settled results."""
    outcome = dict(zip(markets["ticker"], markets["yes"].astype(int)))
    out: dict = {}
    for path in SIGNAL_CSVS:
        if not path.exists():
            continue
        rows = []
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                t = r.get("ticker") or ""
                if t not in outcome:
                    continue
                ts = parse_time(r.get("ts"))
                if ts is None or not (since <= ts < until):
                    continue
                p = _f(r.get("prob")) if _f(r.get("prob")) is not None else _f(r.get("model_prob"))
                if p is None:
                    continue
                rows.append((t, min(max(p, 1e-6), 1 - 1e-6), _f(r.get("market_mid")), outcome[t]))
        if not rows:
            continue
        p = np.array([r[1] for r in rows])
        y = np.array([r[3] for r in rows], dtype=float)
        mid = np.array([r[2] if r[2] is not None else np.nan for r in rows])
        ece, _ = reliability(y, p)
        rep = {"n": len(rows), "markets": len({r[0] for r in rows}),
               "log_loss": round(log_loss(y, p), 5), "ece": round(ece, 4),
               "mean_pred": round(float(p.mean()), 4), "realized": round(float(y.mean()), 4)}
        m = np.isfinite(mid)
        if m.sum() >= 50:
            rep["kalshi_mid_log_loss"] = round(log_loss(y[m], np.clip(mid[m], 0.01, 0.99)), 5)
            rep["model_log_loss_same_rows"] = round(log_loss(y[m], p[m]), 5)
        out[path.stem] = rep
    return out


def live_trade_report(since: datetime) -> dict:
    """Settled live/paper trades since `since` (selection-biased: watch the trend)."""
    out = {}
    for path in TRADES_CSVS:
        if not path.exists():
            continue
        rows = []
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("direction") in ("PASS", "", None) or not r.get("settled_at"):
                    continue
                t = parse_time(r.get("settled_at"))
                pnl, n = _f(r.get("pnl")), _f(r.get("n_contracts"))
                p = _f(r.get("prob")) if _f(r.get("prob")) is not None else _f(r.get("model_prob"))
                y = _f(r.get("settled_yes"))
                if t is None or t < since or pnl is None or p is None or y is None:
                    continue
                rows.append({"pnl": pnl, "n": n or 0.0, "p": p, "y": y,
                             "edge": _f(r.get("net_edge")),
                             "manual": r.get("settlement_source") == "manual"})
        if not rows:
            continue
        pnl = np.array([r["pnl"] for r in rows])
        contracts = np.array([max(r["n"], 1.0) for r in rows])
        edges = [r["edge"] for r in rows if r["edge"] is not None]
        out[path.stem] = {
            "n": len(rows), "pnl": round(float(pnl.sum()), 2),
            "win_rate": round(float((pnl > 0).mean()), 4),
            "pnl_per_contract": round(float(pnl.sum() / contracts.sum()), 4),
            "mean_predicted_edge": round(float(np.mean(edges)), 4) if edges else None,
            "brier": round(float(np.mean([(r["p"] - r["y"]) ** 2 for r in rows])), 4),
            "manual_settlements": int(sum(r["manual"] for r in rows)),
        }
    return out


# ── Status / rollback ─────────────────────────────────────────────────────────

def show_status() -> None:
    p = edge.load_calibration(force=True)
    age = edge.calibration_age_days(p)
    print(f"Deployed: {p['version']}  fitted={p['fitted']}  "
          f"age={'n/a' if age is None else f'{age:.1f} days'}  from={p.get('deployed_from', '-')}")
    block = edge.calibration_block_reason(p)
    print(f"Live trading: {'BLOCKED — ' + block if block else 'allowed'}")
    hm = p.get("holdout_metrics") or {}
    if hm.get("candidate"):
        c = hm["candidate"]
        print(f"Holdout: log_loss={c['log_loss']}  brier={c['brier']}  ece={c['ece']}  n={c['n']}")
    mk = (hm.get("market") or {})
    if mk.get("market_mid"):
        print(f"Kalshi mid on the same rows: log_loss={mk['market_mid']['log_loss']}  "
              f"(model {mk['model_same_rows']['log_loss']})")
    lk = p["link"]
    print(f"link: scale={lk['scale']:.4f} ρ={lk['rho']:+.3f} β={lk['beta'] * 1e4:+.2f}bp "
          f"σ_b={lk['noise_sd'] * 1e4:.2f}bp γ={lk['gamma']:+.3f} ν={lk['nu']:.1f}  "
          f"season={p.get('season_mode', 'et_profile')}  blend={'on' if p['market_blend']['enabled'] else 'off'}")
    backups = sorted(HISTORY_DIR.glob("calibration_params_*.json"))
    print(f"Backups available for --rollback: {len(backups)}")


def rollback() -> None:
    backups = sorted(HISTORY_DIR.glob("calibration_params_*.json"))
    if not backups:
        print("No backups found — nothing to roll back to.")
        return
    latest = backups[-1]
    try:
        params = validate_calibration(json.loads(latest.read_text()))
    except Exception as e:
        print(f"Backup {latest.name} is not usable with this model version ({e}).")
        return
    tmp = CALIBRATION_FILE.with_suffix(".json.tmp")
    shutil.copy2(latest, tmp)
    os.replace(tmp, CALIBRATION_FILE)
    latest.unlink()     # consume it, so a second --rollback goes one step further back
    print(f"Rolled back: {CALIBRATION_FILE.name} ← {latest.name} ('{params['version']}')")
    tg(f"↩️ <b>Calibration rolled back</b> to {params['version']}")


# ── One refit ─────────────────────────────────────────────────────────────────

def run_once(args) -> bool:
    end = (datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc) if args.end
           else _utcnow().replace(second=0, microsecond=0))
    holdout_start = end - timedelta(days=args.holdout_days)
    start = holdout_start - timedelta(days=args.train_days)

    try:
        result = run_calibration(start, end, labels=args.labels, holdout_days=args.holdout_days,
                                 bars_csv=args.bars_csv, markets_csv=args.markets_csv,
                                 quotes_csv=args.quotes_csv, use_quotes=not args.no_quotes,
                                 use_blend=not args.no_market_blend,
                                 final_refit=not args.no_final_refit,
                                 refresh_cache=args.refresh_cache)
    except Exception as e:
        msg = f"Refit failed: {type(e).__name__}: {e}"
        print(msg)
        traceback.print_exc()
        tg(f"⚠️ <b>Calibration refit failed</b>\n{msg[:300]}")
        return False

    print_report(result)
    decision = evaluate_gates(result, args.max_degradation, args.max_ece, args.max_scale_jump)
    print("\n── Promotion gates ───────────────────────────────────────────────────")
    for name, g in decision["gates"].items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] {name:<12} {g['detail']}")

    write_json_atomic(CANDIDATE_FILE, result["candidate"])

    live = live_signal_monitor(result["markets"], holdout_start, end)
    trades = live_trade_report(holdout_start)
    print("\n── Live model monitor (every logged decision, holdout period) ────────")
    if not live:
        print("  no logged live/paper predictions in this period")
    cur = result.get("current_score")
    warnings = []
    for name, rep in live.items():
        print(f"  {name}: {rep}")
        if cur and rep["n"] >= 300 and rep["log_loss"] > cur["log_loss"] + 0.02:
            warnings.append(f"{name} log-loss {rep['log_loss']:.4f} is well above the deployed "
                            f"model's replay ({cur['log_loss']:.4f}) — live inputs differ from "
                            f"calibration inputs; check the price feeds")
    print("\n── Settled trades (selection-biased; watch the trend) ────────────────")
    if not trades:
        print("  none in this period")
    for name, rep in trades.items():
        print(f"  {name}: {rep}")
    for w in warnings:
        print(f"  WARNING: {w}")

    promoted, backup = False, None
    if args.promote or (args.auto_promote and decision["all_pass"]):
        backup = deploy_calibration(result["candidate"])
        promoted = True
        print(f"\nPROMOTED '{result['candidate']['version']}' → {CALIBRATION_FILE.name}"
              f"{f'  (backup: {backup.name})' if backup else ''}")
        print("live_trading.py will hot-reload it on its next signal.")
    elif args.auto_promote:
        print("\nNot promoted — a gate failed. Review calibration_candidate.json and run "
              "with --promote to deploy manually.")
    else:
        print("\nReport only. Use --auto-promote (gated) or --promote (manual).")

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    report_path = HISTORY_DIR / f"refit_report_{end:%Y%m%dT%H%M%SZ}.json"
    write_json_atomic(report_path, {
        "run_at": _utcnow().isoformat(), "train_start": start.isoformat(),
        "holdout_start": holdout_start.isoformat(), "end": end.isoformat(),
        "promoted": promoted, "candidate_version": result["candidate"]["version"],
        "current_version": result["current"]["version"],
        "candidate_score": result["candidate_score"], "candidate_score_all": result["candidate_score_all"],
        "current_score": result["current_score"], "market": result["market"],
        "gates": decision["gates"], "backtest": result["backtest"], "basis": result["basis"],
        "by_minute": result["by_minute"], "by_regime": result["by_regime"],
        "reliability": result["reliability"], "live_signals": live, "live_trades": trades,
        "warnings": warnings, "link": result["candidate"]["link"],
    })
    print(f"Report saved to {report_path.relative_to(ROOT)}")

    cs, cu = result["candidate_score_all"], result["current_score"]
    mk = result.get("market") or {}
    gate_lines = "\n".join(f"{'✅' if g['pass'] else '❌'} {n}: {g['detail']}"
                           for n, g in decision["gates"].items())
    mkt_line = (f"\nKalshi mid ll {mk['market_mid']['log_loss']:.5f} vs model "
                f"{mk['model_same_rows']['log_loss']:.5f}" if mk.get("market_mid") else "")
    bt = result.get("backtest") or {}
    bt_line = (f"\nBacktest: {bt.get('n_trades', 0)} trades, "
               f"{bt.get('mean_pnl_per_contract', 0) or 0:+.4f}/contract, t={bt.get('t_stat')}"
               if bt else "")
    tg(f"🧪 <b>Calibration refit</b>\n"
       f"Holdout log-loss: current {cu['log_loss'] if cu else 'n/a'} → candidate {cs['log_loss']:.5f}"
       f"  (ECE {cs['ece']:.4f}){mkt_line}{bt_line}\n{gate_lines}\n"
       + "".join(f"⚠️ {w}\n" for w in warnings)
       + f"<b>{'PROMOTED ' + result['candidate']['version'] if promoted else 'Not promoted'}</b>")
    return True


def run_guarded(args) -> bool:
    if not acquire_lock():
        print(f"Another refit is running ({LOCK_FILE.name} exists) — skipping this run.")
        return False
    try:
        return run_once(args)
    finally:
        release_lock()


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheduled calibration refit for edge.py")
    ap.add_argument("--train-days", type=float, default=60)
    ap.add_argument("--holdout-days", type=float, default=7)
    ap.add_argument("--labels", choices=["kalshi", "synthetic"], default="kalshi")
    ap.add_argument("--max-degradation", type=float, default=DEFAULT_GATES["max_degradation"])
    ap.add_argument("--max-ece", type=float, default=DEFAULT_GATES["max_ece"])
    ap.add_argument("--max-scale-jump", type=float, default=DEFAULT_GATES["max_scale_jump"])
    ap.add_argument("--bars-csv", type=str)
    ap.add_argument("--markets-csv", type=str)
    ap.add_argument("--quotes-csv", type=str)
    ap.add_argument("--no-quotes", action="store_true")
    ap.add_argument("--no-market-blend", action="store_true")
    ap.add_argument("--no-final-refit", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--end", type=str, help="YYYY-MM-DD (UTC) to simulate a past run; default now")
    ap.add_argument("--every-days", type=float, help="keep running, refitting every N days")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--auto-promote", action="store_true")
    grp.add_argument("--promote", action="store_true")
    grp.add_argument("--rollback", action="store_true")
    grp.add_argument("--status", action="store_true")
    args = ap.parse_args()

    if args.rollback:
        rollback()
        return
    if args.status:
        show_status()
        return
    if not args.every_days:
        sys.exit(0 if run_guarded(args) else 1)

    interval = timedelta(days=args.every_days)
    print(f"Refit loop: every {args.every_days} day(s). Ctrl-C to stop.")
    while True:
        started = _utcnow()
        try:
            run_guarded(args)
        except Exception as e:           # never let the loop die
            traceback.print_exc()
            tg(f"⚠️ <b>Refit loop error</b>\n{type(e).__name__}: {str(e)[:300]}")
        nxt = started + interval
        print(f"Next refit at {nxt:%Y-%m-%d %H:%M} UTC")
        while _utcnow() < nxt:
            time.sleep(min(600.0, max(1.0, (nxt - _utcnow()).total_seconds())))


if __name__ == "__main__":
    main()