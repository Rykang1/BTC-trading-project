"""
refit_calibration.py

Weekly calibration refit + live drift monitor. Run from cron; it only
deploys new parameters when they are demonstrably better.

Why it doesn't fit on just the last week:
    One week ≈ 670 markets ≈ 7k rows, highly correlated within each market and
    split across 5 vol regimes — too little to fit 15 parameters stably. So:
        train   = trailing --train-days (default 60) ending --holdout-days ago
        holdout = the most recent --holdout-days (default 7), unseen by the fit
    The candidate and the currently deployed parameters are both scored on
    that holdout week. That answers "is the model still calibrated on recent
    data, and would the refit have done better?"

Promotion gates (all must pass for --auto-promote):
    1. candidate holdout log-loss beats current by ≥ --min-improvement
    2. no bucket's vol scale moved by more than --max-scale-jump (default 25%)
       — a big jump more likely means a data problem than a regime change,
       so it's flagged for manual review instead of auto-deployed
    3. no bucket fell back to global params for lack of samples

Also reports how the live bot's own predictions did over the holdout window,
from live_results/live_trades.csv (per vol bucket when the column exists).
Note that live trades are selected by the edge filter, so their Brier score
is not a clean calibration measure — watch it for trend, not absolute level.

Cron (Mondays 06:00 UTC):
    0 6 * * 1 cd /path/to/project && /path/to/venv/bin/python refit_calibration.py --auto-promote >> live_results/refit.log 2>&1

Usage:
    python refit_calibration.py                 # report only; writes candidate + report
    python refit_calibration.py --auto-promote  # deploy if all gates pass
    python refit_calibration.py --promote       # deploy the new candidate regardless (manual override)
    python refit_calibration.py --rollback      # restore the most recent backup
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT.parent / ".env")

from calibration import (  # noqa: E402
    CANDIDATE_FILE, HISTORY_DIR, deploy_calibration, print_report,
    run_calibration, write_json_atomic,
)
from edge import CALIBRATION_FILE, VOL_BUCKET_LABELS  # noqa: E402

TRADES_CSV = ROOT / "live_results" / "live_trades.csv"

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


# ── Live drift report ─────────────────────────────────────────────────────────

def live_drift_report(since: datetime) -> dict:
    """Settled live trades since `since`: Brier, mean predicted vs realized, P&L."""
    if not TRADES_CSV.exists():
        return {"n": 0, "note": "no live trades CSV"}

    rows = []
    with open(TRADES_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("direction") in ("PASS", "") or not r.get("settled_at"):
                continue
            try:
                settled = datetime.fromisoformat(r["settled_at"])
                if settled.tzinfo is None:
                    settled = settled.replace(tzinfo=timezone.utc)
                if settled < since:
                    continue
                rows.append({"p": float(r["model_prob"]), "y": float(r["settled_yes"]),
                             "pnl": float(r["pnl"]), "bucket": r.get("vol_bucket") or "unknown",
                             "manual": r.get("settlement_source") == "manual"})
            except (ValueError, KeyError, TypeError):
                continue

    def _summ(rs: list[dict]) -> dict:
        n = len(rs)
        if n == 0:
            return {"n": 0}
        return {
            "n":         n,
            "brier":     round(sum((r["p"] - r["y"]) ** 2 for r in rs) / n, 4),
            "mean_pred": round(sum(r["p"] for r in rs) / n, 4),
            "realized":  round(sum(r["y"] for r in rs) / n, 4),
            "pnl":       round(sum(r["pnl"] for r in rs), 2),
            "win_rate":  round(sum(r["pnl"] > 0 for r in rs) / n, 4),
        }

    report = _summ(rows)
    report["manual_settlements"] = sum(r["manual"] for r in rows)
    report["by_bucket"] = {b: _summ([r for r in rows if r["bucket"] == b])
                           for b in VOL_BUCKET_LABELS + ["unknown"]
                           if any(r["bucket"] == b for r in rows)}
    return report


def print_drift(report: dict, days: int) -> None:
    print(f"\n── Live trades, last {days} days (selection-biased; watch the trend) ──")
    if report.get("n", 0) == 0:
        print(f"  none ({report.get('note', 'no settled trades in window')})")
        return
    print(f"  n={report['n']}  brier={report['brier']:.4f}  mean_pred={report['mean_pred']:.3f}  "
          f"realized={report['realized']:.3f}  win_rate={report['win_rate']:.1%}  "
          f"pnl=${report['pnl']:+.2f}  manual={report['manual_settlements']}")
    for b, s in report["by_bucket"].items():
        if s["n"]:
            print(f"    {b:<9} n={s['n']:>4}  brier={s['brier']:.4f}  pred={s['mean_pred']:.3f}  "
                  f"real={s['realized']:.3f}  pnl=${s['pnl']:+.2f}")


# ── Gates ─────────────────────────────────────────────────────────────────────

def evaluate_gates(result: dict, min_improvement: float, max_scale_jump: float) -> dict:
    cand, cur = result["candidate"], result["current"]
    gain = result["current_score"]["log_loss"] - result["candidate_score"]["log_loss"]

    jumps = {b: cand["vol_scale_by_bucket"][b] / cur["vol_scale_by_bucket"][b] - 1.0
             for b in VOL_BUCKET_LABELS}
    worst_bucket = max(jumps, key=lambda b: abs(jumps[b]))

    gates = {
        "improvement":    {"pass": gain >= min_improvement,
                           "detail": f"holdout log-loss gain {gain:+.5f} (need ≥ {min_improvement})"},
        "scale_jump":     {"pass": abs(jumps[worst_bucket]) <= max_scale_jump,
                           "detail": f"largest scale change {jumps[worst_bucket]:+.1%} "
                                     f"in '{worst_bucket}' (limit ±{max_scale_jump:.0%})"},
        "bucket_samples": {"pass": not cand.get("fallback_buckets"),
                           "detail": ("all buckets fitted" if not cand.get("fallback_buckets")
                                      else f"fell back to global: {cand['fallback_buckets']}")},
    }
    return {"gates": gates, "all_pass": all(g["pass"] for g in gates.values()),
            "log_loss_gain": gain, "scale_jumps": jumps}


# ── Rollback ──────────────────────────────────────────────────────────────────

def rollback() -> None:
    backups = sorted(HISTORY_DIR.glob("calibration_params_*.json"))
    if not backups:
        print("No backups found — nothing to roll back to.")
        return
    latest = backups[-1]
    tmp = CALIBRATION_FILE.with_suffix(".json.tmp")
    shutil.copy2(latest, tmp)
    os.replace(tmp, CALIBRATION_FILE)
    latest.unlink()   # consume it, so a second --rollback goes one step further back
    print(f"Rolled back: {CALIBRATION_FILE.name} ← {latest.name}")
    tg(f"↩️ <b>Calibration rolled back</b> to {latest.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Weekly calibration refit for edge.py")
    ap.add_argument("--train-days", type=int, default=60)
    ap.add_argument("--holdout-days", type=int, default=7)
    ap.add_argument("--labels", choices=["kalshi", "synthetic"], default="kalshi")
    ap.add_argument("--min-improvement", type=float, default=0.0005)
    ap.add_argument("--max-scale-jump", type=float, default=0.25)
    ap.add_argument("--bars-csv", type=str)
    ap.add_argument("--end", type=str, help="YYYY-MM-DD (UTC) to simulate a past run; default now")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--auto-promote", action="store_true")
    grp.add_argument("--promote", action="store_true")
    grp.add_argument("--rollback", action="store_true")
    args = ap.parse_args()

    if args.rollback:
        rollback()
        return

    now = (datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
           if args.end else datetime.now(timezone.utc))
    holdout_start = now - timedelta(days=args.holdout_days)
    train_start   = holdout_start - timedelta(days=args.train_days)

    drift = live_drift_report(holdout_start)
    print_drift(drift, args.holdout_days)

    try:
        result = run_calibration(train_start, now, labels=args.labels,
                                 test_start=holdout_start, bars_csv=args.bars_csv)
    except Exception as e:
        msg = f"Refit failed: {type(e).__name__}: {e}"
        print(msg)
        tg(f"⚠️ <b>Calibration refit failed</b>\n{msg[:300]}")
        sys.exit(1)

    print_report(result)
    decision = evaluate_gates(result, args.min_improvement, args.max_scale_jump)

    print("\n── Promotion gates ───────────────────────────────────────")
    for name, g in decision["gates"].items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] {name:<15} {g['detail']}")

    write_json_atomic(CANDIDATE_FILE, result["candidate"])

    promoted = False
    if args.promote or (args.auto_promote and decision["all_pass"]):
        backup   = deploy_calibration(result["candidate"])
        promoted = True
        print(f"\nPROMOTED '{result['candidate']['version']}' → {CALIBRATION_FILE.name}"
              f"{f'  (backup: {backup.name})' if backup else ''}")
        print("live_trading.py will hot-reload it on its next signal.")
    elif args.auto_promote:
        print("\nNot promoted — one or more gates failed. Review the candidate and run "
              "with --promote to deploy manually.")
    else:
        print("\nReport only. Use --auto-promote (gated) or --promote (manual).")

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    report_path = HISTORY_DIR / f"refit_report_{now:%Y%m%dT%H%M%SZ}.json"
    write_json_atomic(report_path, {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "train_start": train_start.isoformat(), "holdout_start": holdout_start.isoformat(),
        "end": now.isoformat(), "promoted": promoted,
        "candidate_version": result["candidate"]["version"],
        "current_version": result["current"]["version"],
        "candidate_score": result["candidate_score"], "current_score": result["current_score"],
        "gates": decision["gates"], "scale_jumps": decision["scale_jumps"],
        "reliability": result["reliability"], "live_drift": drift,
    })
    print(f"Report saved to {report_path.relative_to(ROOT)}")

    cs, cu = result["candidate_score"], result["current_score"]
    gate_lines = "\n".join(f"{'✅' if g['pass'] else '❌'} {n}: {g['detail']}"
                           for n, g in decision["gates"].items())
    live_line = (f"Live {args.holdout_days}d: n={drift['n']} brier={drift['brier']:.4f} "
                 f"pnl=${drift['pnl']:+.2f}" if drift.get("n") else
                 f"Live {args.holdout_days}d: no settled trades")
    tg(
        f"🧪 <b>Weekly calibration refit</b>\n"
        f"Holdout log-loss: current {cu['log_loss']:.5f} → candidate {cs['log_loss']:.5f}\n"
        f"Holdout ECE: {cu['ece']:.4f} → {cs['ece']:.4f}\n"
        f"{gate_lines}\n{live_line}\n"
        f"<b>{'PROMOTED ' + result['candidate']['version'] if promoted else 'Not promoted'}</b>"
    )


if __name__ == "__main__":
    main()