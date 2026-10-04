"""
refit_calibration.py

Weekly calibration refit + live drift monitor.  Run from cron; it only
deploys new parameters when they are demonstrably better.

Why it doesn't fit on just the last week:
    One week ≈ 670 markets ≈ 7k rows, highly correlated within each market
    and split across 5 vol regimes — too little to fit 15 parameters stably.
    So:
        train   = trailing --train-days (default 60) ending --holdout-days ago
        holdout = the most recent --holdout-days (default 7), unseen by the fit
    The candidate and the currently deployed parameters are both scored on
    that holdout week on a per-market basis (one snapshot per market window,
    the minute-7 row).  This answers "is the model still calibrated on recent
    data, and would the refit have done better?" without the inflated n from
    within-market row correlation.

Promotion gates (all must pass for --auto-promote):
    1. candidate holdout log_loss (per-market) beats current by
       ≥ --min-improvement
    2. no bucket's primary param moved by more than --max-param-jump (25%).
       Gate is version-aware:
         v2.1 vs v2.1 → check mom_coef
         v2   vs v2   → check mom_coef
         any  vs v1   → check vol_scale (legacy)
         version change (e.g. v2→v2.1) → gate skipped
    3. no bucket fell back to global params for lack of samples

Bucket near-fallback warning:
    If any bucket has < 2× MIN_BUCKET_SAMPLES (1000 rows) it is flagged in
    the Telegram message even when the gate passes — a heads-up before it
    tips into fallback territory next week.

Also reports how the live bot's own predictions did over the holdout window,
from live_results/live_trades.csv.  Live trades are selected by the edge
filter so their Brier score is not a clean calibration measure — watch it for
trend, not absolute level.

Edge updates:
    Bucket edges are only persisted (via calibration.py's save_edges) when a
    candidate is actually deployed.  Report-only runs and failed gates leave
    the edges file unchanged.

Cron (Mondays 06:00 UTC):
    0 6 * * 1 cd /path/to/project && \\
      /path/to/venv/bin/python refit_calibration.py --auto-promote \\
      >> live_results/refit.log 2>&1

Usage:
    python refit_calibration.py                 # report only
    python refit_calibration.py --auto-promote  # deploy if all gates pass
    python refit_calibration.py --promote       # deploy regardless (manual)
    python refit_calibration.py --rollback      # restore most recent backup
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
    CANDIDATE_FILE, EDGES_FILE, HISTORY_DIR, MIN_BUCKET_SAMPLES,
    deploy_calibration, print_report, run_calibration, save_edges,
    write_json_atomic,
)
from edge import CALIBRATION_FILE, VOL_BUCKET_LABELS  # noqa: E402

TRADES_CSV = ROOT / "live_results" / "live_trades.csv"

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Bucket count below which we emit a near-fallback warning even if the gate
# passes.  Set to 2× MIN_BUCKET_SAMPLES so you get a week's warning.
NEAR_FALLBACK_THRESHOLD = MIN_BUCKET_SAMPLES * 2


def tg(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID,
                  "text": message,
                  "parse_mode": "HTML"},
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
                rows.append({
                    "p":      float(r["model_prob"]),
                    "y":      float(r["settled_yes"]),
                    "pnl":    float(r["pnl"]),
                    "bucket": r.get("vol_bucket") or "unknown",
                    "manual": r.get("settlement_source") == "manual",
                })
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
    report["by_bucket"] = {
        b: _summ([r for r in rows if r["bucket"] == b])
        for b in VOL_BUCKET_LABELS + ["unknown"]
        if any(r["bucket"] == b for r in rows)
    }
    return report


def print_drift(report: dict, days: int) -> None:
    print(f"\n── Live trades, last {days} days "
          f"(selection-biased; watch the trend) ──")
    if report.get("n", 0) == 0:
        print(f"  none ({report.get('note', 'no settled trades in window')})")
        return
    print(f"  n={report['n']}  brier={report['brier']:.4f}  "
          f"mean_pred={report['mean_pred']:.3f}  "
          f"realized={report['realized']:.3f}  "
          f"win_rate={report['win_rate']:.1%}  "
          f"pnl=${report['pnl']:+.2f}  "
          f"manual={report['manual_settlements']}")
    for b, s in report["by_bucket"].items():
        if s["n"]:
            print(f"    {b:<9} n={s['n']:>4}  brier={s['brier']:.4f}  "
                  f"pred={s['mean_pred']:.3f}  real={s['realized']:.3f}  "
                  f"pnl=${s['pnl']:+.2f}")


# ── Gates ─────────────────────────────────────────────────────────────────────

def evaluate_gates(result: dict,
                   min_improvement: float,
                   max_param_jump: float) -> dict:
    """
    Three promotion gates, all operating on per-market holdout scores.

    Gate 2 (param_jump) is version-aware:
      same version (v2.1/v2.1 or v2/v2):
          mom_coef is the primary fitted parameter — gate on that.
      legacy v1 vs v1:
          gate on vol_scale (original behaviour).
      version change (e.g. v2 → v2.1, v1 → v2):
          skip — params live on different scales.

    Near-fallback warning (not a gate):
      Any bucket with train count < NEAR_FALLBACK_THRESHOLD is flagged in
      the returned dict so it can be surfaced in Telegram.
    """
    cand, cur = result["candidate"], result["current"]

    # Gate 1: per-market log-loss improvement
    gain = (result["current_score"]["log_loss"]
            - result["candidate_score"]["log_loss"])

    # Gate 2: param stability
    cand_v = cand.get("params_version", "v1")
    cur_v  = cur.get("params_version",  "v1")

    if cand_v != cur_v:
        # Version upgrade — params not on the same scale
        jumps       = {b: 0.0 for b in VOL_BUCKET_LABELS}
        jump_pass   = True
        jump_detail = (f"skipped — version change {cur_v}→{cand_v}, "
                       f"params not directly comparable")

    elif cand_v in ("v2.1", "v2"):
        # Both v2.x: gate on mom_coef (index 1 of platt_by_vol)
        jumps = {}
        for b in VOL_BUCKET_LABELS:
            cur_mom  = cur["platt_by_vol"][b][1]
            cand_mom = cand["platt_by_vol"][b][1]
            jumps[b] = ((cand_mom / cur_mom - 1.0)
                        if abs(cur_mom) > 1e-6 else 0.0)
        worst = max(jumps, key=lambda b: abs(jumps[b]))
        jump_pass   = abs(jumps[worst]) <= max_param_jump
        jump_detail = (f"largest mom_coef change {jumps[worst]:+.1%} "
                       f"in '{worst}' (limit ±{max_param_jump:.0%})")

    else:
        # Both v1: gate on vol_scale
        jumps = {}
        for b in VOL_BUCKET_LABELS:
            cur_scale  = cur["vol_scale_by_bucket"][b]
            cand_scale = cand["vol_scale_by_bucket"][b]
            jumps[b]   = ((cand_scale / cur_scale - 1.0)
                          if abs(cur_scale) > 1e-6 else 0.0)
        worst = max(jumps, key=lambda b: abs(jumps[b]))
        jump_pass   = abs(jumps[worst]) <= max_param_jump
        jump_detail = (f"largest vol_scale change {jumps[worst]:+.1%} "
                       f"in '{worst}' (limit ±{max_param_jump:.0%})")

    gates = {
        "improvement": {
            "pass":   gain >= min_improvement,
            "detail": (f"holdout log-loss gain (per-market) {gain:+.5f} "
                       f"(need ≥ {min_improvement})"),
        },
        "param_jump": {
            "pass":   jump_pass,
            "detail": jump_detail,
        },
        "bucket_samples": {
            "pass":   not cand.get("fallback_buckets"),
            "detail": ("all buckets fitted"
                       if not cand.get("fallback_buckets")
                       else f"fell back to global: {cand['fallback_buckets']}"),
        },
    }

    # Near-fallback warning (not blocking)
    counts = cand.get("bucket_counts_train", {})
    near_fallback = [
        b for b in VOL_BUCKET_LABELS
        if 0 < counts.get(b, 0) < NEAR_FALLBACK_THRESHOLD
        and b not in cand.get("fallback_buckets", [])
    ]

    return {
        "gates":          gates,
        "all_pass":       all(g["pass"] for g in gates.values()),
        "log_loss_gain":  gain,
        "param_jumps":    jumps,
        "near_fallback":  near_fallback,   # warning only
    }


# ── Rollback ──────────────────────────────────────────────────────────────────

def list_backups() -> list[Path]:
    return sorted(HISTORY_DIR.glob("calibration_params_*.json"))


def rollback() -> None:
    backups = list_backups()
    if not backups:
        print("No backups found — nothing to roll back to.")
        return
    latest = backups[-1]
    print(f"Available backups ({len(backups)}):")
    for b in backups:
        print(f"  {b.name}")
    tmp = CALIBRATION_FILE.with_suffix(".json.tmp")
    shutil.copy2(latest, tmp)
    os.replace(tmp, CALIBRATION_FILE)
    latest.unlink()   # consume so a second --rollback goes one further back
    print(f"\nRolled back: {CALIBRATION_FILE.name} ← {latest.name}")
    tg(f"↩️ <b>Calibration rolled back</b> to {latest.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Weekly calibration refit for edge.py")
    ap.add_argument("--train-days",      type=int,   default=60)
    ap.add_argument("--holdout-days",    type=int,   default=7)
    ap.add_argument("--labels",          choices=["kalshi", "synthetic"],
                    default="kalshi")
    ap.add_argument("--min-improvement", type=float, default=0.0005)
    ap.add_argument("--max-param-jump",  type=float, default=0.25,
                    help="max fractional change in mom_coef (v2/v2.1) or "
                         "vol_scale (v1) before blocking auto-promote")
    ap.add_argument("--bars-csv",        type=str)
    ap.add_argument("--end",             type=str,
                    help="YYYY-MM-DD (UTC) to simulate a past run; "
                         "default now")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--auto-promote",   action="store_true")
    grp.add_argument("--promote",        action="store_true")
    grp.add_argument("--rollback",       action="store_true")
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
        result = run_calibration(
            train_start, now,
            labels=args.labels,
            test_start=holdout_start,
            bars_csv=args.bars_csv,
            update_edges=False,   # only update on actual deployment below
        )
    except Exception as e:
        msg = f"Refit failed: {type(e).__name__}: {e}"
        print(msg)
        tg(f"⚠️ <b>Calibration refit failed</b>\n{msg[:300]}")
        sys.exit(1)

    print_report(result)
    decision = evaluate_gates(result, args.min_improvement, args.max_param_jump)

    print("\n── Promotion gates ───────────────────────────────────────")
    for name, g in decision["gates"].items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] "
              f"{name:<15} {g['detail']}")
    if decision["near_fallback"]:
        print(f"\n  ⚠  Near-fallback buckets (< {NEAR_FALLBACK_THRESHOLD} rows): "
              f"{decision['near_fallback']}")

    # Report large mom_coef jumps even when they pass the gate
    jumps = decision.get("param_jumps", {})
    large_jumps = {b: j for b, j in jumps.items()
                   if abs(j) > args.max_param_jump * 0.5}
    if large_jumps:
        print(f"\n  ℹ  Notable mom_coef moves (>½ threshold):")
        for b, j in sorted(large_jumps.items(),
                           key=lambda x: abs(x[1]), reverse=True):
            print(f"     {b:<9} {j:+.1%}")

    write_json_atomic(CANDIDATE_FILE, result["candidate"])

    promoted = False
    if args.promote or (args.auto_promote and decision["all_pass"]):
        backup = deploy_calibration(result["candidate"])
        # Persist updated edges only on deployment
        save_edges(result["candidate"]["bucket_edges_raw"])
        promoted = True
        print(
            f"\nPROMOTED '{result['candidate']['version']}' "
            f"→ {CALIBRATION_FILE.name}"
            f"{f'  (backup: {backup.name})' if backup else ''}")
        print(f"EDGES updated → {EDGES_FILE.name}")
        print("live_trading.py will hot-reload on its next signal.")
    elif args.auto_promote:
        print("\nNot promoted — one or more gates failed.  "
              "Review the candidate and run with --promote to deploy manually.")
    else:
        print("\nReport only.  Use --auto-promote (gated) or "
              "--promote (manual).")

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    report_path = (HISTORY_DIR
                   / f"refit_report_{now:%Y%m%dT%H%M%SZ}.json")
    write_json_atomic(report_path, {
        "run_at":            datetime.now(timezone.utc).isoformat(),
        "train_start":       train_start.isoformat(),
        "holdout_start":     holdout_start.isoformat(),
        "end":               now.isoformat(),
        "promoted":          promoted,
        "candidate_version": result["candidate"]["version"],
        "current_version":   result["current"]["version"],
        "params_version":    result["candidate"].get("params_version", "v1"),
        "candidate_score":   result["candidate_score"],
        "current_score":     result["current_score"],
        "gates":             decision["gates"],
        "param_jumps":       decision["param_jumps"],
        "near_fallback":     decision["near_fallback"],
        "reliability":       result["reliability"],
        "live_drift":        drift,
    })
    print(f"Report saved to {report_path.relative_to(ROOT)}")

    # ── Telegram summary ─────────────────────────────────────────────────────
    cs, cu = result["candidate_score"], result["current_score"]
    gate_lines = "\n".join(
        f"{'✅' if g['pass'] else '❌'} {n}: {g['detail']}"
        for n, g in decision["gates"].items()
    )
    live_line = (
        f"Live {args.holdout_days}d: n={drift['n']}  "
        f"brier={drift['brier']:.4f}  pnl=${drift['pnl']:+.2f}"
        if drift.get("n") else
        f"Live {args.holdout_days}d: no settled trades"
    )
    near_fb_line = (
        f"⚠ Near-fallback: {decision['near_fallback']}"
        if decision["near_fallback"] else ""
    )
    # Surface large param moves in Telegram even when gate passes
    jump_warn = ""
    if large_jumps:
        top = max(large_jumps, key=lambda b: abs(large_jumps[b]))
        jump_warn = (f"\nℹ mom_coef move in '{top}': "
                     f"{large_jumps[top]:+.1%}")

    tg(
        f"🧪 <b>Weekly calibration refit</b>\n"
        f"Holdout log-loss (per-market): "
        f"current {cu['log_loss']:.5f} → candidate {cs['log_loss']:.5f}\n"
        f"Holdout ECE: {cu['ece']:.4f} → {cs['ece']:.4f}\n"
        f"{gate_lines}\n"
        f"{near_fb_line}\n"
        f"{jump_warn}\n"
        f"{live_line}\n"
        f"<b>{'PROMOTED ' + result['candidate']['version'] if promoted else 'Not promoted'}</b>"
    )


if __name__ == "__main__":
    main()