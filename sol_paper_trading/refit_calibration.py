"""
refit_calibration.py  —  SOL edition (KXSOL15M)

Weekly calibration refit + live drift monitor.  Run from cron; it only
deploys new parameters when they are demonstrably better.

Why it doesn't fit on just the last week:
    One week ≈ 670 markets, highly correlated rows within each market, split
    across 5 vol regimes — too little to fit the model stably.  So:
        train   = trailing --train-days (default 60) ending --holdout-days ago
        holdout = the most recent --holdout-days (default 7), unseen by the fit
    The candidate and the deployed parameters are both scored on that holdout
    on EVERY row with each market weighted 1 (calibration.score); the gain
    gets a 4-hour block standard error (calibration.paired_comparison).

Promotion gates — calibration.evaluate_gates, i.e. the same rules as
`calibration.py --write`:
    normal (a SOL v3 file is deployed)
      1. improvement     paired gain ≥ --min-improvement AND z ≥ --min-z
      2. stability       every bucket's z_coef within ±--max-param-jump of the
                         deployed value AND p95 |p_cand − p_cur| on the
                         holdout ≤ --max-pred-shift
      3. bucket_support  no vol bucket below MIN_BUCKET_MARKETS effective markets
    bootstrap (nothing deployed yet; baseline = random-walk reference)
      1. improvement     gain ≥ −--min-improvement (not worse than reference)
      2. calibration     holdout ECE ≤ --bootstrap-max-ece
      3. bucket_support  as above
    Fits on synthetic labels are never auto-promoted.

    These replace the v2-era gates of the ETH script, which for v3 files
    reduce to a bare point-estimate check: its param-jump gate compares
    vol_scale (constant 1.0 in v3) and its bucket gate reads a key
    ('fallback_buckets') that v3 never writes.

Near-thin warning (not a gate): buckets under 2 × MIN_BUCKET_MARKETS.

Also reports how the live bot's own predictions did over the holdout window,
from live_results/live_trades.csv.  Live trades are selected by the edge
filter, so their Brier score is not a clean calibration measure — watch it
for trend, not absolute level.

Edge updates:
    Bucket edges are persisted only when a candidate is actually deployed.

Cron (Mondays 06:30 UTC — offset from the ETH refit so both don't hit
Coinbase/Kalshi at the same time):
    30 6 * * 1 cd /path/to/sol_bot && \\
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
import html
import json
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
    CANDIDATE_FILE, DEFAULT_BOOTSTRAP_MAX_ECE, DEFAULT_MAX_PARAM_JUMP,
    DEFAULT_MAX_PRED_SHIFT, DEFAULT_MIN_IMPROVEMENT, DEFAULT_MIN_Z,
    EDGES_FILE, HISTORY_DIR, deploy_calibration, evaluate_gates,
    print_gates, print_report, run_calibration, save_edges, write_json_atomic,
)
from edge import (  # noqa: E402
    CALIBRATION_FILE, KALSHI_SERIES, VOL_BUCKET_LABELS, validate_calibration,
)

TRADES_CSV = ROOT / "live_results" / "live_trades.csv"

# Sending only (no getUpdates polling), so sharing a bot token is harmless here.
TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN_SOL") or os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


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
    try:
        validate_calibration(json.loads(latest.read_text()))
    except Exception as e:
        print(f"\nRefusing to roll back: {latest.name} is not a valid {KALSHI_SERIES} "
              f"v3 file ({e}).  Move it out of {HISTORY_DIR.name}/ to fall back further.")
        return
    tmp = CALIBRATION_FILE.with_suffix(".json.tmp")
    shutil.copy2(latest, tmp)
    os.replace(tmp, CALIBRATION_FILE)
    latest.unlink()   # consume so a second --rollback goes one further back
    print(f"\nRolled back: {CALIBRATION_FILE.name} ← {latest.name}")
    tg(f"↩️ <b>Calibration rolled back [{KALSHI_SERIES}]</b> to {html.escape(latest.name)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description=f"Weekly calibration refit for edge.py ({KALSHI_SERIES})")
    ap.add_argument("--train-days",        type=int,   default=60)
    ap.add_argument("--holdout-days",      type=int,   default=7)
    ap.add_argument("--labels",            choices=["kalshi", "synthetic"],
                    default="kalshi")
    ap.add_argument("--min-improvement",   type=float, default=DEFAULT_MIN_IMPROVEMENT)
    ap.add_argument("--min-z",             type=float, default=DEFAULT_MIN_Z,
                    help="minimum block-bootstrap z of the paired holdout gain")
    ap.add_argument("--max-param-jump",    type=float, default=DEFAULT_MAX_PARAM_JUMP,
                    help="max fractional change in any bucket's z_coef")
    ap.add_argument("--max-pred-shift",    type=float, default=DEFAULT_MAX_PRED_SHIFT,
                    help="max p95 |p_candidate − p_current| on the holdout")
    ap.add_argument("--bootstrap-max-ece", type=float, default=DEFAULT_BOOTSTRAP_MAX_ECE,
                    help="max holdout ECE for the first deployment")
    ap.add_argument("--bars-csv",          type=str)
    ap.add_argument("--end",               type=str,
                    help="YYYY-MM-DD (UTC) to simulate a past run; default now")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--auto-promote",     action="store_true")
    grp.add_argument("--promote",          action="store_true")
    grp.add_argument("--rollback",         action="store_true")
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
        tg(f"⚠️ <b>Calibration refit failed [{KALSHI_SERIES}]</b>\n{html.escape(msg[:300])}")
        sys.exit(1)

    print_report(result)
    decision = evaluate_gates(result, args.min_improvement, args.min_z,
                              args.max_param_jump, args.max_pred_shift,
                              args.bootstrap_max_ece)
    print_gates(decision)

    # Report notable z_coef moves even when they pass the gate
    jumps = decision.get("param_jumps", {})
    large_jumps = {b: j for b, j in jumps.items()
                   if abs(j) > args.max_param_jump * 0.5}
    if large_jumps:
        print("\n  ℹ  Notable z_coef moves (>½ threshold):")
        for b, j in sorted(large_jumps.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"     {b:<9} {j:+.1%}")

    write_json_atomic(CANDIDATE_FILE, result["candidate"])

    synthetic = args.labels != "kalshi"
    promoted  = False
    if args.promote or (args.auto_promote and decision["all_pass"] and not synthetic):
        backup = deploy_calibration(result["candidate"])
        save_edges(result["candidate"]["bucket_edges_raw"])   # only on deployment
        promoted = True
        print(
            f"\nPROMOTED '{result['candidate']['version']}' "
            f"→ {CALIBRATION_FILE.name}"
            f"{f'  (backup: {backup.name})' if backup else ''}")
        print(f"EDGES updated → {EDGES_FILE.name}")
        print("live_trading.py will hot-reload on its next signal.")
    elif args.auto_promote and synthetic:
        print("\nNot promoted — synthetic-label fits are never auto-promoted "
              "(use --promote to deploy manually).")
    elif args.auto_promote:
        print("\nNot promoted — one or more gates failed.  "
              "Review the candidate and run with --promote to deploy manually.")
    else:
        print("\nReport only.  Use --auto-promote (gated) or --promote (manual).")

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    report_path = HISTORY_DIR / f"refit_report_{now:%Y%m%dT%H%M%SZ}.json"
    write_json_atomic(report_path, {
        "run_at":            datetime.now(timezone.utc).isoformat(),
        "series":            KALSHI_SERIES,
        "train_start":       train_start.isoformat(),
        "holdout_start":     holdout_start.isoformat(),
        "end":               now.isoformat(),
        "labels":            args.labels,
        "bootstrap":         decision["bootstrap"],
        "promoted":          promoted,
        "candidate_version": result["candidate"]["version"],
        "current_version":   result["current"]["version"],
        "params_version":    result["candidate"].get("params_version"),
        "candidate_score":   result["candidate_score"],
        "current_score":     result["current_score"],
        "paired":            result["paired"],
        "prediction_shift":  result["prediction_shift"],
        "gates":             decision["gates"],
        "param_jumps":       decision["param_jumps"],
        "near_thin":         decision["near_thin"],
        "reliability":       result["reliability"],
        "live_drift":        drift,
    })
    print(f"Report saved to {report_path.relative_to(ROOT)}")

    # ── Telegram summary ─────────────────────────────────────────────────────
    cs, cu = result["candidate_score"], result["current_score"]
    pr     = result["paired"]
    base   = "reference" if decision["bootstrap"] else "current"
    gate_lines = "\n".join(
        f"{'✅' if g['pass'] else '❌'} {n}: {html.escape(g['detail'])}"
        for n, g in decision["gates"].items()
    )
    live_line = (
        f"Live {args.holdout_days}d: n={drift['n']}  "
        f"brier={drift['brier']:.4f}  pnl=${drift['pnl']:+.2f}"
        if drift.get("n") else
        f"Live {args.holdout_days}d: no settled trades"
    )
    extra = []
    if decision["near_thin"]:
        extra.append(f"⚠ Near-thin buckets: {', '.join(decision['near_thin'])}")
    if large_jumps:
        top = max(large_jumps, key=lambda b: abs(large_jumps[b]))
        extra.append(f"ℹ z_coef move in '{top}': {large_jumps[top]:+.1%}")
    if synthetic:
        extra.append("⚠ synthetic labels — never auto-promoted")
    extra_text = ("\n".join(extra) + "\n") if extra else ""

    if promoted:
        verdict = f"PROMOTED {html.escape(result['candidate']['version'])}"
    else:
        verdict = "Not promoted"
    tg(
        f"🧪 <b>Weekly calibration refit [{KALSHI_SERIES}]</b>"
        f"{' (bootstrap)' if decision['bootstrap'] else ''}\n"
        f"Holdout log-loss (market-weighted): "
        f"{base} {cu['log_loss']:.5f} → candidate {cs['log_loss']:.5f}\n"
        f"Paired gain: {pr['gain']:+.5f} ± {pr['se']:.5f}  (z={pr['z']:+.2f})\n"
        f"Holdout ECE: {cu['ece']:.4f} → {cs['ece']:.4f}\n"
        f"{gate_lines}\n"
        f"{extra_text}"
        f"{live_line}\n"
        f"<b>{verdict}</b>"
    )


if __name__ == "__main__":
    main()