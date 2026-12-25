#!/usr/bin/env python3
"""Daily spend monitor & GCP billing-anchored reconciler for the Vertex AI credit sprint.

Aggregates:
  - ~/.local/state/vertex-sprint/ledger.jsonl  (overripe + k-squared asset-pack runs)
  - ~/repos/18-dawns/art/.cache/gemini_image/usage.jsonl (entries on/after SPRINT_START)
  - ~/.local/state/vertex-sprint/billing_anchor.json (verified GCP Console billing snapshot)

Usage:
  overripe foundry spend [--fx 1.387] [--since 2026-12-15] [--json]
  overripe foundry spend reconcile --credit-cad 415.91 --actual-billed-cad 153.45 --reserve-usd 30.0
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

CREDIT_CAD_START = 355.92
EXPIRY_DATE = datetime.date(2026, 12, 25)
DEFAULT_FX = 1.387  # Derived from $415.91 CAD / $300 USD Welcome credit & $13.87 CAD / $10 USD Dev benefit

STATE_DIR = Path.home() / ".local/state/vertex-sprint"
SPRINT_LEDGER = STATE_DIR / "ledger.jsonl"
DAWNS_LEDGER = Path.home() / "repos/18-dawns/art/.cache/gemini_image/usage.jsonl"
BILLING_ANCHOR_PATH = STATE_DIR / "billing_anchor.json"


def _parse_iso_dt(value: str) -> Optional[datetime.datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)
    except ValueError:
        return None


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2) + "\n"
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_name = f.name
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def load_billing_anchor(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    target = path or BILLING_ANCHOR_PATH
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_billing_anchor(
    *,
    credit_cad_total: float,
    actual_billed_cad: float,
    billed_as_of: str,
    reserve_usd: float = 0.0,
    reserve_note: str = "",
    expires_on: Optional[str] = None,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    target = path or BILLING_ANCHOR_PATH
    payload: Dict[str, Any] = {
        "credit_cad_total": round(float(credit_cad_total), 2),
        "actual_billed_cad": round(float(actual_billed_cad), 2),
        "billed_as_of": billed_as_of,
        "reserve_usd": round(float(reserve_usd), 2),
        "reserve_note": reserve_note,
        "expires_on": expires_on or EXPIRY_DATE.isoformat(),
    }
    _atomic_write_json(target, payload)
    return payload


def load_entries(since_date: str, fx: float) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if SPRINT_LEDGER.exists():
        for line in SPRINT_LEDGER.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = str(rec.get("ts", ""))
            day = ts[:10]
            if day < since_date:
                continue
            usd = float(rec.get("est_cost_usd", 0.0))
            cad = float(rec.get("est_cost_cad", usd * fx))
            imgs = sum((rec.get("images_by_model") or {}).values())
            entries.append({
                "ts": ts,
                "day": day,
                "source": rec.get("source", "overripe"),
                "label": f"{rec.get('workflow', '')}/{rec.get('session_id', '')}".strip("/"),
                "images": imgs,
                "usd": usd,
                "cad": cad,
            })

    if DAWNS_LEDGER.exists():
        for line in DAWNS_LEDGER.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = str(rec.get("ts", ""))
            day = ts[:10]
            if day < since_date:
                continue
            if rec.get("backend") not in (None, "", "vertex"):
                continue
            usd = float(rec.get("est_cost_usd", 0.0))
            entries.append({
                "ts": ts,
                "day": day,
                "source": "18-dawns",
                "label": Path(rec.get("out", "")).parent.name,
                "images": 1,
                "usd": usd,
                "cad": usd * fx,
            })
    return entries


def compute_spend_report(
    *,
    since_date: str = "2026-12-15",
    fx: float = DEFAULT_FX,
    anchor: Optional[Dict[str, Any]] = None,
    use_default_anchor: bool = True,
    today: Optional[datetime.date] = None,
) -> Dict[str, Any]:
    entries = load_entries(since_date, fx)
    by_day: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"images": 0, "usd": 0.0, "cad": 0.0})
    by_src: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"images": 0, "usd": 0.0, "cad": 0.0})
    total_usd = 0.0
    total_cad = 0.0
    total_imgs = 0

    for e in entries:
        for bucket in (by_day[e["day"]], by_src[e["source"]]):
            bucket["images"] += e["images"]
            bucket["usd"] += e["usd"]
            bucket["cad"] += e["cad"]
        total_imgs += e["images"]
        total_usd += e["usd"]
        total_cad += e["cad"]

    eff_anchor = anchor if anchor is not None else (load_billing_anchor() if use_default_anchor else None)
    today_dt = today or datetime.date.today()

    expiry = EXPIRY_DATE
    if eff_anchor and eff_anchor.get("expires_on"):
        try:
            expiry = datetime.date.fromisoformat(str(eff_anchor["expires_on"]))
        except ValueError:
            pass
    days_left = max(0, (expiry - today_dt).days)

    credit_cad = float(eff_anchor["credit_cad_total"]) if eff_anchor and eff_anchor.get("credit_cad_total") is not None else CREDIT_CAD_START
    credit_usd = credit_cad / fx
    local_remaining_cad = credit_cad - total_cad
    local_remaining_usd = local_remaining_cad / fx
    safe_cap_usd = 248.0

    report: Dict[str, Any] = {
        "since": since_date,
        "fx": fx,
        "expiry": expiry.isoformat(),
        "days_left": days_left,
        "credit_cad": round(credit_cad, 2),
        "credit_usd": round(credit_usd, 2),
        "safe_cap_usd": safe_cap_usd,
        "safe_cap_cad": round(safe_cap_usd * fx, 2),
        "local_spent_usd": round(total_usd, 2),
        "local_spent_cad": round(total_cad, 2),
        "local_remaining_cad": round(local_remaining_cad, 2),
        "local_remaining_usd": round(local_remaining_usd, 2),
        "images": total_imgs,
        "by_source": {k: dict(v) for k, v in sorted(by_src.items())},
        "by_day": {k: dict(v) for k, v in sorted(by_day.items())},
        "anchor": None,
    }

    if eff_anchor and eff_anchor.get("actual_billed_cad") is not None:
        billed_cad = float(eff_anchor["actual_billed_cad"])
        billed_as_of = str(eff_anchor.get("billed_as_of") or "")
        anchor_dt = _parse_iso_dt(billed_as_of)
        post_usd = 0.0
        post_cad = 0.0
        post_imgs = 0
        if anchor_dt is not None:
            for e in entries:
                edt = _parse_iso_dt(e.get("ts", ""))
                if edt is not None and edt > anchor_dt:
                    post_usd += e["usd"]
                    post_cad += e["cad"]
                    post_imgs += e["images"]

        reserve_usd = float(eff_anchor.get("reserve_usd") or 0.0)
        reserve_cad = reserve_usd * fx
        reserve_note = str(eff_anchor.get("reserve_note") or "")
        anchored_spent_cad = billed_cad + post_cad
        anchored_spent_usd = anchored_spent_cad / fx
        anchored_remaining_cad = credit_cad - anchored_spent_cad
        anchored_remaining_usd = anchored_remaining_cad / fx
        available_cad = anchored_remaining_cad - reserve_cad
        available_usd = available_cad / fx
        drift_cad = total_cad - anchored_spent_cad
        drift_usd = drift_cad / fx

        report["anchor"] = {
            "actual_billed_cad": round(billed_cad, 2),
            "actual_billed_usd": round(billed_cad / fx, 2),
            "billed_as_of": billed_as_of,
            "post_anchor_images": post_imgs,
            "post_anchor_usd": round(post_usd, 2),
            "post_anchor_cad": round(post_cad, 2),
            "anchored_spent_cad": round(anchored_spent_cad, 2),
            "anchored_spent_usd": round(anchored_spent_usd, 2),
            "anchored_remaining_cad": round(anchored_remaining_cad, 2),
            "anchored_remaining_usd": round(anchored_remaining_usd, 2),
            "reserve_usd": round(reserve_usd, 2),
            "reserve_cad": round(reserve_cad, 2),
            "reserve_note": reserve_note,
            "available_after_reserve_cad": round(available_cad, 2),
            "available_after_reserve_usd": round(available_usd, 2),
            "ledger_drift_cad": round(drift_cad, 2),
            "ledger_drift_usd": round(drift_usd, 2),
        }

    return report


def _format_report_text(rep: Dict[str, Any]) -> str:
    fx = rep["fx"]
    lines = [
        "=" * 64,
        f"  VERTEX AI CREDIT SPRINT REPORT  (since {rep['since']})",
        "=" * 64,
        f"  Total credit       : ${rep['credit_cad']:7.2f} CAD  (~${rep['credit_usd']:6.2f} USD @ {fx:.3f})",
        f"  Local ledger est.  : ${rep['local_spent_cad']:7.2f} CAD  (~${rep['local_spent_usd']:6.2f} USD) across {rep['images']} images",
        f"  Local est. remain  : ${rep['local_remaining_cad']:7.2f} CAD  (~${rep['local_remaining_usd']:6.2f} USD) | {rep['days_left']} day(s) until {rep['expiry']}",
    ]

    anc = rep.get("anchor")
    if anc:
        lines.extend([
            "-" * 64,
            f"  GCP Billing Anchor (as of {anc['billed_as_of']}):",
            f"    Actual billed    : ${anc['actual_billed_cad']:7.2f} CAD  (~${anc['actual_billed_usd']:6.2f} USD)",
            f"    Post-anchor delta: ${anc['post_anchor_cad']:7.2f} CAD  (~${anc['post_anchor_usd']:6.2f} USD, {anc['post_anchor_images']} imgs)",
            f"    Anchored spent   : ${anc['anchored_spent_cad']:7.2f} CAD  (~${anc['anchored_spent_usd']:6.2f} USD)",
            f"    Anchored remain  : ${anc['anchored_remaining_cad']:7.2f} CAD  (~${anc['anchored_remaining_usd']:6.2f} USD)",
            f"    Ledger drift     : ${anc['ledger_drift_cad']:+7.2f} CAD  (~${anc['ledger_drift_usd']:+6.2f} USD)",
        ])
        if anc["reserve_usd"] > 0:
            note_suffix = f" ({anc['reserve_note']})" if anc["reserve_note"] else ""
            lines.append(
                f"    Reserved         : ${anc['reserve_cad']:7.2f} CAD  (~${anc['reserve_usd']:6.2f} USD){note_suffix}"
            )
            lines.append(
                f"    Net available    : ${anc['available_after_reserve_cad']:7.2f} CAD  (~${anc['available_after_reserve_usd']:6.2f} USD)"
            )
        if rep["days_left"] > 0:
            daily_usd = max(0.0, anc["available_after_reserve_usd"] / rep["days_left"])
            lines.append(
                f"    Pace to reserve  : ~${daily_usd:5.2f} USD/day (~${daily_usd * fx:5.2f} CAD/day)"
            )
    else:
        safe_cap_usd = rep["safe_cap_usd"]
        lines.insert(2, f"  Safe spend cap     : ${safe_cap_usd * fx:7.2f} CAD  (~${safe_cap_usd:6.2f} USD, $0 card buffer)")
        if rep["days_left"] > 0:
            target_daily_usd = max(0.0, (safe_cap_usd - rep["local_spent_usd"]) / rep["days_left"])
            lines.append(
                f"  Pace to hit cap    : ~${target_daily_usd:5.2f} USD/day (~${target_daily_usd * fx:5.2f} CAD/day)"
            )

    if rep["by_source"]:
        lines.append("-" * 64)
        lines.append("  By workstream / source (local ledger):")
        for src, b in sorted(rep["by_source"].items()):
            lines.append(f"    {src:16s}  {b['images']:5d} imgs   ${b['usd']:7.2f} USD  (${b['cad']:7.2f} CAD)")

    if rep["by_day"]:
        lines.append("-" * 64)
        lines.append("  By day (UTC, local ledger):")
        for day, b in sorted(rep["by_day"].items()):
            lines.append(f"    {day}       {b['images']:5d} imgs   ${b['usd']:7.2f} USD  (${b['cad']:7.2f} CAD)")

    lines.append("=" * 64)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_argv = list(argv) if argv is not None else None
    force_reconcile = False
    if raw_argv is not None and raw_argv and raw_argv[0] == "reconcile":
        force_reconcile = True
        raw_argv = raw_argv[1:]
    elif raw_argv is None:
        import sys
        if len(sys.argv) > 1 and sys.argv[1] == "reconcile":
            force_reconcile = True
            raw_argv = sys.argv[2:]

    ap = argparse.ArgumentParser(description="Report daily & cumulative Vertex AI sprint spend (with GCP billing anchor).")
    ap.add_argument("--since", default="2026-12-15", help="Start date YYYY-MM-DD (default: 2026-12-15)")
    ap.add_argument("--fx", type=float, default=DEFAULT_FX, help="USD -> CAD exchange rate")
    ap.add_argument("--credit-cad", type=float, default=None, help="Total GCP credit pool in CAD.")
    ap.add_argument("--actual-billed-cad", type=float, default=None, help="Verified GCP billed amount in CAD.")
    ap.add_argument("--billed-as-of", default=None, help="ISO timestamp for the GCP billed snapshot.")
    ap.add_argument("--reserve-usd", type=float, default=None, help="Reserved budget in USD (excluded from available).")
    ap.add_argument("--reserve-note", default=None, help="Description of the reserved budget.")
    ap.add_argument("--expires-on", default=None, help="Credit expiry date YYYY-MM-DD.")
    ap.add_argument("--reconcile", action="store_true", help="Save provided anchor flags to billing_anchor.json.")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON report.")
    args = ap.parse_args(raw_argv)

    existing_anchor = load_billing_anchor() or {}
    override_provided = any(
        v is not None for v in (
            args.credit_cad, args.actual_billed_cad, args.billed_as_of,
            args.reserve_usd, args.reserve_note, args.expires_on,
        )
    )

    eff_anchor: Optional[Dict[str, Any]] = dict(existing_anchor) if existing_anchor else None
    if override_provided or force_reconcile or args.reconcile:
        base = dict(existing_anchor)
        credit_val = args.credit_cad if args.credit_cad is not None else float(base.get("credit_cad_total", CREDIT_CAD_START))
        billed_val = args.actual_billed_cad if args.actual_billed_cad is not None else float(base.get("actual_billed_cad", 0.0))
        as_of_val = args.billed_as_of or (
            datetime.datetime.now(datetime.timezone.utc).isoformat()
            if args.actual_billed_cad is not None
            else str(base.get("billed_as_of", datetime.datetime.now(datetime.timezone.utc).isoformat()))
        )
        reserve_val = args.reserve_usd if args.reserve_usd is not None else float(base.get("reserve_usd", 0.0))
        reserve_note = args.reserve_note if args.reserve_note is not None else str(base.get("reserve_note", ""))
        expires_on = args.expires_on or str(base.get("expires_on", EXPIRY_DATE.isoformat()))
        eff_anchor = {
            "credit_cad_total": round(credit_val, 2),
            "actual_billed_cad": round(billed_val, 2),
            "billed_as_of": as_of_val,
            "reserve_usd": round(reserve_val, 2),
            "reserve_note": reserve_note,
            "expires_on": expires_on,
        }
        if force_reconcile or args.reconcile:
            eff_anchor = save_billing_anchor(**eff_anchor)

    rep = compute_spend_report(since_date=args.since, fx=args.fx, anchor=eff_anchor)
    if args.as_json:
        print(json.dumps(rep, indent=2))
    else:
        print(_format_report_text(rep))


if __name__ == "__main__":
    main()
