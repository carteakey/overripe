#!/usr/bin/env python3
"""Daily spend monitor for the 9-day Vertex AI credit sprint ($355.92 CAD expiring 2026-12-25).

Aggregates:
  - ~/.local/state/vertex-sprint/ledger.jsonl  (overripe + k-squared asset-pack runs)
  - ~/repos/18-dawns/art/.cache/gemini_image/usage.jsonl (entries on/after SPRINT_START)

Usage:
  python3 ~/.local/state/vertex-sprint/spend_report.py [--fx 1.387] [--since 2026-12-15]
"""
from __future__ import annotations

import argparse
import datetime
import json
from collections import defaultdict
from pathlib import Path

CREDIT_CAD_START = 355.92
EXPIRY_DATE = datetime.date(2026, 12, 25)
DEFAULT_FX = 1.387  # Derived from $415.91 CAD / $300 USD Welcome credit & $13.87 CAD / $10 USD Dev benefit

SPRINT_LEDGER = Path.home() / ".local/state/vertex-sprint/ledger.jsonl"
DAWNS_LEDGER = Path.home() / "repos/18-dawns/art/.cache/gemini_image/usage.jsonl"


def load_entries(since_date: str, fx: float) -> list[dict]:
    entries: list[dict] = []
    if SPRINT_LEDGER.exists():
        for line in SPRINT_LEDGER.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            day = str(rec.get("ts", ""))[:10]
            if day < since_date:
                continue
            usd = float(rec.get("est_cost_usd", 0.0))
            cad = float(rec.get("est_cost_cad", usd * fx))
            imgs = sum((rec.get("images_by_model") or {}).values())
            entries.append({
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
            rec = json.loads(line)
            day = str(rec.get("ts", ""))[:10]
            if day < since_date:
                continue
            if rec.get("backend") not in (None, "", "vertex"):
                continue
            usd = float(rec.get("est_cost_usd", 0.0))
            entries.append({
                "day": day,
                "source": "18-dawns",
                "label": Path(rec.get("out", "")).parent.name,
                "images": 1,
                "usd": usd,
                "cad": usd * fx,
            })
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description="Report daily & cumulative Vertex AI sprint spend.")
    ap.add_argument("--since", default="2026-12-15", help="Start date YYYY-MM-DD (default: 2026-12-15)")
    ap.add_argument("--fx", type=float, default=DEFAULT_FX, help="USD -> CAD exchange rate")
    args = ap.parse_args()

    entries = load_entries(args.since, args.fx)
    by_day = defaultdict(lambda: {"images": 0, "usd": 0.0, "cad": 0.0})
    by_src = defaultdict(lambda: {"images": 0, "usd": 0.0, "cad": 0.0})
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

    today = datetime.date.today()
    days_left = max(0, (EXPIRY_DATE - today).days)
    credit_usd = CREDIT_CAD_START / args.fx
    rem_cad = CREDIT_CAD_START - total_cad
    rem_usd = rem_cad / args.fx
    safe_cap_usd = 248.0  # ~$344 CAD safety ceiling to keep $0 on Mastercard

    print("=" * 62)
    print(f"  VERTEX AI CREDIT SPRINT REPORT  (since {args.since})")
    print("=" * 62)
    print(f"  Starting credit : ${CREDIT_CAD_START:7.2f} CAD  (~${credit_usd:6.2f} USD @ {args.fx:.3f})")
    print(f"  Safe spend cap  : ${safe_cap_usd * args.fx:7.2f} CAD  (~${safe_cap_usd:6.2f} USD, $0 card buffer)")
    print(f"  Estimated spent : ${total_cad:7.2f} CAD  (~${total_usd:6.2f} USD) across {total_imgs} images")
    print(f"  Est. remaining  : ${rem_cad:7.2f} CAD  (~${rem_usd:6.2f} USD) | {days_left} day(s) until {EXPIRY_DATE}")
    if days_left > 0:
        target_daily_usd = max(0.0, (safe_cap_usd - total_usd) / days_left)
        print(f"  Pace to hit cap : ~${target_daily_usd:5.2f} USD/day (~${target_daily_usd * args.fx:5.2f} CAD/day)")

    if by_src:
        print("-" * 62)
        print("  By workstream / source:")
        for src, b in sorted(by_src.items()):
            print(f"    {src:16s}  {b['images']:5d} imgs   ${b['usd']:7.2f} USD  (${b['cad']:7.2f} CAD)")

    if by_day:
        print("-" * 62)
        print("  By day (UTC):")
        for day, b in sorted(by_day.items()):
            print(f"    {day}       {b['images']:5d} imgs   ${b['usd']:7.2f} USD  (${b['cad']:7.2f} CAD)")
    print("=" * 62)


if __name__ == "__main__":
    main()
