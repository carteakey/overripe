#!/usr/bin/env python3
"""Asset Foundry CLI & Manifest Manager for the Vertex AI Credit Sprint.

Manages project-scoped Asset IDs, variants (v01..v06+), animations/sprite sheets,
and human review/approval state shared between the Tailscale Review Dashboard
and Orcherd / Night Shift asset-generation workers.

Asset ID convention:
  18-dawns  -> 18D-<TYPE>-<SLUG>   (CHAR, CONCEPT, PROP, BG, ANIM, LORE)
  k-squared -> K2-<TYPE>-<SLUG>    (CAST, SET, PROP, CONCEPT, BRAND)
  overripe  -> OVR-<TYPE>-<SLUG>   (STYLE, PHOTO, LOGAN)

Usage:
  foundry.py bootstrap                        # Seed manifests with existing generated assets
  foundry.py register --project 18-dawns --id 18D-PROP-GANDIVA --category prop \\
      --name "Gandiva Bow" --path /abs/path.png [--variant v01] [--model nb3-2k] [--prompt "..."]
  foundry.py queue [--project 18-dawns]       # Print winners, revisions (with notes), and pending counts
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

STATE_DIR = Path.home() / ".local/state/vertex-sprint"
MANIFEST_DIR = STATE_DIR / "manifests"
REVIEWS_PATH = STATE_DIR / "reviews.json"
EVENTS_PATH = STATE_DIR / "review_events.jsonl"

VALID_PROJECTS = ("18-dawns", "k-squared", "overripe")
PROJECT_PREFIX = {
    "18-dawns": "18D",
    "k-squared": "K2",
    "overripe": "OVR",
}


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_manifest(project: str) -> Dict[str, Any]:
    path = MANIFEST_DIR / f"{project}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"project": project, "updated_at": _now_iso(), "assets": []}


def save_manifest(project: str, data: Dict[str, Any]) -> Path:
    data["updated_at"] = _now_iso()
    path = MANIFEST_DIR / f"{project}.json"
    _atomic_write_json(path, data)
    return path


def load_reviews() -> Dict[str, Dict[str, Any]]:
    if REVIEWS_PATH.exists():
        return json.loads(REVIEWS_PATH.read_text(encoding="utf-8"))
    return {}


def save_review(
    asset_id: str,
    variant_id: str,
    status: str,
    note: str = "",
    project: str = "",
) -> Dict[str, Any]:
    if status not in ("pending", "winner", "approved", "revise", "rejected"):
        raise ValueError(f"Invalid status: {status}")
    reviews = load_reviews()

    # Enforce at most one canonical winner per Asset ID (demote prior winner -> approved).
    if status == "winner":
        for vid, rec in reviews.items():
            if vid != variant_id and rec.get("asset_id") == asset_id and rec.get("status") == "winner":
                rec["status"] = "approved"
                rec["updated_at"] = _now_iso()

    entry = {
        "asset_id": asset_id,
        "variant_id": variant_id,
        "project": project,
        "status": status,
        "note": note,
        "updated_at": _now_iso(),
    }
    reviews[variant_id] = entry
    _atomic_write_json(REVIEWS_PATH, reviews)

    EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVENTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def register_variant(
    *,
    project: str,
    asset_id: str,
    category: str,
    name: str,
    path: str,
    series: str = "",
    label: str = "",
    variant: Optional[str] = None,
    kind: str = "image",
    frames: int = 1,
    fps: int = 8,
    model: str = "gemini-nano-banana-3-2k",
    cost_usd: float = 0.0504,
    prompt: str = "",
    tags: Optional[List[str]] = None,
    external_url: str = "",
    svg_path: str = "",
    default_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Idempotently register an asset and variant by file path or variant_id."""
    if project not in VALID_PROJECTS:
        raise ValueError(f"project must be one of {VALID_PROJECTS}")
    abs_path = str(Path(path).resolve())
    data = load_manifest(project)
    assets: List[Dict[str, Any]] = data.setdefault("assets", [])

    asset = next((a for a in assets if a["id"] == asset_id), None)
    if asset is None:
        asset = {
            "id": asset_id,
            "project": project,
            "category": category,
            "name": name,
            "series": series,
            "tags": list(tags or []),
            "external_url": external_url,
            "variants": [],
        }
        assets.append(asset)
    else:
        if name:
            asset["name"] = name
        if series:
            asset["series"] = series
        if external_url:
            asset["external_url"] = external_url
        if tags:
            asset["tags"] = sorted(set(asset.get("tags", [])) | set(tags))

    variants: List[Dict[str, Any]] = asset.setdefault("variants", [])
    existing = next((v for v in variants if v.get("path") == abs_path), None)
    if variant:
        vid = f"{asset_id}-{variant}" if not variant.startswith(asset_id) else variant
        if existing is None:
            existing = next((v for v in variants if v.get("variant_id") == vid), None)
    else:
        if existing is not None:
            vid = existing["variant_id"]
        else:
            vid = f"{asset_id}-v{len(variants) + 1:02d}"

    width = height = 0
    if Path(abs_path).exists() and kind in ("image", "spritesheet"):
        try:
            from PIL import Image
            with Image.open(abs_path) as im:
                width, height = im.size
        except Exception:
            pass

    rec = {
        "variant_id": vid,
        "label": label or vid.rsplit("-", 1)[-1],
        "path": abs_path,
        "svg_path": str(Path(svg_path).resolve()) if svg_path else "",
        "kind": kind,
        "frames": int(frames),
        "fps": int(fps),
        "width": width,
        "height": height,
        "model": model,
        "cost_usd": round(float(cost_usd), 5),
        "prompt": prompt,
        "created_at": existing.get("created_at") if existing else _now_iso(),
    }
    if existing is not None:
        existing.update(rec)
    else:
        variants.append(rec)

    save_manifest(project, data)

    if default_status:
        reviews = load_reviews()
        if vid not in reviews:
            save_review(asset_id, vid, default_status, note="Seeded from existing approval", project=project)

    return rec


def load_all_enriched(project_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    reviews = load_reviews()
    projects = [project_filter] if project_filter in VALID_PROJECTS else list(VALID_PROJECTS)
    out: List[Dict[str, Any]] = []
    for proj in projects:
        m = load_manifest(proj)
        for asset in m.get("assets", []):
            enriched = dict(asset)
            enriched_vars = []
            for v in asset.get("variants", []):
                ev = dict(v)
                rev = reviews.get(v["variant_id"], {"status": "pending", "note": "", "updated_at": ""})
                ev["review"] = {
                    "status": rev.get("status", "pending"),
                    "note": rev.get("note", ""),
                    "updated_at": rev.get("updated_at", ""),
                }
                ev["exists"] = Path(v["path"]).exists()
                enriched_vars.append(ev)
            enriched["variants"] = enriched_vars
            out.append(enriched)
    return out


def bootstrap_existing_assets() -> Dict[str, int]:
    """Scan and register all already-generated 18-dawns, k-squared, and overripe assets."""
    counts = {"18-dawns": 0, "k-squared": 0, "overripe": 0}
    dawns_root = Path("/home/kchauhan/repos/18-dawns")

    # 1. 18 Dawns Characters (including Arjuna reference + Line Archer + Gate-0 cast!)
    arjuna_sheet = dawns_root / "art/characters/arjuna-dawn/nb3-v1/poses.png"
    if arjuna_sheet.exists():
        prompt_f = dawns_root / "art/characters/arjuna-dawn/nb3-v1/prompt.txt"
        register_variant(
            project="18-dawns",
            asset_id="18D-CHAR-ARJUNA",
            category="character",
            name="Arjuna (Reference Turnaround)",
            series="Hero & Movement Reference",
            path=str(arjuna_sheet),
            variant="v01",
            label="v01 — Canonical NB3 Turnaround",
            model="gemini-nano-banana-3-2k",
            cost_usd=0.0504,
            prompt=prompt_f.read_text(encoding="utf-8").strip()[:600] if prompt_f.exists() else "",
            tags=["hero", "canonical", "rgba"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
            default_status="winner",
        )
        counts["18-dawns"] += 1

    arjuna_moves = dawns_root / "art/pixel/practice-v1/moves-84.png"
    if arjuna_moves.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-ANIM-ARJUNA-PRACTICE",
            category="spritesheet",
            name="Arjuna Motion Atlas (84 px)",
            series="Hero & Movement Reference",
            path=str(arjuna_moves),
            variant="v01",
            label="v01 — 5-Dir Motion Atlas (84 px)",
            kind="image",
            model="pixelcore-imported",
            cost_usd=0.0,
            tags=["hero", "atlas", "84px"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/",
            default_status="approved",
        )
        counts["18-dawns"] += 1

    char_series = {
        "line-archer": ("Combat Archetypes", "winner"),
        "formation-guard": ("Combat Archetypes", None),
        "camp-soldier": ("Pandava Camp & Allies", None),
        "krishna": ("Pandava Camp & Allies", None),
        "bhishma": ("Bosses & Legends", None),
        "drona": ("Bosses & Legends", None),
        "karna": ("Bosses & Legends", None),
    }
    for char_dir in sorted((dawns_root / "art/characters").iterdir()):
        cfg_file = char_dir / "character.json"
        if not cfg_file.exists():
            continue
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        cid = char_dir.name
        series, def_st = char_series.get(cid, ("Cast", None))
        asset_id = f"18D-CHAR-{cid.upper()}"
        for clip_name, clip in (cfg.get("clips") or {}).items():
            png = char_dir / f"{clip_name}.png"
            if not png.exists():
                continue
            txt = char_dir / f"{clip_name}.txt"
            prompt_text = txt.read_text(encoding="utf-8").strip() if txt.exists() else cfg.get("identity", "")
            n_frames = len(clip.get("poses") or [1])
            register_variant(
                project="18-dawns",
                asset_id=asset_id if clip_name == "idle" else f"18D-ANIM-{cid.upper()}-{clip_name.upper()}",
                category="character" if clip_name == "idle" else "spritesheet",
                name=cfg.get("name", cid) if clip_name == "idle" else f"{cfg.get('name', cid)} — {clip_name}",
                series=series,
                path=str(png),
                variant="v01",
                label=f"v01 — {clip.get('view', 'Front right')} ({clip_name})",
                kind="spritesheet" if n_frames > 1 else "image",
                frames=n_frames,
                fps=8,
                model="gemini-nano-banana-3-2k",
                cost_usd=0.0504,
                prompt=prompt_text,
                tags=["humanoid", "rgba", clip_name, "gate-0"],
                external_url=f"https://yeti-cachy.llama-alnair.ts.net:8231/#roster/{cid}",
                default_status=def_st if clip_name == "idle" else None,
            )
            counts["18-dawns"] += 1

    # 18 Dawns POC backgrounds, concepts, and stacked props
    iso_dir = dawns_root / "art/poc/iso"
    for fname, aid, cat, title, series in [
        ("kurukshetra_iso_ground.png", "18D-BG-KURUKSHETRA-ISO", "background", "Kurukshetra Elevated Oblique Ground", "Battlefield Environments"),
        ("chariot_44_slices.png", "18D-PROP-CHARIOT-STACK", "prop", "War Chariot Sprite Stack (44 slices)", "Vehicles & Props"),
        ("silent_standard_slices.png", "18D-PROP-SILENT-STANDARD", "prop", "Silent Standard Sprite Stack", "Vehicles & Props"),
    ]:
        p = iso_dir / fname
        if p.exists():
            register_variant(
                project="18-dawns",
                asset_id=aid,
                category=cat,
                name=title,
                series=series,
                path=str(p),
                variant="v01",
                label="v01 — POC Baseline",
                model="gemini-nano-banana-3-2k",
                cost_usd=0.0504,
                tags=["poc", cat],
            )
            counts["18-dawns"] += 1

    for idx, fname in enumerate(["Generated image 1.png", "Generated image 1 (1).png"], start=1):
        p = dawns_root / fname
        if p.exists():
            register_variant(
                project="18-dawns",
                asset_id="18D-CONCEPT-KURUKSHETRA-KEYART",
                category="concept",
                name="Kurukshetra Battlefield Key Art",
                series="Concept Art & Key Art",
                path=str(p),
                variant=f"v{idx:02d}",
                label=f"v{idx:02d} — Key Art Study",
                model="reference",
                cost_usd=0.0,
                tags=["concept", "key-art", "souls-snyder"],
            )
            counts["18-dawns"] += 1

    # 2. K-Squared Spike Assets (SVG_LAYERING + RGBA Cutout)
    spike_dir = Path("/home/kchauhan/.gemini/antigravity-cli/brain/f9d291a8-6232-4895-99d2-fe15d35293ac/scratch/k2-nb3-spike")
    panch_png = spike_dir / "panchavati_layered_3.png"
    panch_svg = spike_dir / "panchavati_layered_2.svg"
    if panch_png.exists():
        register_variant(
            project="k-squared",
            asset_id="K2-SET-RAMAYANA-PANCHAVATI",
            category="set",
            name="Panchavati Empty Forest Cottage (Dusk)",
            series="Untold Valmiki Ramayana",
            path=str(panch_png),
            svg_path=str(panch_svg) if panch_svg.exists() else "",
            variant="v01",
            label="v01 — NB3 SVG_LAYERING (2 layers)",
            kind="svg" if panch_svg.exists() else "image",
            model="gemini-nano-banana-3-2k-svg",
            cost_usd=0.124,
            prompt="Pahari & Kangra Indian miniature painting; empty thatched forest cottage at Panchavati at dusk, overturned clay pot, crimson-ochre sunset.",
            tags=["pahari-miniature", "svg-layering", "16:9", "rama-fury"],
        )
        counts["k-squared"] += 1

    rama_rgba = spike_dir / "rama_medallion_rgba_0.png"
    if rama_rgba.exists():
        register_variant(
            project="k-squared",
            asset_id="K2-CAST-RAMAYANA-RAMA",
            category="cast",
            name="Rama — Grief & Cosmic Resolve (Medallion)",
            series="Untold Valmiki Ramayana",
            path=str(rama_rgba),
            variant="v01",
            label="v01 — Transparent RGBA Cutout",
            model="gemini-nano-banana-3-2k",
            cost_usd=0.06,
            prompt="Pahari & Mewar Indian miniature portrait of Prince Rama in devastated grief & resolve, gripping bow, isolated RGBA cutout.",
            tags=["pahari-miniature", "rgba", "cast-medallion", "rama-fury"],
        )
        counts["k-squared"] += 1

    # 3. Overripe 5-Style Gamification Grid
    scratch = Path("/home/kchauhan/.gemini/antigravity-cli/brain/f9d291a8-6232-4895-99d2-fe15d35293ac/scratch")
    grid_variants = [
        ("v01", "pixel-rpg (32-bit HD-2D)", scratch / "overripe-smoke-sync-out/stylized_frames/stylized_000000.png"),
        ("v02", "mythic-hades (Hand-inked Hades)", scratch / "overripe-style-grid/mythic-hades/stylized_frames/stylized_000000.png"),
        ("v03", "cozy-stardew (16-bit Cozy RPG)", scratch / "overripe-style-grid/cozy-stardew/stylized_frames/stylized_000000.png"),
        ("v04", "ps2-cover (Early-2000s Console)", scratch / "overripe-style-grid/ps2-cover/stylized_frames/stylized_000000.png"),
        ("v05", "trading-card (Full-bleed RPG Card)", scratch / "overripe-style-grid/trading-card/stylized_frames/stylized_000000.png"),
    ]
    for vcode, label, p in grid_variants:
        if p.exists():
            register_variant(
                project="overripe",
                asset_id="OVR-STYLE-GAMIFY-GRID-01",
                category="style",
                name="Gamification 5-Style Calibration Grid",
                series="Style Calibration",
                path=str(p),
                variant=vcode,
                label=f"{vcode} — {label}",
                model="gemini-nano-banana-3-2k",
                cost_usd=0.08,
                tags=["gamify", "style-grid", "nb3-2k"],
            )
            counts["overripe"] += 1

    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Asset Foundry CLI for Vertex AI sprint manifests.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap", help="Scan and register existing assets across 18-dawns, k-squared, and overripe.")

    p_reg = sub.add_parser("register", help="Register a generated asset variant.")
    p_reg.add_argument("--project", required=True, choices=VALID_PROJECTS)
    p_reg.add_argument("--id", dest="asset_id", required=True)
    p_reg.add_argument("--category", required=True)
    p_reg.add_argument("--name", required=True)
    p_reg.add_argument("--path", required=True)
    p_reg.add_argument("--series", default="")
    p_reg.add_argument("--variant", default=None)
    p_reg.add_argument("--label", default="")
    p_reg.add_argument("--kind", default="image", choices=("image", "spritesheet", "svg", "video"))
    p_reg.add_argument("--frames", type=int, default=1)
    p_reg.add_argument("--fps", type=int, default=8)
    p_reg.add_argument("--model", default="gemini-nano-banana-3-2k")
    p_reg.add_argument("--cost-usd", type=float, default=0.0504)
    p_reg.add_argument("--prompt", default="")
    p_reg.add_argument("--tags", default="")
    p_reg.add_argument("--external-url", default="")
    p_reg.add_argument("--svg-path", default="")

    p_q = sub.add_parser("queue", help="Print review summary (winners, revisions, pending).")
    p_q.add_argument("--project", default=None, choices=VALID_PROJECTS)

    args = ap.parse_args()
    if args.cmd == "bootstrap":
        res = bootstrap_existing_assets()
        print(json.dumps(res, indent=2))
    elif args.cmd == "register":
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        res = register_variant(
            project=args.project,
            asset_id=args.asset_id,
            category=args.category,
            name=args.name,
            path=args.path,
            series=args.series,
            variant=args.variant,
            label=args.label,
            kind=args.kind,
            frames=args.frames,
            fps=args.fps,
            model=args.model,
            cost_usd=args.cost_usd,
            prompt=args.prompt,
            tags=tags,
            external_url=args.external_url,
            svg_path=args.svg_path,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "queue":
        assets = load_all_enriched(args.project)
        summary = {"winners": [], "revisions": [], "approved": [], "pending_count": 0}
        for a in assets:
            for v in a["variants"]:
                st = v["review"]["status"]
                if st == "winner":
                    summary["winners"].append({"asset_id": a["id"], "variant_id": v["variant_id"], "path": v["path"]})
                elif st == "revise":
                    summary["revisions"].append({
                        "asset_id": a["id"], "variant_id": v["variant_id"],
                        "note": v["review"]["note"], "path": v["path"],
                    })
                elif st == "approved":
                    summary["approved"].append(v["variant_id"])
                elif st == "pending":
                    summary["pending_count"] += 1
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
