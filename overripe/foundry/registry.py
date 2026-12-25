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
import contextlib
import datetime
import fcntl
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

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


@contextlib.contextmanager
def _file_lock(lock_path: Path, *, shared: bool = False) -> Iterator[None]:
    """Acquire a cross-process sidecar `flock` lock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), mode)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _manifest_path(project: str) -> Path:
    return MANIFEST_DIR / f"{project}.json"


def _manifest_lock_path(project: str) -> Path:
    return MANIFEST_DIR / f"{project}.json.lock"


def _reviews_lock_path() -> Path:
    return REVIEWS_PATH.parent / "reviews.lock"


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
        ) as tmp_f:
            tmp_name = tmp_f.name
            tmp_f.write(payload)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _load_manifest_unlocked(project: str) -> Dict[str, Any]:
    path = _manifest_path(project)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"project": project, "updated_at": _now_iso(), "assets": []}


def _save_manifest_unlocked(project: str, data: Dict[str, Any]) -> Path:
    data["updated_at"] = _now_iso()
    path = _manifest_path(project)
    _atomic_write_json(path, data)
    return path


def load_manifest(project: str) -> Dict[str, Any]:
    with _file_lock(_manifest_lock_path(project), shared=True):
        return _load_manifest_unlocked(project)


def save_manifest(project: str, data: Dict[str, Any]) -> Path:
    with _file_lock(_manifest_lock_path(project), shared=False):
        return _save_manifest_unlocked(project, data)


def _load_reviews_unlocked() -> Dict[str, Dict[str, Any]]:
    if REVIEWS_PATH.exists():
        return json.loads(REVIEWS_PATH.read_text(encoding="utf-8"))
    return {}


def load_reviews() -> Dict[str, Dict[str, Any]]:
    with _file_lock(_reviews_lock_path(), shared=True):
        return _load_reviews_unlocked()


VALID_REVIEW_STATUSES = ("pending", "winner", "approved", "revise", "rejected")


def asset_approval_status(
    asset_id: str,
    reviews: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    accepted_statuses: Sequence[str] = ("winner", "approved"),
) -> Optional[Dict[str, Any]]:
    """Return the winning/approved review entry across *any* variant of `asset_id`.

    Avoids brittle hardcoded `-v01` lookups when `-v02` or higher is the approved variant.
    Prefers `"winner"` over `"approved"`, breaking ties by latest `updated_at`.
    """
    revs = load_reviews() if reviews is None else reviews
    matches = [
        rec for vid, rec in revs.items()
        if (rec.get("asset_id") == asset_id or vid.startswith(f"{asset_id}-"))
        and rec.get("status") in accepted_statuses
    ]
    if not matches:
        return None
    matches.sort(
        key=lambda r: (
            0 if r.get("status") == "winner" else 1,
            "" if not r.get("updated_at") else r["updated_at"],
        ),
        reverse=False,
    )
    winners = [m for m in matches if m.get("status") == "winner"]
    if winners:
        return max(winners, key=lambda r: r.get("updated_at") or "")
    return max(matches, key=lambda r: r.get("updated_at") or "")


def is_asset_approved(
    asset_id: str,
    reviews: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Return True when any variant of `asset_id` is marked `winner` or `approved`."""
    return asset_approval_status(asset_id, reviews=reviews) is not None


def _save_review_unlocked(
    reviews: Dict[str, Dict[str, Any]],
    asset_id: str,
    variant_id: str,
    status: str,
    note: str = "",
    project: str = "",
) -> Dict[str, Any]:
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid status: {status}")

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
    return entry


def save_review(
    asset_id: str,
    variant_id: str,
    status: str,
    note: str = "",
    project: str = "",
) -> Dict[str, Any]:
    with _file_lock(_reviews_lock_path(), shared=False):
        reviews = _load_reviews_unlocked()
        entry = _save_review_unlocked(reviews, asset_id, variant_id, status, note=note, project=project)
        _atomic_write_json(REVIEWS_PATH, reviews)
        EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(EVENTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry


def bulk_update_reviews(
    items: Sequence[Dict[str, str]],
    *,
    status: str = "approved",
    note: str = "",
    only_if_pending: bool = True,
) -> Dict[str, Any]:
    """Atomically apply a review status across many `(asset_id, variant_id, project)` items."""
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid status: {status}")
    updated: List[Dict[str, Any]] = []
    skipped = 0
    with _file_lock(_reviews_lock_path(), shared=False):
        reviews = _load_reviews_unlocked()
        for item in items:
            aid = str(item.get("asset_id") or "").strip()
            vid = str(item.get("variant_id") or "").strip()
            proj = str(item.get("project") or "").strip()
            if not aid or not vid:
                skipped += 1
                continue
            cur = reviews.get(vid, {}).get("status", "pending")
            if only_if_pending and cur != "pending":
                skipped += 1
                continue
            entry_note = item.get("note") if item.get("note") is not None else note
            if not entry_note and vid in reviews:
                entry_note = reviews[vid].get("note", "")
            updated.append(_save_review_unlocked(reviews, aid, vid, status, note=entry_note, project=proj))
        if updated:
            _atomic_write_json(REVIEWS_PATH, reviews)
            EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(EVENTS_PATH, "a", encoding="utf-8") as f:
                for entry in updated:
                    f.write(json.dumps(entry) + "\n")
    return {"updated": len(updated), "skipped": skipped, "entries": updated}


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
    playtest_url: str = "",
    svg_path: str = "",
    default_status: Optional[str] = None,
    pixel_art: Optional[bool] = None,
    parent_id: str = "",
    slot: str = "",
    derived_from: str = "",
) -> Dict[str, Any]:
    """Idempotently register an asset and variant by file path or variant_id."""
    if project not in VALID_PROJECTS:
        raise ValueError(f"project must be one of {VALID_PROJECTS}")
    abs_path = str(Path(path).resolve())

    width = height = 0
    if Path(abs_path).exists() and kind in ("image", "spritesheet"):
        try:
            from PIL import Image
            with Image.open(abs_path) as im:
                width, height = im.size
        except Exception:
            pass

    def _var_sort_key(v: Dict[str, Any]):
        tail = v.get("variant_id", "").rsplit("-", 1)[-1]
        m = re.match(r"^([a-zA-Z]*)(\d+)$", tail)
        return (m.group(1), int(m.group(2)), tail) if m else ("~", 0, tail)

    with _file_lock(_manifest_lock_path(project), shared=False):
        data = _load_manifest_unlocked(project)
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
                "playtest_url": playtest_url,
                "parent_id": parent_id,
                "slot": slot,
                "derived_from": derived_from,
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
            if playtest_url:
                asset["playtest_url"] = playtest_url
            if parent_id:
                asset["parent_id"] = parent_id
            if slot:
                asset["slot"] = slot
            if derived_from:
                asset["derived_from"] = derived_from
            if tags:
                asset["tags"] = sorted(set(asset.get("tags", [])) | set(tags))

        variants: List[Dict[str, Any]] = asset.setdefault("variants", [])
        if variant:
            vid = f"{asset_id}-{variant}" if not variant.startswith(asset_id) else variant
            existing = next((v for v in variants if v.get("variant_id") == vid), None)
            if existing is None:
                existing = next((v for v in variants if v.get("path") == abs_path), None)
        else:
            existing = next((v for v in variants if v.get("path") == abs_path), None)
            if existing is not None:
                vid = existing["variant_id"]
            else:
                vid = f"{asset_id}-v{len(variants) + 1:02d}"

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
        if playtest_url:
            rec["playtest_url"] = playtest_url
        if pixel_art is not None:
            rec["pixel_art"] = bool(pixel_art)
        if existing is not None:
            existing.update(rec)
        else:
            variants.append(rec)

        variants.sort(key=_var_sort_key)
        _save_manifest_unlocked(project, data)

    if default_status:
        with _file_lock(_reviews_lock_path(), shared=False):
            reviews = _load_reviews_unlocked()
            if vid not in reviews:
                entry = _save_review_unlocked(
                    reviews,
                    asset_id,
                    vid,
                    default_status,
                    note="Seeded from existing approval",
                    project=project,
                )
                _atomic_write_json(REVIEWS_PATH, reviews)
                EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(EVENTS_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")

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
            def _vkey(v: Dict[str, Any]):
                tail = v.get("variant_id", "").rsplit("-", 1)[-1]
                m = re.match(r"^([a-zA-Z]*)(\d+)$", tail)
                return (m.group(1), int(m.group(2)), tail) if m else ("~", 0, tail)

            enriched_vars.sort(key=_vkey)
            enriched["variants"] = enriched_vars
            out.append(enriched)
    return _attach_inferred_lineage(out)


def _infer_parent_and_slot(asset: Dict[str, Any], known_ids: Dict[str, Dict[str, Any]]) -> tuple[str, str, str]:
    """Infer hierarchical parent_id, slot, and derived_from when not explicitly recorded."""
    pid = asset.get("parent_id") or ""
    slot = asset.get("slot") or ""
    derived = asset.get("derived_from") or ""
    aid = asset["id"]

    if pid and pid in known_ids:
        return pid, slot or asset.get("category", "child"), derived

    if aid.startswith("18D-ANIM-"):
        rest = aid[len("18D-ANIM-"):]
        best_char = ""
        for kid in known_ids:
            if kid.startswith("18D-CHAR-"):
                slug = kid[len("18D-CHAR-"):]
                if rest == slug or rest.startswith(slug + "-"):
                    if len(slug) > len(best_char):
                        best_char = slug
        if best_char:
            clip = rest[len(best_char):].lstrip("-").lower() or "anim"
            parent = f"18D-CHAR-{best_char}"
            return parent, slot or f"anim:{clip}", derived or f"{parent}-v01"

    if aid.startswith("18D-VAR-"):
        slug = aid[len("18D-VAR-"):]
        parent = f"18D-CHAR-{slug}"
        if parent in known_ids:
            return parent, slot or "variations", derived

    for suffix, default_slot in (("-VARIANTS", "variations"), ("-MOODS", "moods"), ("-SCENES", "scenes")):
        if aid.endswith(suffix):
            cand = aid[: -len(suffix)]
            if cand in known_ids:
                return cand, slot or default_slot, derived or f"{cand}-v01"

    if aid.startswith("OVR-LOGAN-") and aid != "OVR-LOGAN-STYLE-GRID":
        if "OVR-LOGAN-STYLE-GRID" in known_ids:
            clip = aid[len("OVR-LOGAN-"):].lower()
            return "OVR-LOGAN-STYLE-GRID", slot or clip, derived

    return "", slot, derived



def _load_18dawns_code_map() -> Dict[str, str]:
    """Read FromSoft-style codes (cXXXX, cXXXX_aXXX, wpXXXX, vXXXX, oXXXX, mXX_YY, lXX_YY, kXXXX) from 18-dawns/art/inventory.json."""
    inv_path = Path("/home/kchauhan/repos/18-dawns/art/inventory.json")
    if not inv_path.exists():
        return {}
    try:
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cmap: Dict[str, str] = {}
    for c in inv.get("characters", []):
        if c.get("foundry_id"):
            cmap[c["foundry_id"]] = c["code"]
        if c.get("var_foundry_id"):
            cmap[c["var_foundry_id"]] = f"{c['code']}_var"
        for a in c.get("animations", []):
            fid = a.get("foundry_id")
            if fid and fid not in cmap:
                cmap[fid] = a["code"]
    for w in inv.get("world", []):
        if w.get("foundry_id"):
            cmap[w["foundry_id"]] = w["code"]
        for ef in w.get("extra_foundry_ids", []):
            cmap.setdefault(ef, w["code"])
    for l in inv.get("lore", []):
        if l.get("foundry_id"):
            cmap.setdefault(l["foundry_id"], l["code"])
    return cmap

def _attach_inferred_lineage(assets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    known = {a["id"]: a for a in assets}
    code_map = _load_18dawns_code_map()
    for a in assets:
        pid, slot, derived = _infer_parent_and_slot(a, known)
        a["parent_id"] = pid
        a["slot"] = slot
        a["derived_from"] = derived
        a["lineage_path"] = f"{pid} › {slot}" if pid else a["id"]
        if not a.get("code") and a["id"] in code_map:
            a["code"] = code_map[a["id"]]
    return assets


def build_tree(project_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Build hierarchical root entities with nested children (variations, animations, moods) and roll-up counts."""
    assets = load_all_enriched(project_filter)
    by_id = {a["id"]: dict(a) for a in assets}
    children_map: Dict[str, List[Dict[str, Any]]] = {aid: [] for aid in by_id}
    roots: List[Dict[str, Any]] = []

    for a in assets:
        node = by_id[a["id"]]
        pid = node.get("parent_id") or ""
        if pid and pid in by_id and pid != node["id"]:
            children_map[pid].append(node)
        else:
            roots.append(node)

    def _slot_order(child: Dict[str, Any]):
        sl = child.get("slot") or ""
        if sl == "variations":
            return (0, 0, sl, child["id"])
        if sl.startswith("anim:"):
            pref = {"anim:practice": 1, "anim:breath": 2, "anim:walk": 3, "anim:brace": 4, "anim:cue": 5, "anim:thrust": 6, "anim:release": 7, "anim:counsel": 8, "anim:salute": 9, "anim:hurt": 10, "anim:death": 11}
            return (1, pref.get(sl, 50), sl, child["id"])
        return (2, 0, sl, child["id"])

    out: List[Dict[str, Any]] = []
    for r in roots:
        kids = sorted(children_map.get(r["id"], []), key=_slot_order)
        all_vars = list(r.get("variants", []))
        for c in kids:
            all_vars.extend(c.get("variants", []))
        stats = {
            "base_variants": len(r.get("variants", [])),
            "child_count": len(kids),
            "anim_count": sum(1 for c in kids if (c.get("slot") or "").startswith("anim:")),
            "var_groups": sum(1 for c in kids if (c.get("slot") or "") in ("variations", "moods", "scenes")),
            "total_variants": len(all_vars),
            "winners": sum(1 for v in all_vars if v.get("review", {}).get("status") == "winner"),
            "approved": sum(1 for v in all_vars if v.get("review", {}).get("status") == "approved"),
            "revisions": sum(1 for v in all_vars if v.get("review", {}).get("status") == "revise"),
            "pending": sum(1 for v in all_vars if v.get("review", {}).get("status", "pending") == "pending"),
        }
        r["children"] = kids
        r["stats"] = stats
        out.append(r)
    return out


def format_tree_text(project_filter: Optional[str] = None) -> str:
    roots = build_tree(project_filter)
    lines: List[str] = []
    cur_proj = None
    for r in roots:
        if r["project"] != cur_proj:
            cur_proj = r["project"]
            lines.append(f"\n=== {cur_proj.upper()} ===")
        st = r["stats"]
        badge = f"base:{st['base_variants']}v"
        if st["child_count"]:
            badge += f" | children:{st['child_count']} (anims:{st['anim_count']}) | total:{st['total_variants']}v"
        if st["winners"]:
            badge += f" | ★{st['winners']}"
        if st["revisions"]:
            badge += f" | ↻{st['revisions']}"
        lines.append(f"  {r['id']}  [{r.get('series') or r['category']}]  ({badge})")
        for c in r["children"]:
            derived = f" <- {c['derived_from']}" if c.get("derived_from") else ""
            lines.append(f"    ├─ [{c.get('slot') or c['category']}] {c['id']} ({len(c.get('variants', []))}v{derived})")
    return "\n".join(lines).lstrip()


def bootstrap_existing_assets() -> Dict[str, int]:
    """Scan and register all already-generated 18-dawns, k-squared, and overripe assets."""
    counts = {"18-dawns": 0, "k-squared": 0, "overripe": 0}
    dawns_root = Path("/home/kchauhan/repos/18-dawns")

    # 1. 18 Dawns Pixel-Art Assets (Canonical 84px Arjuna Sash Build + Palette-Quantized Cast + Animations)
    from overripe.foundry.pixel_previews import build_18dawns_pixel_previews

    px = build_18dawns_pixel_previews(dawns_root=dawns_root)

    # Canonical Arjuna (Settled 84px Pixel Art — Sash / wind build)
    arjuna_turn_gif = px.get("arjuna_turn_gif")
    arjuna_turn_strip = px.get("arjuna_turn_strip")
    arjuna_turn_all = dawns_root / "art/pixel/practice-v1/turn-84.png"
    arjuna_raw = dawns_root / "art/characters/arjuna-dawn/nb3-v1/poses.png"
    prompt_f = dawns_root / "art/characters/arjuna-dawn/nb3-v1/prompt.txt"
    arjuna_prompt = prompt_f.read_text(encoding="utf-8").strip()[:600] if prompt_f.exists() else ""

    if arjuna_turn_gif and arjuna_turn_gif.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-CHAR-ARJUNA",
            category="character",
            name="Arjuna (Canonical 84px Pixel Art — Sash Build)",
            series="Hero & Movement Reference",
            path=str(arjuna_turn_gif),
            variant="v01",
            label="v01 — Settled 84px Pixel Turnaround (Sash Build)",
            model="pixelcore-84px",
            cost_usd=0.0,
            prompt="Settled canonical 84px pixelated Arjuna (Sash / wind build) quantized to the 44-color Kurukshetra field palette.",
            tags=["hero", "canonical", "pixel-art", "84px", "rgba"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
            default_status="winner",
            pixel_art=True,
        )
        counts["18-dawns"] += 1
    if arjuna_turn_strip and arjuna_turn_strip.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-CHAR-ARJUNA",
            category="character",
            name="Arjuna (Canonical 84px Pixel Art — Sash Build)",
            series="Hero & Movement Reference",
            path=str(arjuna_turn_strip),
            variant="v02",
            label="v02 — 84px 4-Dir Turnaround Strip (Sash)",
            kind="spritesheet",
            frames=4,
            fps=3,
            model="pixelcore-84px",
            cost_usd=0.0,
            tags=["hero", "canonical", "pixel-art", "84px"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
            pixel_art=True,
        )
        counts["18-dawns"] += 1
    if arjuna_turn_all.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-CHAR-ARJUNA",
            category="character",
            name="Arjuna (Canonical 84px Pixel Art — Sash Build)",
            series="Hero & Movement Reference",
            path=str(arjuna_turn_all),
            variant="v03",
            label="v03 — 4-Build Pixel Comparison (Orig/Lean/Prince/Sash)",
            model="pixelcore-84px",
            cost_usd=0.0,
            tags=["hero", "pixel-art", "84px"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
            pixel_art=True,
        )
        counts["18-dawns"] += 1
    if arjuna_raw.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-CHAR-ARJUNA",
            category="character",
            name="Arjuna (Canonical 84px Pixel Art — Sash Build)",
            series="Hero & Movement Reference",
            path=str(arjuna_raw),
            variant="v04",
            label="v04 — Legacy Raw 2K NB3 Source (pre-pixelization)",
            model="gemini-nano-banana-3-2k",
            cost_usd=0.0504,
            prompt=arjuna_prompt,
            tags=["hero", "source-ref"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
            pixel_art=False,
        )
        counts["18-dawns"] += 1

    # Arjuna Settled 84px Pixel Animations (Walk, Sprint, Jump, Ready, Brake + full atlas)
    arjuna_anim_variants = [
        ("v01", "arjuna_walk_profile_gif", "v01 — Walk Cycle (Profile · 6f · 84px Pixel)", "approved"),
        ("v02", "arjuna_walk_near_gif", "v02 — Walk Cycle (Near 3/4 · 6f · 84px Pixel)", None),
        ("v03", "arjuna_sprint_profile_gif", "v03 — Sprint Cycle (Profile · 6f · 84px Pixel)", None),
        ("v04", "arjuna_jump_profile_gif", "v04 — Jump Arc (Profile · 7f · 84px Pixel)", None),
        ("v05", "arjuna_ready_near_gif", "v05 — Combat Ready Stance (Near 3/4 · 4f · 84px)", None),
        ("v06", "arjuna_brake_profile_gif", "v06 — Braking Slide (Profile · 4f · 84px)", None),
    ]
    for vcode, key, vlabel, def_st in arjuna_anim_variants:
        p = px.get(key)
        if p and p.exists():
            register_variant(
                project="18-dawns",
                asset_id="18D-ANIM-ARJUNA-PRACTICE",
                category="spritesheet",
                name="Arjuna Settled Pixel Animations (84px Sash)",
                series="Hero & Movement Reference",
                path=str(p),
                variant=vcode,
                label=vlabel,
                kind="image",
                model="pixelcore-84px",
                cost_usd=0.0,
                tags=["hero", "pixel-art", "84px", "animated"],
                external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
                default_status=def_st,
                pixel_art=True,
                parent_id="18D-CHAR-ARJUNA",
                slot="anim:practice",
                derived_from="18D-CHAR-ARJUNA-v01",
            )
            counts["18-dawns"] += 1

    arjuna_moves = dawns_root / "art/pixel/practice-v1/moves-84.png"
    if arjuna_moves.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-ANIM-ARJUNA-PRACTICE",
            category="spritesheet",
            name="Arjuna Settled Pixel Animations (84px Sash)",
            series="Hero & Movement Reference",
            path=str(arjuna_moves),
            variant="v07",
            label="v07 — Full 32-Row 5-Dir Motion Atlas (84px)",
            kind="image",
            model="pixelcore-84px",
            cost_usd=0.0,
            tags=["hero", "atlas", "pixel-art", "84px"],
            external_url="https://yeti-cachy.llama-alnair.ts.net:8231/practice.html",
            pixel_art=True,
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
        "bhima": ("Pandava Camp & Allies", None),
        "yudhishthira": ("Pandava Camp & Allies", None),
        "abhimanyu": ("Pandava Camp & Allies", None),
        "shikhandi": ("Pandava Camp & Allies", None),
        "chariot-commander": ("Combat Archetypes", None),
        "cook": ("Pandava Camp & Allies", None),
        "ashwatthama": ("Bosses & Legends", None),
        "duryodhana": ("Bosses & Legends", None),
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
            aid = asset_id if clip_name == "idle" else f"18D-ANIM-{cid.upper()}-{clip_name.upper()}"
            cat = "character" if clip_name == "idle" else "spritesheet"
            disp_name = (
                f"{cfg.get('name', cid)} (84px Pixel)"
                if clip_name == "idle"
                else f"{cfg.get('name', cid)} — {clip_name} (84px Pixel)"
            )
            ext_url = f"https://yeti-cachy.llama-alnair.ts.net:8231/#roster/{cid}"

            if clip_name == "idle":
                px_idle = px.get(f"char_{cid}_idle")
                if px_idle and px_idle.exists():
                    register_variant(
                        project="18-dawns",
                        asset_id=aid,
                        category=cat,
                        name=disp_name,
                        series=series,
                        path=str(px_idle),
                        variant="v01",
                        label=f"v01 — 84px Pixel Game Sprite ({clip.get('view', 'Front right')})",
                        kind="image",
                        model="pixelcore-84px (from nb3-2k)",
                        cost_usd=0.0504,
                        prompt=prompt_text,
                        tags=["humanoid", "pixel-art", "84px", "rgba", "gate-0"],
                        external_url=ext_url,
                        default_status=def_st,
                        pixel_art=True,
                    )
                    counts["18-dawns"] += 1
                    register_variant(
                        project="18-dawns",
                        asset_id=aid,
                        category=cat,
                        name=disp_name,
                        series=series,
                        path=str(png),
                        variant="v02",
                        label="v02 — Raw 2K NB3 Source (pre-pixelization)",
                        kind="image",
                        model="gemini-nano-banana-3-2k",
                        cost_usd=0.0,
                        prompt=prompt_text,
                        tags=["humanoid", "source-ref", "gate-0"],
                        external_url=ext_url,
                        pixel_art=False,
                    )
                    counts["18-dawns"] += 1
                else:
                    register_variant(
                        project="18-dawns",
                        asset_id=aid,
                        category=cat,
                        name=cfg.get("name", cid),
                        series=series,
                        path=str(png),
                        variant="v01",
                        label=f"v01 — {clip.get('view', 'Front right')} ({clip_name})",
                        kind="image",
                        model="gemini-nano-banana-3-2k",
                        cost_usd=0.0504,
                        prompt=prompt_text,
                        tags=["humanoid", "rgba", clip_name, "gate-0"],
                        external_url=ext_url,
                        default_status=def_st,
                        pixel_art=False,
                    )
                    counts["18-dawns"] += 1
            else:
                px_gif = px.get(f"char_{cid}_{clip_name}_gif")
                px_strip = px.get(f"char_{cid}_{clip_name}_strip")
                if px_gif and px_gif.exists():
                    register_variant(
                        project="18-dawns",
                        asset_id=aid,
                        category=cat,
                        name=disp_name,
                        series=series,
                        path=str(px_gif),
                        variant="v01",
                        label=f"v01 — 84px Pixel Animation ({n_frames}f · 60Hz game timing)",
                        kind="image",
                        model="pixelcore-84px (from nb3-2k)",
                        cost_usd=0.0504,
                        prompt=prompt_text,
                        tags=["humanoid", "pixel-art", "84px", "animated", clip_name],
                        external_url=ext_url,
                        pixel_art=True,
                        parent_id=asset_id,
                        slot=f"anim:{clip_name}",
                        derived_from=f"{asset_id}-v01",
                    )
                    counts["18-dawns"] += 1
                if px_strip and px_strip.exists():
                    register_variant(
                        project="18-dawns",
                        asset_id=aid,
                        category=cat,
                        name=disp_name,
                        series=series,
                        path=str(px_strip),
                        variant="v02",
                        label=f"v02 — 84px Pixel Sprite Strip ({n_frames}f)",
                        kind="spritesheet",
                        frames=n_frames,
                        fps=8,
                        model="pixelcore-84px",
                        cost_usd=0.0,
                        prompt=prompt_text,
                        tags=["humanoid", "pixel-art", "84px", clip_name],
                        external_url=ext_url,
                        pixel_art=True,
                    )
                    counts["18-dawns"] += 1
                register_variant(
                    project="18-dawns",
                    asset_id=aid,
                    category=cat,
                    name=disp_name,
                    series=series,
                    path=str(png),
                    variant="v03" if (px_gif and px_gif.exists()) else "v01",
                    label=f"v03 — Raw 2K NB3 Source Strip ({n_frames}f, pre-pixelization)" if (px_gif and px_gif.exists()) else f"v01 — {clip_name}",
                    kind="spritesheet" if n_frames > 1 else "image",
                    frames=n_frames,
                    fps=8,
                    model="gemini-nano-banana-3-2k",
                    cost_usd=0.0 if (px_gif and px_gif.exists()) else 0.0504,
                    prompt=prompt_text,
                    tags=["humanoid", "source-ref", clip_name],
                    external_url=ext_url,
                    pixel_art=False,
                )
                counts["18-dawns"] += 1

    # 18 Dawns Pixel Field Environments & Stacked Props (pixel-first + POC refs)
    field_dir = dawns_root / "art/pixel/field-v1"
    iso_dir = dawns_root / "art/poc/iso"
    for px_file, poc_file, aid, cat, title, series in [
        (field_dir / "ground.png", iso_dir / "kurukshetra_iso_ground.png", "18D-BG-KURUKSHETRA-ISO", "background", "Kurukshetra Field Ground (Pixel)", "Battlefield Environments"),
        (field_dir / "chariot.png", iso_dir / "chariot_44_slices.png", "18D-PROP-CHARIOT-STACK", "prop", "War Chariot Sprite Stack (Pixel)", "Vehicles & Props"),
        (None, iso_dir / "silent_standard_slices.png", "18D-PROP-SILENT-STANDARD", "prop", "Silent Standard Sprite Stack", "Vehicles & Props"),
    ]:
        if px_file and px_file.exists():
            register_variant(
                project="18-dawns",
                asset_id=aid,
                category=cat,
                name=title,
                series=series,
                path=str(px_file),
                variant="v01",
                label="v01 — Pixel Field-v1 Game Asset",
                model="pixelcore",
                cost_usd=0.0,
                tags=["pixel-art", "field-v1", cat],
                pixel_art=True,
            )
            counts["18-dawns"] += 1
        if poc_file and poc_file.exists():
            vcode = "v02" if (px_file and px_file.exists()) else "v01"
            register_variant(
                project="18-dawns",
                asset_id=aid,
                category=cat,
                name=title,
                series=series,
                path=str(poc_file),
                variant=vcode,
                label=f"{vcode} — Raw POC Source",
                model="gemini-nano-banana-3-2k",
                cost_usd=0.0504,
                tags=["poc", cat],
                pixel_art=False,
            )
            counts["18-dawns"] += 1

    field_review = field_dir / "review.png"
    if field_review.exists():
        register_variant(
            project="18-dawns",
            asset_id="18D-BG-KURUKSHETRA-ISO",
            category="background",
            name="Kurukshetra Field Ground (Pixel)",
            series="Battlefield Environments",
            path=str(field_review),
            variant="v03",
            label="v03 — Field-v1 Live Scene Composition (Arjuna + Chariot)",
            model="pixelcore",
            cost_usd=0.0,
            tags=["pixel-art", "field-v1", "scene-comp"],
            pixel_art=True,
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
                label=f"v{idx:02d} — Key Art Study (Painterly Concept)",
                model="reference",
                cost_usd=0.0,
                tags=["concept", "key-art", "souls-snyder"],
                pixel_art=False,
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

    w1_k2 = STATE_DIR / "outputs/k-squared/wave1-hero"
    for slug, title in [
        ("LAKSHMANA", "Lakshmana — Fierce Devotion (Medallion)"),
        ("SITA", "Sita — Quiet Resolve (Medallion)"),
        ("RAVANA", "Ravana — Ten-Crowned Scholar King (Medallion)"),
    ]:
        fp = w1_k2 / f"K2-CAST-RAMAYANA-{slug}-RGBA-v01.png"
        if fp.exists():
            register_variant(
                project="k-squared",
                asset_id=f"K2-CAST-RAMAYANA-{slug}",
                category="cast",
                name=title,
                series="Untold Valmiki Ramayana",
                path=str(fp),
                variant="v01",
                label="v01 — 2K Native RGBA Medallion",
                model="gemini-nano-banana-3-2k",
                cost_usd=0.065,
                tags=["pahari-miniature", "rgba", "cast-medallion", "2k"],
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


def _infer_project_from_id(asset_id: str) -> Optional[str]:
    upper = (asset_id or "").upper()
    for proj, pref in PROJECT_PREFIX.items():
        if upper.startswith(f"{pref}-"):
            return proj
    return None


def _infer_category_from_id(asset_id: str) -> str:
    parts = (asset_id or "").upper().split("-")
    if len(parts) >= 2:
        tok = parts[1].lower()
        mapping = {
            "char": "character",
            "anim": "spritesheet",
            "bg": "background",
            "var": "character",
            "set": "set",
            "cast": "cast",
            "prop": "prop",
            "concept": "concept",
            "style": "style",
            "logan": "video",
            "photo": "photo",
            "lore": "lore",
            "brand": "brand",
        }
        return mapping.get(tok, tok)
    return "image"


def query_assets(
    *,
    project: Optional[str] = None,
    asset_id: Optional[str] = None,
    category: Optional[str] = None,
    status: Optional[str] = None,
    tag: Optional[str] = None,
    wave: Optional[str] = None,
    search: Optional[str] = None,
    reviewed: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Return normalized, filterable Asset Foundry records with any-variant approval state."""
    reviews = load_reviews()
    assets = load_all_enriched(project)
    needle = (search or "").strip().lower()
    tag_l = (tag or "").strip().lower()
    wave_l = (wave or "").strip().lower()
    cat_l = (category or "").strip().lower()
    st_l = (status or "").strip().lower()

    results: List[Dict[str, Any]] = []
    for a in assets:
        if asset_id and a["id"] != asset_id:
            continue
        if cat_l and (a.get("category") or "").lower() != cat_l:
            continue
        tags_lower = [str(t).lower() for t in (a.get("tags") or [])]
        if tag_l and tag_l not in tags_lower:
            continue
        if wave_l and wave_l not in tags_lower:
            continue

        matched_vars: List[Dict[str, Any]] = []
        for v in a.get("variants", []):
            vst = (v.get("review") or {}).get("status", "pending")
            if st_l:
                if st_l == "reviewed" and vst == "pending":
                    continue
                if st_l == "unreviewed" and vst != "pending":
                    continue
                if st_l not in ("reviewed", "unreviewed", "all") and vst != st_l:
                    continue
            if reviewed is True and vst == "pending":
                continue
            if reviewed is False and vst != "pending":
                continue
            if needle:
                hay = " ".join(
                    str(x or "")
                    for x in (
                        a.get("id"), a.get("name"), a.get("series"), a.get("category"),
                        " ".join(a.get("tags") or []), v.get("variant_id"), v.get("label"),
                        v.get("prompt"), (v.get("review") or {}).get("note"),
                    )
                ).lower()
                if needle not in hay:
                    continue
            matched_vars.append(v)

        if not matched_vars:
            continue

        approval = asset_approval_status(a["id"], reviews=reviews)
        results.append({
            "asset_id": a["id"],
            "id": a["id"],
            "project": a["project"],
            "category": a.get("category", ""),
            "name": a.get("name", ""),
            "series": a.get("series", ""),
            "tags": a.get("tags", []),
            "parent_id": a.get("parent_id", ""),
            "slot": a.get("slot", ""),
            "derived_from": a.get("derived_from", ""),
            "external_url": a.get("external_url", ""),
            "playtest_url": a.get("playtest_url", ""),
            "approved_any_variant": approval is not None,
            "asset_status": approval["status"] if approval else (
                "revise" if any((v.get("review") or {}).get("status") == "revise" for v in a.get("variants", []))
                else "pending"
            ),
            "winner_variant_id": next(
                (v["variant_id"] for v in a.get("variants", []) if (v.get("review") or {}).get("status") == "winner"),
                None,
            ),
            "approved_variant_id": approval["variant_id"] if approval else None,
            "variants": matched_vars,
        })
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Asset Foundry CLI for Vertex AI sprint manifests.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap", help="Scan and register existing assets across 18-dawns, k-squared, and overripe.")

    p_reg = sub.add_parser("register", help="Register a generated asset variant.")
    p_reg.add_argument("--project", default=None, choices=VALID_PROJECTS, help="Project (inferred from ID prefix if omitted).")
    p_reg.add_argument("--id", "--asset-id", dest="asset_id", required=True)
    p_reg.add_argument("--category", default=None, help="Category (inferred from ID token if omitted).")
    p_reg.add_argument("--name", default=None, help="Human title (defaults to asset ID if omitted).")
    p_reg.add_argument("--path", "--file", "--image", dest="path", required=True)
    p_reg.add_argument("--series", default="")
    p_reg.add_argument("--variant", default=None)
    p_reg.add_argument("--label", default="")
    p_reg.add_argument("--kind", default="image", choices=("image", "spritesheet", "svg", "video"))
    p_reg.add_argument("--frames", type=int, default=1)
    p_reg.add_argument("--fps", type=int, default=8)
    p_reg.add_argument("--model", default="gemini-nano-banana-3-2k")
    p_reg.add_argument("--cost-usd", "--cost", dest="cost_usd", type=float, default=0.0504)
    p_reg.add_argument("--prompt", default="")
    p_reg.add_argument("--prompt-file", default=None)
    p_reg.add_argument("--tags", action="append", default=[], help="Comma-separated or repeatable tags.")
    p_reg.add_argument("--external-url", default="")
    p_reg.add_argument("--playtest-url", default="")
    p_reg.add_argument("--svg-path", default="")
    p_reg.add_argument("--parent-id", default="")
    p_reg.add_argument("--slot", default="")
    p_reg.add_argument("--derived-from", default="")
    p_reg.add_argument("--status", default=None, choices=VALID_REVIEW_STATUSES, help="Optional initial review status.")
    p_reg.add_argument("--note", default="", help="Optional review note (when --status is set).")

    p_q = sub.add_parser("queue", help="Print review summary (winners, revisions, pending).")
    p_q.add_argument("--project", default=None, choices=VALID_PROJECTS)

    p_qry = sub.add_parser("query", help="Query manifests and review states with normalized JSON output.")
    p_qry.add_argument("--project", default=None, choices=VALID_PROJECTS)
    p_qry.add_argument("--asset-id", "--id", dest="asset_id", default=None)
    p_qry.add_argument("--category", default=None)
    p_qry.add_argument("--status", default=None, choices=(*VALID_REVIEW_STATUSES, "reviewed", "unreviewed", "all"))
    p_qry.add_argument("--tag", default=None)
    p_qry.add_argument("--wave", default=None)
    p_qry.add_argument("--search", "-q", default=None)
    rev_grp = p_qry.add_mutually_exclusive_group()
    rev_grp.add_argument("--reviewed", action="store_true", help="Only reviewed variants (non-pending).")
    rev_grp.add_argument("--unreviewed", action="store_true", help="Only unreviewed/pending variants.")
    p_qry.add_argument("--json", dest="as_json", action="store_true", default=True, help="Output JSON (default).")

    p_mr = sub.add_parser("mark-reviewed", help="Bulk mark matching pending variants as reviewed/approved.")
    p_mr.add_argument("--project", default=None, choices=VALID_PROJECTS)
    p_mr.add_argument("--wave", default=None, help="Tag/wave name to mark reviewed.")
    p_mr.add_argument("--status", default="approved", choices=VALID_REVIEW_STATUSES)
    p_mr.add_argument("--note", default="")
    p_mr.add_argument("--include-reviewed", action="store_true", help="Overwrite non-pending variants too.")

    p_t = sub.add_parser("tree", help="Print hierarchical entity -> variations -> animations tree.")
    p_t.add_argument("--project", default=None, choices=VALID_PROJECTS)
    p_t.add_argument("--json", dest="as_json", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "bootstrap":
        res = bootstrap_existing_assets()
        print(json.dumps(res, indent=2))
    elif args.cmd == "register":
        project = args.project or _infer_project_from_id(args.asset_id)
        if not project:
            ap.error(f"Could not infer --project from asset ID {args.asset_id!r}; pass --project explicitly.")
        category = args.category or _infer_category_from_id(args.asset_id)
        name = args.name or args.asset_id
        prompt_text = args.prompt
        if args.prompt_file and not prompt_text:
            prompt_text = Path(args.prompt_file).read_text(encoding="utf-8").strip()
        tags = []
        for raw in args.tags:
            tags.extend(t.strip() for t in raw.split(",") if t.strip())
        res = register_variant(
            project=project,
            asset_id=args.asset_id,
            category=category,
            name=name,
            path=args.path,
            series=args.series,
            variant=args.variant,
            label=args.label,
            kind=args.kind,
            frames=args.frames,
            fps=args.fps,
            model=args.model,
            cost_usd=args.cost_usd,
            prompt=prompt_text,
            tags=tags,
            external_url=args.external_url,
            playtest_url=args.playtest_url,
            svg_path=args.svg_path,
            parent_id=args.parent_id,
            slot=args.slot,
            derived_from=args.derived_from,
        )
        if args.status:
            save_review(args.asset_id, res["variant_id"], args.status, note=args.note, project=project)
        print(json.dumps(res, indent=2))
    elif args.cmd == "queue":
        assets = load_all_enriched(args.project)
        reviews = load_reviews()
        summary = {
            "winners": [],
            "revisions": [],
            "approved": [],
            "approved_assets": [],
            "pending_count": 0,
        }
        for a in assets:
            if is_asset_approved(a["id"], reviews=reviews):
                summary["approved_assets"].append(a["id"])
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
    elif args.cmd == "query":
        rev_filter: Optional[bool] = True if args.reviewed else (False if args.unreviewed else None)
        rows = query_assets(
            project=args.project,
            asset_id=args.asset_id,
            category=args.category,
            status=args.status,
            tag=args.tag,
            wave=args.wave,
            search=args.search,
            reviewed=rev_filter,
        )
        print(json.dumps(rows, indent=2))
    elif args.cmd == "mark-reviewed":
        rows = query_assets(project=args.project, wave=args.wave)
        items = []
        for a in rows:
            for v in a["variants"]:
                items.append({
                    "asset_id": a["asset_id"],
                    "variant_id": v["variant_id"],
                    "project": a["project"],
                })
        res = bulk_update_reviews(
            items,
            status=args.status,
            note=args.note,
            only_if_pending=not args.include_reviewed,
        )
        print(json.dumps({"updated": res["updated"], "skipped": res["skipped"]}, indent=2))
    elif args.cmd == "tree":
        if args.as_json:
            print(json.dumps(build_tree(args.project), indent=2))
        else:
            print(format_tree_text(args.project))


if __name__ == "__main__":
    main()
