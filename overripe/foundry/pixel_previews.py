"""Generate crisp, tightly framed 84px pixel-art PNGs and looping animated GIFs
from 18-dawns palette-quantized sprite atlases for Asset Foundry review."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image

DEFAULT_OUT_DIR = Path.home() / ".local/state/vertex-sprint/outputs/18-dawns/pixel_previews"
DAWNS_ROOT = Path("/home/kchauhan/repos/18-dawns")


def _crop_cell(atlas: Image.Image, col: int, row: int, cell: int = 144) -> Image.Image:
    return atlas.crop((col * cell, row * cell, (col + 1) * cell, (row + 1) * cell)).convert("RGBA")


def _tight_bbox(frames: Sequence[Image.Image], pad: int = 6) -> Tuple[int, int, int, int]:
    """Compute a shared bounding box across all frames so animations never jitter."""
    x0, y0, x1, y1 = 10**9, 10**9, 0, 0
    w, h = frames[0].size
    for fr in frames:
        bb = fr.getbbox()
        if bb:
            x0 = min(x0, bb[0])
            y0 = min(y0, bb[1])
            x1 = max(x1, bb[2])
            y1 = max(y1, bb[3])
    if x1 <= x0 or y1 <= y0:
        return (0, 0, w, h)
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(w, x1 + pad),
        min(h, y1 + pad),
    )


def _save_pixel_gif(
    frames: Sequence[Image.Image],
    out_path: Path,
    durations_ms: Sequence[int],
) -> Path:
    """Save a crisp transparent RGBA animated GIF with disposal=2 (no ghosting, exact pixel colors)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bb = _tight_bbox(frames, pad=6)
    cropped = [fr.crop(bb) for fr in frames]

    # Build a single shared 255-color palette across all frames, reserving index 255 for transparency.
    pal_frames: List[Image.Image] = []
    # Collect unique opaque RGB colors across all frames (18-dawns uses a 44-color palette!)
    uniq: List[Tuple[int, int, int]] = []
    seen = set()
    for fr in cropped:
        for r, g, b, a in fr.getdata():
            if a >= 128:
                rgb = (r, g, b)
                if rgb not in seen:
                    seen.add(rgb)
                    uniq.append(rgb)
    # Cap at 255 colors (index 255 = transparent)
    if len(uniq) > 255:
        uniq = uniq[:255]
    color_to_idx = {c: i for i, c in enumerate(uniq)}
    palette_flat: List[int] = []
    for r, g, b in uniq:
        palette_flat.extend([r, g, b])
    while len(palette_flat) < 256 * 3:
        palette_flat.extend([0, 0, 0])

    for fr in cropped:
        p_img = Image.new("P", fr.size, 255)
        p_img.putpalette(palette_flat)
        px = bytearray(fr.size[0] * fr.size[1])
        for idx_px, (r, g, b, a) in enumerate(fr.getdata()):
            if a < 128:
                px[idx_px] = 255
            else:
                ci = color_to_idx.get((r, g, b))
                if ci is None:
                    # Nearest fallback if >255 unique colors
                    ci = min(
                        range(len(uniq)),
                        key=lambda k: (r - uniq[k][0]) ** 2 + (g - uniq[k][1]) ** 2 + (b - uniq[k][2]) ** 2,
                    )
                px[idx_px] = ci
        p_img.frombytes(bytes(px))
        pal_frames.append(p_img)

    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=list(durations_ms),
        loop=0,
        transparency=255,
        disposal=2,
        optimize=False,
    )
    return out_path


def _save_pixel_strip(frames: Sequence[Image.Image], out_path: Path) -> Path:
    """Save a crisp horizontal sprite strip with shared tight framing per cell."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bb = _tight_bbox(frames, pad=6)
    cw, ch = bb[2] - bb[0], bb[3] - bb[1]
    strip = Image.new("RGBA", (cw * len(frames), ch), (0, 0, 0, 0))
    for i, fr in enumerate(frames):
        strip.paste(fr.crop(bb), (i * cw, 0))
    strip.save(out_path)
    return out_path


def build_18dawns_pixel_previews(
    dawns_root: Path = DAWNS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Dict[str, Path]:
    """Generate crisp 84px pixel-art stills, strips, and animated GIFs for 18 Dawns."""
    out_dir.mkdir(parents=True, exist_ok=True)
    built: Dict[str, Path] = {}

    # 1. Canonical Arjuna (practice-v1 "Sash" / wind build — Row 3 of turn-84.png + moves-84.png)
    turn_path = dawns_root / "art/pixel/practice-v1/turn-84.png"
    if turn_path.exists():
        turn_img = Image.open(turn_path).convert("RGBA")
        # Row 3 = Sash (wind) build, 4 turnaround angles
        sash_turn = [_crop_cell(turn_img, c, 3, 144) for c in range(4)]
        built["arjuna_turn_strip"] = _save_pixel_strip(sash_turn, out_dir / "arjuna-sash-turn-84.png")
        built["arjuna_turn_gif"] = _save_pixel_gif(sash_turn, out_dir / "arjuna-sash-turn-84.gif", [450] * 4)

    moves_path = dawns_root / "art/pixel/practice-v1/moves-84.png"
    if moves_path.exists():
        moves_img = Image.open(moves_path).convert("RGBA")
        # Row indices directly from tools/asset_pipeline/practice.mjs:
        # 0..2 motion+extra (12f), 3..4 straight (8f), 5..7 walks (8f), 8..12 jumps (7f),
        # 13..16 walkKeys (6f: near, profile, far, north),
        # 17..21 sprintKeys (6f: south, near, profile, far, north),
        # 22..26 stops/brake (4f: south, near, profile, far, north),
        # 27..31 stances/ready (4f: south, near, profile, far, north)
        anim_specs = [
            ("arjuna_walk_profile", 14, 6, 105),
            ("arjuna_walk_near", 13, 6, 105),
            ("arjuna_sprint_profile", 19, 6, 80),
            ("arjuna_sprint_near", 18, 6, 80),
            ("arjuna_jump_profile", 10, 7, 105),
            ("arjuna_brake_profile", 24, 4, 115),
            ("arjuna_ready_near", 28, 4, 150),
        ]
        for key, row_idx, n_frames, ms in anim_specs:
            frames = [_crop_cell(moves_img, c, row_idx, 144) for c in range(n_frames)]
            built[f"{key}_gif"] = _save_pixel_gif(frames, out_dir / f"{key.replace('_', '-')}-84.gif", [ms] * n_frames)
            built[f"{key}_strip"] = _save_pixel_strip(frames, out_dir / f"{key.replace('_', '-')}-strip-84.png")

    # 2. Roster characters (art/pixel/characters/<slug>-84.png + roster.json)
    chars_dir = dawns_root / "art/pixel/characters"
    roster_path = chars_dir / "roster.json"
    roster_map: Dict[str, dict] = {}
    if roster_path.exists():
        for entry in json.loads(roster_path.read_text(encoding="utf-8")):
            roster_map[entry["id"]] = entry

    if chars_dir.exists():
        for atlas_path in sorted(chars_dir.glob("*-84.png")):
            cid = atlas_path.name[:-7]  # strip "-84.png"
            atlas = Image.open(atlas_path).convert("RGBA")
            entry = roster_map.get(cid, {})
            clips = entry.get("clips") or [{"action": "idle", "ticks": [60], "loop": True}]
            for row_idx, clip in enumerate(clips):
                action = clip["action"]
                ticks = clip.get("ticks") or [60]
                n_frames = len(ticks)
                if (row_idx + 1) * 144 > atlas.height:
                    continue
                frames = [_crop_cell(atlas, c, row_idx, 144) for c in range(n_frames) if (c + 1) * 144 <= atlas.width]
                if not frames:
                    continue
                if n_frames == 1:
                    bb = _tight_bbox(frames, pad=6)
                    out_png = out_dir / f"{cid}-{action}-84.png"
                    frames[0].crop(bb).save(out_png)
                    built[f"char_{cid}_{action}"] = out_png
                else:
                    durations = [max(50, int(round(t * 1000 / 60))) for t in ticks[: len(frames)]]
                    built[f"char_{cid}_{action}_gif"] = _save_pixel_gif(
                        frames, out_dir / f"{cid}-{action}-84.gif", durations
                    )
                    built[f"char_{cid}_{action}_strip"] = _save_pixel_strip(
                        frames, out_dir / f"{cid}-{action}-strip-84.png"
                    )

    return built
