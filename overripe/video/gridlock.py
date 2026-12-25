"""NB3 4K 2x3 Multi-Frame Grid-Lock auto-slicer & safety-filter routing helpers.

Promoted from the verified Logan v3 Hybrid pipeline (`data/output/logan_v3/gridlock/`):
  - 2x3 grid geometry: 1944x1296 (exact 3:2 aspect ratio, 6 cinema 960x400 panels)
  - Auto-detection of solid black divider lines with inner trim + proportional fallback
  - 8fps "on threes" frame sampling helper
  - `IMAGE_PROHIBITED_CONTENT` / safety-block detection helper for fallback routing
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from overripe.core.vertex_guard import atomic_write_bytes, save_image_bytes

GRID_COLS = 2
GRID_ROWS = 3
SLOTS_PER_GRID = GRID_COLS * GRID_ROWS
PANEL_W = 960
PANEL_H = 400
PAD_X = 8
PAD_Y = 24
GRID_W = GRID_COLS * PANEL_W + (GRID_COLS + 1) * PAD_X  # 1944
GRID_H = GRID_ROWS * PANEL_H + (GRID_ROWS + 1) * PAD_Y  # 1296

PROHIBITED_TOKENS = (
    "IMAGE_PROHIBITED_CONTENT",
    "PROHIBITED_CONTENT",
    "35561575",
    "SAFETY",
)


def compute_sampled_indices(
    start_frame: int,
    end_frame: int,
    frame_count: Optional[int] = None,
    *,
    stride: int = 3,
) -> List[int]:
    """Return evenly spaced source frame indices (default stride=3 -> ~8fps 'on threes')."""
    count = frame_count if frame_count is not None else max(1, end_frame - start_frame)
    n_real = max(1, math.ceil(count / float(max(1, stride))))
    if n_real == 1:
        return [start_frame]
    idxs = np.round(np.linspace(start_frame, end_frame - 1, n_real)).astype(int).tolist()
    if len(set(idxs)) != n_real:
        idxs = sorted(set(range(start_frame, end_frame, stride)))
        if idxs and idxs[-1] != end_frame - 1 and len(idxs) < n_real:
            idxs.append(end_frame - 1)
    return idxs


def panel_expected_boxes(
    w: int,
    h: int,
    *,
    cols: int = GRID_COLS,
    rows: int = GRID_ROWS,
    panel_w: int = PANEL_W,
    panel_h: int = PANEL_H,
    pad_x: int = PAD_X,
    pad_y: int = PAD_Y,
) -> List[Tuple[int, int, int, int]]:
    """Return expected `(x0, y0, x1, y1)` boxes for panels in row-major order."""
    grid_w = cols * panel_w + (cols + 1) * pad_x
    grid_h = rows * panel_h + (rows + 1) * pad_y
    sx = w / float(grid_w)
    sy = h / float(grid_h)
    boxes: List[Tuple[int, int, int, int]] = []
    for r in range(rows):
        py0 = pad_y + r * (panel_h + pad_y)
        py1 = py0 + panel_h
        for c in range(cols):
            px0 = pad_x + c * (panel_w + pad_x)
            px1 = px0 + panel_w
            boxes.append((
                int(round(px0 * sx)),
                int(round(py0 * sy)),
                int(round(px1 * sx)),
                int(round(py1 * sy)),
            ))
    return boxes


def detect_grid_panel_boxes(
    img_bgr: np.ndarray,
    *,
    inner_trim_frac: float = 0.008,
    cols: int = GRID_COLS,
    rows: int = GRID_ROWS,
) -> Dict[str, Any]:
    """Auto-detect solid black divider lines around 2x3 geometry with proportional fallback."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    grid_w = cols * PANEL_W + (cols + 1) * PAD_X
    grid_h = rows * PANEL_H + (rows + 1) * PAD_Y
    sx = w / float(grid_w)
    sy = h / float(grid_h)

    exp_vx = [int(round(PAD_X * 0.5 * sx))]
    for c in range(1, cols):
        exp_vx.append(int(round((PAD_X + c * PANEL_W + (c - 1) * PAD_X + PAD_X * 0.5) * sx)))
    exp_vx.append(int(round((grid_w - PAD_X * 0.5) * sx)))

    exp_hy = [int(round(PAD_Y * 0.5 * sy))]
    for r in range(1, rows):
        exp_hy.append(int(round((PAD_Y + r * PANEL_H + (r - 1) * PAD_Y + PAD_Y * 0.5) * sy)))
    exp_hy.append(int(round((grid_h - PAD_Y * 0.5) * sy)))

    col_profile = gray[int(h * 0.1) : int(h * 0.9), :].mean(axis=0)
    row_profile = gray[:, int(w * 0.05) : int(w * 0.95)].mean(axis=1)

    def _refine_span(profile: np.ndarray, center: int, half_win: int, default_half: int) -> Tuple[int, int]:
        lo = max(0, center - half_win)
        hi = min(len(profile), center + half_win + 1)
        seg = profile[lo:hi]
        if seg.size == 0:
            return max(0, center - default_half), min(len(profile), center + default_half)
        min_val = float(seg.min())
        thresh = max(20.0, min_val + 14.0)
        dark = np.where(seg <= thresh)[0]
        if len(dark) >= 2 and min_val < 30.0:
            return int(lo + dark[0]), int(lo + dark[-1] + 1)
        return max(0, center - default_half), min(len(profile), center + default_half)

    vx_spans = [
        _refine_span(
            col_profile,
            exp_x,
            max(12, int((0.03 if 0 < i < len(exp_vx) - 1 else 0.025) * w)),
            max(2, int(round(PAD_X * 0.5 * sx))),
        )
        for i, exp_x in enumerate(exp_vx)
    ]
    hy_spans = [
        _refine_span(
            row_profile,
            exp_y,
            max(16, int((0.035 if 0 < i < len(exp_hy) - 1 else 0.035) * h)),
            max(4, int(round(PAD_Y * 0.5 * sy))),
        )
        for i, exp_y in enumerate(exp_hy)
    ]

    x_cols = [(vx_spans[c][1], vx_spans[c + 1][0]) for c in range(cols)]
    y_rows = [(hy_spans[r][1], hy_spans[r + 1][0]) for r in range(rows)]

    exp_boxes = panel_expected_boxes(w, h, cols=cols, rows=rows)
    boxes: List[Tuple[int, int, int, int]] = []
    mode = "auto_detected"
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            x0, x1 = x_cols[c]
            y0, y1 = y_rows[r]
            ex0, ey0, ex1, ey1 = exp_boxes[idx]
            ew, eh = ex1 - ex0, ey1 - ey0
            if abs((x1 - x0) - ew) > 0.12 * ew or abs((y1 - y0) - eh) > 0.12 * eh:
                x0, y0, x1, y1 = ex0, ey0, ex1, ey1
                mode = "proportional_fallback"
            tx = max(1, int(round((x1 - x0) * inner_trim_frac)))
            ty = max(1, int(round((y1 - y0) * inner_trim_frac)))
            boxes.append((x0 + tx, y0 + ty, x1 - tx, y1 - ty))

    return {
        "image_size": [w, h],
        "aspect_ratio": round(w / float(h), 5),
        "detection_mode": mode,
        "vx_spans": vx_spans,
        "hy_spans": hy_spans,
        "boxes": boxes,
    }


def slice_grid_panels(
    grid_path: str | Path,
    out_dir: str | Path,
    frame_indices: Sequence[int],
    *,
    prefix: str = "panel",
    inner_trim_frac: float = 0.008,
    target_size: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Slice a rendered 2x3 grid image into individual PNG panels atomically."""
    src = Path(grid_path)
    img_bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read grid image: {src}")
    det = detect_grid_panel_boxes(img_bgr, inner_trim_frac=inner_trim_frac)
    boxes = det["boxes"]
    if len(frame_indices) > len(boxes):
        raise ValueError(f"Got {len(frame_indices)} frame indices for {len(boxes)}-panel grid.")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    for slot_idx, fidx in enumerate(frame_indices):
        x0, y0, x1, y1 = boxes[slot_idx]
        crop = img_bgr[y0:y1, x0:x1]
        if target_size is not None:
            tw, th = target_size
            interp = cv2.INTER_AREA if crop.shape[1] > tw else cv2.INTER_LANCZOS4
            crop = cv2.resize(crop, (tw, th), interpolation=interp)
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            raise RuntimeError(f"Failed to encode panel {slot_idx} to PNG.")
        out_path = dest / f"{prefix}_f{int(fidx):05d}.png"
        save_image_bytes(out_path, buf.tobytes())
        saved.append(str(out_path))

    return {
        "source": str(src),
        "detection_mode": det["detection_mode"],
        "image_size": det["image_size"],
        "saved_panels": saved,
    }


def is_prohibited_content_error(obj: Any) -> bool:
    """Return True when an exception, response, or error dict signals a content-safety block."""
    if obj is None:
        return False
    text = str(obj).upper()
    if any(tok in text for tok in PROHIBITED_TOKENS):
        return True
    candidates = getattr(obj, "candidates", None)
    if candidates:
        for cand in candidates:
            fr = str(getattr(cand, "finish_reason", "") or "").upper()
            if any(tok in fr for tok in PROHIBITED_TOKENS):
                return True
    return False


def append_fallback_entry(manifest_path: str | Path, entry: Dict[str, Any]) -> Path:
    """Atomically append/update a shot entry in a `fallback_to_veo.json` routing manifest."""
    path = Path(manifest_path)
    data: Dict[str, Any] = {"shots": []}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
                data.setdefault("shots", [])
            elif isinstance(loaded, list):
                data = {"shots": loaded}
        except (OSError, json.JSONDecodeError):
            data = {"shots": []}

    seg_id = entry.get("seg_id")
    shots: List[Dict[str, Any]] = data["shots"]
    if seg_id:
        replaced = False
        for i, existing in enumerate(shots):
            if existing.get("seg_id") == seg_id:
                shots[i] = entry
                replaced = True
                break
        if not replaced:
            shots.append(entry)
    else:
        shots.append(entry)

    atomic_write_bytes(path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))
    return path
