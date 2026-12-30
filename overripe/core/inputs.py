"""Finding the images to restyle. No OpenCV here: the images workflow needs only Pillow."""
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

from overripe.core.models import Scene

SUPPORTED_PHOTO_EXTENSIONS = [
    "*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.tif", "*.tiff",
    "*.heic", "*.heif",
]
PHOTO_SUFFIXES = {ext[1:] for ext in SUPPORTED_PHOTO_EXTENSIONS}
INDEXED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def list_photo_paths(input_dir: str) -> List[str]:
    """Every supported image file in input_dir, matched case-insensitively and sorted."""
    if not os.path.isdir(input_dir):
        return []
    photos = [
        os.path.join(input_dir, entry.name)
        for entry in os.scandir(input_dir)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in PHOTO_SUFFIXES
    ]
    photos.sort()
    return photos


def get_photos_from_directory(input_dir: str) -> Tuple[List[Scene], float]:
    """Every supported image in input_dir, sorted, one scene per photo (so each gets its own description)."""
    photos = list_photo_paths(input_dir)
    logging.info(f"Found {len(photos)} photos in {input_dir}.")
    
    scenes: List[Scene] = []
    for i, p in enumerate(photos):
        scenes.append({
            "scene_index": i,
            "start_frame": i,
            "end_frame": i + 1,
            "frames": [{"path": p, "original_frame_index": i}]
        })
    return scenes, 1.0 # 1 fps dummy


def _normalize_suffixes(extensions: Optional[Iterable[str]]) -> Set[str]:
    if extensions is None:
        return set(INDEXED_IMAGE_SUFFIXES)
    suffixes = set()
    for ext in extensions:
        ext = ext.lower()
        suffixes.add(ext if ext.startswith(".") else f".{ext}")
    return suffixes


def collect_indexed_images(
    image_dir: Union[str, Path],
    extensions: Optional[Iterable[str]] = None,
) -> Dict[int, Path]:
    """Map trailing integer index to path for ``<prefix>_<index>.<ext>`` files.

    Suffix matching is case-insensitive. A missing directory yields ``{}``.
    """
    base = Path(image_dir)
    if not base.is_dir():
        return {}
    suffixes = _normalize_suffixes(extensions)
    images: Dict[int, Path] = {}
    for path in sorted(base.iterdir(), key=lambda p: p.name):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        try:
            idx = int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        images[idx] = path
    return images


def parse_ranges(value: str) -> List[Tuple[int, int]]:
    """Parse ``"0-69,1118-1209,5"`` into inclusive ``(start, end)`` ranges."""
    ranges: List[Tuple[int, int]] = []
    if not value:
        return ranges
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"Invalid descending range: {part}")
        else:
            start = end = int(part)
        ranges.append((start, end))
    return ranges


def parse_range_indices(value: str) -> Set[int]:
    """Expand :func:`parse_ranges` into the set of covered indices."""
    indices: Set[int] = set()
    for start, end in parse_ranges(value):
        indices.update(range(start, end + 1))
    return indices
