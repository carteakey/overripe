"""Finding the images to restyle. No OpenCV here: the images workflow needs only Pillow."""
import logging
import os
from typing import List, Tuple

from overripe.core.models import Scene

SUPPORTED_PHOTO_EXTENSIONS = [
    "*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.tif", "*.tiff",
    "*.heic", "*.heif",
]
PHOTO_SUFFIXES = {ext[1:] for ext in SUPPORTED_PHOTO_EXTENSIONS}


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
