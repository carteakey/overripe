"""Finding the images to restyle. No OpenCV here: the images workflow needs only Pillow."""
import glob
import logging
import os
from typing import List, Tuple

from nanoghibli.core.models import Scene

SUPPORTED_PHOTO_EXTENSIONS = [
    "*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.tif", "*.tiff",
    "*.heic", "*.heif",
]


def get_photos_from_directory(input_dir: str) -> Tuple[List[Scene], float]:
    """Every supported image in input_dir, sorted, one scene per photo (so each gets its own description)."""
    photos = []
    for ext in SUPPORTED_PHOTO_EXTENSIONS:
        photos.extend(glob.glob(os.path.join(input_dir, ext)))
        photos.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    
    photos.sort()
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
