"""FrameCache: the one place that names and writes stylized-frame cache entries.

Cache entries are content-addressed PNGs named ``{md5(source)}_{model_slug}.png``
inside a per-style cache directory (callers own the per-style separation, as
before). Every write -- cache entries and session ``stylized_XXXXXX.png``
outputs alike -- goes through a sibling temp file + ``os.replace()``, so an
interrupted write or a concurrent writer can never leave a partial PNG at the
destination, and ``os.makedirs(..., exist_ok=True)`` makes directory creation
race-safe between threads.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from typing import Optional

from overripe.core.catalog import model_cache_slug

__all__ = [
    "FrameCache",
    "get_file_hash",
    "atomic_write_bytes",
    "atomic_write_image",
    "atomic_copy",
]


def get_file_hash(file_path: str) -> str:
    """Returns the MD5 hex digest of a file's bytes (the cache key material)."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _tmp_sibling(dest_path: str) -> tuple[int, str]:
    parent = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=parent,
        prefix=f".{os.path.basename(dest_path)}.",
        suffix=".tmp",
    )
    return fd, tmp_path


def _discard(tmp_path: str) -> None:
    try:
        os.remove(tmp_path)
    except OSError:
        pass


def _finish(tmp_path: str, dest_path: str) -> None:
    try:
        os.chmod(tmp_path, 0o644)
    except OSError:
        pass
    os.replace(tmp_path, dest_path)


def atomic_write_bytes(dest_path: str, data: bytes) -> str:
    """Write ``data`` to ``dest_path`` atomically (temp file + ``os.replace``).

    On any error the temp file is removed and a pre-existing destination is
    left byte-for-byte intact. Returns ``dest_path``.
    """
    fd, tmp_path = _tmp_sibling(dest_path)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _finish(tmp_path, dest_path)
    except BaseException:
        _discard(tmp_path)
        raise
    return dest_path


_IMAGE_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
}


def atomic_write_image(dest_path: str, image) -> str:
    """Save a PIL image to ``dest_path`` atomically, encoding as the
    destination's extension implies (PNG by default). Returns ``dest_path``."""
    ext = os.path.splitext(dest_path)[1].lower()
    fmt = _IMAGE_FORMATS.get(ext, "PNG")
    fd, tmp_path = _tmp_sibling(dest_path)
    try:
        with os.fdopen(fd, "wb") as f:
            image.save(f, format=fmt)
            f.flush()
            os.fsync(f.fileno())
        _finish(tmp_path, dest_path)
    except BaseException:
        _discard(tmp_path)
        raise
    return dest_path


def atomic_copy(source_path: str, dest_path: str) -> str:
    """Copy ``source_path`` to ``dest_path`` atomically (temp file +
    ``os.replace``). The source is opened first, so a missing/unreadable
    source leaves any pre-existing destination untouched."""
    with open(source_path, "rb") as src:
        fd, tmp_path = _tmp_sibling(dest_path)
        try:
            with os.fdopen(fd, "wb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            _finish(tmp_path, dest_path)
        except BaseException:
            _discard(tmp_path)
            raise
    return dest_path


def _split_put_args(args, kwargs):
    """Accept put_* in either (source_path, model_id, payload) or
    (payload, source_path, model_id) order, plus payload= keyword aliases."""
    payload = kwargs.pop("data", None)
    if payload is None:
        payload = kwargs.pop("image", None)
    if payload is None:
        payload = kwargs.pop("payload", None)
    if kwargs:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(kwargs)}")
    args = list(args)
    if payload is not None:
        if len(args) != 2:
            raise TypeError("put requires source_path and model_id plus a payload")
        source_path, model_id = args
        return source_path, model_id, payload
    if len(args) != 3:
        raise TypeError("put requires (source_path, model_id, payload)")
    first, second, third = args
    if isinstance(first, (bytes, bytearray)) or hasattr(first, "save"):
        # (payload, source_path, model_id)
        return second, third, first
    return first, second, third


class FrameCache:
    """Content-addressed cache of stylized frames in one directory."""

    def __init__(self, cache_dir: str):
        self.cache_dir = str(cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)

    def path_for(
        self,
        source_path: str,
        model_id: str,
        *,
        ext: str = ".png",
        source_hash: Optional[str] = None,
    ) -> str:
        digest = source_hash or get_file_hash(source_path)
        ext = ext if ext.startswith(".") else f".{ext}"
        return os.path.join(
            self.cache_dir, f"{digest}_{model_cache_slug(model_id)}{ext.lower()}"
        )

    # Backwards-friendly alias.
    cache_path_for = path_for

    def get(
        self,
        source_path: str,
        model_id: str,
        *,
        expected_ext: Optional[str] = None,
        source_hash: Optional[str] = None,
    ) -> Optional[str]:
        """Return the cache path for (source, model) if an entry exists, else None.

        ``expected_ext`` defaults to ``.png`` (the only extension this cache
        writes); pass another extension to look up a legacy entry with that
        extension instead. ``source_hash`` lets a caller that already hashed
        the source reuse that digest instead of re-reading the file.
        """
        ext = (expected_ext or ".png").lower()
        if not ext.startswith("."):
            ext = f".{ext}"
        path = self.path_for(source_path, model_id, ext=ext, source_hash=source_hash)
        return path if os.path.isfile(path) else None

    def put_bytes(self, *args, **kwargs) -> str:
        """Atomically store raw bytes as the cache entry for a source frame.

        Canonical form: ``put_bytes(source_path, model_id, data)``.
        Returns the cache path.
        """
        source_path, model_id, data = _split_put_args(args, kwargs)
        dest = self.path_for(source_path, model_id)
        return atomic_write_bytes(dest, bytes(data))

    def put_image(self, *args, **kwargs) -> str:
        """Atomically store a PIL image as the cache entry for a source frame.

        Canonical form: ``put_image(source_path, model_id, image)``.
        Returns the cache path.
        """
        source_path, model_id, image = _split_put_args(args, kwargs)
        dest = self.path_for(source_path, model_id)
        return atomic_write_image(dest, image)
