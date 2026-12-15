"""FrameCache (overripe.core.cache): naming, atomic writes, and thread races."""
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from PIL import Image

from overripe.core.cache import (
    FrameCache,
    atomic_copy,
    atomic_write_bytes,
    atomic_write_image,
    get_file_hash,
)
from overripe.core.catalog import model_cache_slug

FLASH = "gemini-3.1-flash-image-preview"


class TestFrameCache(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.src = os.path.join(self.d, "src.png")
        Image.new("RGB", (8, 8), "red").save(self.src)
        self.cache_dir = os.path.join(self.d, "cache", "stylized", "painterly")
        self.cache = FrameCache(self.cache_dir)

    def _leftovers(self, directory):
        return [n for n in os.listdir(directory) if n.endswith(".tmp")]

    def test_cache_key_naming_and_get_miss_then_hit(self):
        expected = os.path.join(
            self.cache_dir, f"{get_file_hash(self.src)}_{model_cache_slug(FLASH)}.png"
        )
        self.assertEqual(self.cache.path_for(self.src, FLASH), expected)
        self.assertIsNone(self.cache.get(self.src, FLASH))

        stored = self.cache.put_bytes(self.src, FLASH, b"png-bytes")
        self.assertEqual(stored, expected)
        self.assertEqual(self.cache.get(self.src, FLASH), expected)
        self.assertEqual(self.cache.get(self.src, FLASH, expected_ext=".png"), expected)
        with open(expected, "rb") as f:
            self.assertEqual(f.read(), b"png-bytes")

    def test_get_with_other_expected_ext_misses_the_png_entry(self):
        self.cache.put_bytes(self.src, FLASH, b"png-bytes")
        self.assertIsNone(self.cache.get(self.src, FLASH, expected_ext=".jpg"))

    def test_put_image_roundtrip(self):
        stored = self.cache.put_image(self.src, FLASH, Image.new("RGB", (8, 8), "blue"))
        self.assertEqual(self.cache.get(self.src, FLASH), stored)
        with Image.open(stored) as im:
            self.assertEqual(im.convert("RGB").getpixel((0, 0)), (0, 0, 255))

    def test_put_bytes_accepts_payload_first_order(self):
        stored = self.cache.put_bytes(b"payload-first", self.src, FLASH)
        with open(stored, "rb") as f:
            self.assertEqual(f.read(), b"payload-first")

    def test_failed_put_keeps_old_cache_entry_and_leaves_no_temp(self):
        good = self.cache.put_bytes(self.src, FLASH, b"good")
        with patch("overripe.core.cache.os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                self.cache.put_bytes(self.src, FLASH, b"partial")
        with open(good, "rb") as f:
            self.assertEqual(f.read(), b"good")
        self.assertEqual(self._leftovers(self.cache_dir), [])

    def test_failed_put_image_keeps_old_entry(self):
        good = self.cache.put_bytes(self.src, FLASH, b"good")

        class BrokenImage:
            def save(self, *args, **kwargs):
                raise RuntimeError("encode failed")

        with self.assertRaises(RuntimeError):
            self.cache.put_image(self.src, FLASH, BrokenImage())
        with open(good, "rb") as f:
            self.assertEqual(f.read(), b"good")
        self.assertEqual(self._leftovers(self.cache_dir), [])

    def test_atomic_copy_overwrites_and_missing_source_keeps_dest(self):
        dest = os.path.join(self.d, "out", "stylized_000000.png")
        atomic_write_bytes(dest, b"old")
        atomic_copy(self.src, dest)
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), open(self.src, "rb").read())
        with self.assertRaises(OSError):
            atomic_copy(os.path.join(self.d, "missing.png"), dest)
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), open(self.src, "rb").read())
        self.assertEqual(self._leftovers(os.path.dirname(dest)), [])

    def test_atomic_write_image_creates_parent_dirs(self):
        dest = os.path.join(self.d, "deep", "deeper", "out.png")
        atomic_write_image(dest, Image.new("RGB", (4, 4), "green"))
        with Image.open(dest) as im:
            self.assertEqual(im.convert("RGB").getpixel((0, 0)), (0, 128, 0))

    def test_concurrent_puts_to_same_and_new_keys_are_race_safe(self):
        cache_dir = os.path.join(self.d, "fresh", "nested", "cache")
        cache = FrameCache(cache_dir)
        payloads = {f"payload-{i}".encode() * 64 for i in range(16)}

        def put(payload):
            FrameCache(cache_dir).put_bytes(self.src, FLASH, payload)
            return payload

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(put, payloads))

        final = cache.get(self.src, FLASH)
        self.assertIsNotNone(final)
        with open(final, "rb") as f:
            self.assertIn(f.read(), payloads)
        self.assertTrue(os.path.isdir(cache_dir))
        self.assertEqual(self._leftovers(cache_dir), [])


if __name__ == "__main__":
    unittest.main()
