"""overripe imgcart: pull reserved personal photos from ImgCart and push gamified outputs back.

Reserved ImgCart conventions (https://img.carteakey.dev, always PRIVATE):
  Inputs:
    - Library (Private): key prefix `overripe/personal/` and/or tag `overripe-gamify`
    - Inbox   (Private): `_inbox/` items whose note/hint contains `overripe` (supports HEIC & mobile Share Sheet)
  Outputs:
    - Library (Private): key prefix `overripe/gamified/<style>/<slug>` (tags: `overripe-output, style-<style>`)

Env vars (loaded from .env if present):
  IMGCART_URL   (default: https://img.carteakey.dev)
  IMGCART_TOKEN (Bearer token matching ImgCart AUTH_SECRET)

Usage:
  overripe imgcart pull [-o data/input/imgcart_personal] [--prefix overripe/personal/] [--tag overripe-gamify]
  overripe imgcart push <dir> --style pixel-rpg [--prefix overripe/gamified]
"""
from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

DEFAULT_IMGCART_URL = "https://img.carteakey.dev"
DEFAULT_INPUT_PREFIX = "overripe/personal/"
DEFAULT_INPUT_TAG = "overripe-gamify"
DEFAULT_INBOX_MARKER = "overripe"
DEFAULT_OUTPUT_PREFIX = "overripe/gamified"
DEFAULT_PULL_DIR = os.path.join("data", "input", "imgcart_personal")
MANIFEST_NAME = ".imgcart_sync.json"


def _get_auth(base_url: Optional[str] = None, token: Optional[str] = None) -> Tuple[str, str]:
    load_dotenv()
    url = (base_url or os.getenv("IMGCART_URL") or DEFAULT_IMGCART_URL).rstrip("/")
    tok = token or os.getenv("IMGCART_TOKEN") or os.getenv("IMGCART_AUTH_SECRET") or ""
    if not tok:
        raise RuntimeError(
            "Missing IMGCART_TOKEN. Add IMGCART_TOKEN=<AUTH_SECRET> to overripe/.env or export it in your shell."
        )
    return url, tok


def _headers(token: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    h = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if extra:
        h.update(extra)
    return h


def _get_json(url: str, token: str, timeout: int = 30) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers=_headers(token))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_bytes(url: str, token: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _safe_filename(source_id: str, fallback_ext: str = ".png") -> str:
    base = os.path.basename(source_id.rstrip("/"))
    stem, ext = os.path.splitext(base)
    ext = ext.lower() if ext else fallback_ext
    clean_stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-") or "img"
    return f"{clean_stem}{ext}"


def _load_manifest(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"pulled": {}, "pushed": {}}


def _save_manifest(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def list_matching_library(
    base_url: str,
    token: str,
    *,
    prefix: str = DEFAULT_INPUT_PREFIX,
    tag: str = DEFAULT_INPUT_TAG,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Fetch all private (or any) ImgCart library images matching `prefix` or `tag`."""
    matched: Dict[str, Dict[str, Any]] = {}
    page = 1
    norm_prefix = prefix.lstrip("/")
    while True:
        qs = urllib.parse.urlencode({"visibility": "all", "limit": limit, "page": page})
        data = _get_json(f"{base_url}/api/images?{qs}", token)
        images = data.get("images") or data.get("items") or []
        if not images:
            break
        for img in images:
            key = str(img.get("key") or "")
            tags = [str(t).strip().lower() for t in (img.get("tags") or [])]
            if (norm_prefix and key.startswith(norm_prefix)) or (tag and tag.lower() in tags):
                matched[key] = img
        pag = data.get("pagination") or {}
        if not pag.get("hasMore") and len(images) < limit:
            break
        page += 1
    return [matched[k] for k in sorted(matched)]


def list_matching_inbox(
    base_url: str,
    token: str,
    *,
    marker: str = DEFAULT_INBOX_MARKER,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Fetch ImgCart `_inbox/` items whose note, hint, or originalName contains `marker`."""
    matched: List[Dict[str, Any]] = []
    page = 1
    needle = marker.lower()
    while True:
        qs = urllib.parse.urlencode({"limit": limit, "page": page})
        data = _get_json(f"{base_url}/api/inbox?{qs}", token)
        items = data.get("items") or data.get("inbox") or []
        if not items:
            break
        for item in items:
            haystack = " ".join(
                str(item.get(f) or "") for f in ("hint", "note", "originalName", "id", "key")
            ).lower()
            if not needle or needle in haystack:
                matched.append(item)
        pag = data.get("pagination") or {}
        if not pag.get("hasMore") and len(items) < limit:
            break
        page += 1
    return matched


def pull_from_imgcart(
    out_dir: str,
    *,
    base_url: Optional[str] = None,
    token: Optional[str] = None,
    prefix: str = DEFAULT_INPUT_PREFIX,
    tag: str = DEFAULT_INPUT_TAG,
    inbox_marker: str = DEFAULT_INBOX_MARKER,
    include_inbox: bool = True,
) -> Dict[str, Any]:
    url, tok = _get_auth(base_url, token)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / MANIFEST_NAME
    manifest = _load_manifest(manifest_path)
    pulled = manifest.setdefault("pulled", {})

    new_files: List[str] = []
    skipped = 0

    lib_items = list_matching_library(url, tok, prefix=prefix, tag=tag)
    for img in lib_items:
        key = img["key"]
        ref_id = f"lib:{key}"
        if ref_id in pulled and (dest / pulled[ref_id]).exists():
            skipped += 1
            continue
        fname = _safe_filename(key)
        target = dest / fname
        if target.exists():
            stem, ext = os.path.splitext(fname)
            fname = f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
            target = dest / fname
        q = urllib.parse.urlencode({"key": key})
        raw = _download_bytes(f"{url}/api/file?{q}", tok)
        target.write_bytes(raw)
        pulled[ref_id] = fname
        new_files.append(str(target))
        logging.info(f"ImgCart pull (library): {key} -> {target}")

    if include_inbox:
        inbox_items = list_matching_inbox(url, tok, marker=inbox_marker)
        for item in inbox_items:
            item_id = item.get("id") or item.get("key")
            if not item_id:
                continue
            ref_id = f"inbox:{item_id}"
            if ref_id in pulled and (dest / pulled[ref_id]).exists():
                skipped += 1
                continue
            fname = _safe_filename(item.get("originalName") or item_id)
            target = dest / fname
            if target.exists():
                stem, ext = os.path.splitext(fname)
                fname = f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
                target = dest / fname
            q = urllib.parse.urlencode({"id": item_id})
            raw = _download_bytes(f"{url}/api/inbox/file?{q}", tok)
            target.write_bytes(raw)
            pulled[ref_id] = fname
            new_files.append(str(target))
            logging.info(f"ImgCart pull (inbox): {item_id} -> {target}")

    _save_manifest(manifest_path, manifest)
    return {
        "out_dir": str(dest),
        "downloaded": len(new_files),
        "skipped": skipped,
        "files": new_files,
    }


def _encode_multipart(fields: Dict[str, str], file_field: str, filename: str, content: bytes, mime: str) -> Tuple[bytes, str]:
    boundary = f"----OverripeBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        chunks.append(f"{v}\r\n".encode())
    chunks.append(f"--{boundary}\r\n".encode())
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode()
    )
    chunks.append(f"Content-Type: {mime}\r\n\r\n".encode())
    chunks.append(content)
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def push_to_imgcart(
    src_dir: str,
    *,
    style: str,
    base_url: Optional[str] = None,
    token: Optional[str] = None,
    prefix: str = DEFAULT_OUTPUT_PREFIX,
) -> Dict[str, Any]:
    url, tok = _get_auth(base_url, token)
    src = Path(src_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Not a directory: {src_dir}")
    manifest_path = src / MANIFEST_NAME
    manifest = _load_manifest(manifest_path)
    pushed = manifest.setdefault("pushed", {})

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    uploaded: List[str] = []
    skipped = 0
    clean_style = re.sub(r"[^a-z0-9_-]+", "-", style.lower()).strip("-") or "styled"
    norm_prefix = prefix.strip("/")

    for path in sorted(src.iterdir()):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if path.name in pushed:
            skipped += 1
            continue
        stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", path.stem).strip("-") or "img"
        slug = f"{norm_prefix}/{clean_style}/{stem}"
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        body, content_type = _encode_multipart(
            {
                "slug": slug,
                "visibility": "private",
                "tags": f"overripe-output, style-{clean_style}",
            },
            file_field="file",
            filename=path.name,
            content=path.read_bytes(),
            mime=mime,
        )
        req = urllib.request.Request(
            f"{url}/api/upload",
            data=body,
            method="POST",
            headers=_headers(tok, {"Content-Type": content_type}),
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode("utf-8"))
        key = resp.get("key") or f"{slug}{path.suffix.lower()}"
        pushed[path.name] = key
        uploaded.append(key)
        logging.info(f"ImgCart push (private): {path.name} -> {key}")

    _save_manifest(manifest_path, manifest)
    return {"uploaded": len(uploaded), "skipped": skipped, "keys": uploaded}


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(
        prog="overripe imgcart",
        description="Pull reserved personal photos from ImgCart or push gamified outputs back (private).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull", help="Pull new images from ImgCart overripe/personal/ + overripe inbox.")
    p_pull.add_argument("-o", "--output", default=DEFAULT_PULL_DIR, help=f"Local destination folder (default: {DEFAULT_PULL_DIR}).")
    p_pull.add_argument("--prefix", default=DEFAULT_INPUT_PREFIX, help=f"ImgCart private key prefix (default: {DEFAULT_INPUT_PREFIX}).")
    p_pull.add_argument("--tag", default=DEFAULT_INPUT_TAG, help=f"ImgCart tag to match (default: {DEFAULT_INPUT_TAG}).")
    p_pull.add_argument("--inbox-marker", default=DEFAULT_INBOX_MARKER, help=f"Inbox note/hint substring (default: {DEFAULT_INBOX_MARKER}).")
    p_pull.add_argument("--no-inbox", action="store_true", help="Skip ImgCart _inbox/ items.")
    p_pull.add_argument("--url", default=None, help="ImgCart base URL override.")

    p_push = sub.add_parser("push", help="Upload stylized outputs back to ImgCart as private images.")
    p_push.add_argument("input_dir", help="Folder of stylized PNG/JPG/WebP outputs to upload.")
    p_push.add_argument("--style", required=True, help="Style name (placed under overripe/gamified/<style>/).")
    p_push.add_argument("--prefix", default=DEFAULT_OUTPUT_PREFIX, help=f"ImgCart private output prefix (default: {DEFAULT_OUTPUT_PREFIX}).")
    p_push.add_argument("--url", default=None, help="ImgCart base URL override.")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "pull":
            res = pull_from_imgcart(
                args.output,
                base_url=args.url,
                prefix=args.prefix,
                tag=args.tag,
                inbox_marker=args.inbox_marker,
                include_inbox=not args.no_inbox,
            )
        else:
            res = push_to_imgcart(
                args.input_dir,
                style=args.style,
                base_url=args.url,
                prefix=args.prefix,
            )
        print(json.dumps(res, indent=2))
        return 0
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
