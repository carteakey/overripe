#!/usr/bin/env python3
"""Vertex AI GCS Batch 1K Multi-Variant Foundry Runner (50% off, dynamic quota pool).

Takes a JSON spec of assets & 5-6 creative variants each, submits ONE Vertex AI
Batch Prediction job on `locations/global` (`gemini-nano-banana-3`, 1K = $0.0168/img),
polls until completion, correlates every echoed prompt back to its exact Asset ID +
variant_id, saves images locally, registers them into Asset Foundry (:8232), and logs
exact 50%-off batch cost to ~/.local/state/vertex-sprint/ledger.jsonl.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from overripe.core.client import get_genai_client
from overripe.core.vertex_guard import (
    ClientRefresher,
    OAUTH_REFRESH_INTERVAL_SEC,
    atomic_write_bytes,
    check_disk_space,
    detect_image_mime,
    ext_for_mime,
    is_auth_error,
    save_image_bytes,
    validate_batch_jsonl_row_sizes,
    validate_nb3_params,
)
from overripe.foundry import registry as foundry

PROJECT = "project-80e709f1-3a60-41c3-966"
BUCKET = "overripe-batch-project-80e709f1-3a60-41c3-966"
OUT_ROOT = Path.home() / ".local/state/vertex-sprint/outputs"
LEDGER = Path.home() / ".local/state/vertex-sprint/ledger.jsonl"


def _log_batch_ledger(
    *,
    project: str,
    wave_name: str,
    n_imgs: int,
    in_toks: int,
    out_toks: int,
    thought_toks: int,
) -> float:
    # Verified Vertex Batch NB3 1K rates (50% off):
    # input $0.75/1M, image output $15.00/1M, thinking output $3.75/1M
    est_usd = (in_toks / 1e6) * 0.75 + (out_toks / 1e6) * 15.0 + (thought_toks / 1e6) * 3.75
    fx = float(os.getenv("OVERRIPE_USD_TO_CAD", "1.387"))
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": project,
        "workflow": "vertex-batch-variants",
        "session_id": wave_name,
        "style": "multi-variant-1k",
        "backend": "Google Cloud Vertex AI Batch (global, 50% off)",
        "model_tier": "gemini-nano-banana-3:batch",
        "images_by_model": {"gemini-nano-banana-3:batch": n_imgs},
        "tokens_by_model": {
            "gemini-nano-banana-3:batch": {
                "input": in_toks,
                "output": out_toks,
                "thoughts": thought_toks,
            }
        },
        "est_cost_usd": round(est_usd, 6),
        "est_cost_cad": round(est_usd * fx, 6),
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return est_usd


def run_wave(spec_path: Path, poll_interval: int = 30, resume: bool = False) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    wave_name = spec["wave_name"]
    project = spec["project"]
    items: List[Dict[str, Any]] = []
    by_prompt: Dict[str, Dict[str, Any]] = {}

    for asset in spec["assets"]:
        aid = asset["id"]
        for idx, var in enumerate(asset["variants"], start=1):
            vcode = var.get("variant") or f"v{idx:02d}"
            prompt = var["prompt"].strip()
            if prompt in by_prompt:
                raise ValueError(f"Duplicate prompt detected for {aid}-{vcode}; prompts must be unique.")
            rec = {
                "project": project,
                "asset_id": aid,
                "category": asset["category"],
                "name": asset["name"],
                "series": asset.get("series", ""),
                "tags": asset.get("tags", []),
                "external_url": asset.get("external_url", ""),
                "parent_id": asset.get("parent_id", ""),
                "slot": asset.get("slot", ""),
                "derived_from": asset.get("derived_from", ""),
                "variant": vcode,
                "variant_id": f"{aid}-{vcode}",
                "label": var.get("label", vcode),
                "aspect": var.get("aspect") or asset.get("aspect", "1:1"),
                "prompt": prompt,
            }
            items.append(rec)
            by_prompt[prompt] = rec

    work_dir = Path.home() / ".local/state/vertex-sprint/batch_jobs" / wave_name
    work_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = work_dir / f"{wave_name}.jsonl"

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for it in items:
            gen_cfg: Dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
            validate_nb3_params("gemini-nano-banana-3", gen_cfg)
            if it["aspect"] and it["aspect"] != "1:1":
                gen_cfg["imageConfig"] = {"aspectRatio": it["aspect"]}
            line = {
                "request": {
                    "contents": [{"role": "user", "parts": [{"text": it["prompt"]}]}],
                    "generationConfig": gen_cfg,
                }
            }
            f.write(json.dumps(line) + "\n")

    max_row = validate_batch_jsonl_row_sizes(jsonl_path)
    print(f"[{wave_name}] Pre-flight JSONL OK: {len(items)} rows, max row {max_row / 1024:.1f} KB", flush=True)

    check_disk_space(OUT_ROOT)

    meta_path = work_dir / "job.json"
    def _new_client():
        return get_genai_client(use_vertexai=True, project=PROJECT, location="global")

    refresher = ClientRefresher(
        _new_client(),
        client_factory=_new_client,
        refresh_interval_sec=OAUTH_REFRESH_INTERVAL_SEC,
    )
    client = refresher.client
    if resume and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        job_name = meta["job_name"]
        out_uri = meta["out_uri"]
        print(f"[{wave_name}] Resuming existing job -> {job_name} ({meta.get('count', len(items))} variants)", flush=True)
    else:
        tag = f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', wave_name)}_{int(time.time())}"
        in_uri = f"gs://{BUCKET}/foundry/{tag}/input.jsonl"
        out_uri = f"gs://{BUCKET}/foundry/{tag}/output/"
        subprocess.check_call(["gcloud", "storage", "cp", "--quiet", str(jsonl_path), in_uri])

        job = client.batches.create(
            model="gemini-nano-banana-3",
            src=in_uri,
            config={"dest": out_uri, "display_name": f"foundry-{tag[:48]}"},
        )
        job_name = job.name
        atomic_write_bytes(
            meta_path,
            (json.dumps({"job_name": job_name, "in_uri": in_uri, "out_uri": out_uri, "count": len(items)}, indent=2) + "\n").encode("utf-8"),
        )
        print(f"[{wave_name}] Submitted {len(items)} variants -> {job_name}", flush=True)

    while True:
        time.sleep(poll_interval)
        client = refresher.maybe_refresh()
        try:
            j = client.batches.get(name=job_name)
        except Exception as exc:
            kind = "auth" if is_auth_error(exc) else "poll"
            print(f"[{wave_name} {time.strftime('%H:%M:%S')}] {kind} error (refreshing client): {str(exc)[:180]}", flush=True)
            time.sleep(5)
            client = refresher.force_refresh()
            continue
        st = j.state.name if hasattr(j.state, "name") else str(j.state)
        print(f"[{wave_name} {time.strftime('%H:%M:%S')}] state={st}", flush=True)
        if st in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            break

    if st not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
        raise RuntimeError(f"Batch job {job_name} ended in {st}: {getattr(j, 'error', None)}")

    dest_uri = getattr(getattr(j, "dest", None), "gcs_uri", None) or out_uri
    shards = sorted(
        u.strip()
        for u in subprocess.check_output(["gcloud", "storage", "ls", "-r", f"{dest_uri.rstrip('/')}/**"], text=True).splitlines()
        if u.strip().endswith(".jsonl")
    )

    saved = 0
    failed = 0
    tot_in = tot_out = tot_thought = 0
    for shard in shards:
        text = subprocess.check_output(["gcloud", "storage", "cat", shard], text=True)
        for line in text.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            req_parts = ((rec.get("request") or {}).get("contents") or [{}])[0].get("parts") or []
            req_text = next((p.get("text") for p in req_parts if p.get("text")), "").strip()
            item = by_prompt.get(req_text)
            if item is None:
                continue
            if rec.get("status"):
                failed += 1
                print(f"  WARN {item['variant_id']}: {rec['status'][:140]}", flush=True)
                continue
            resp = rec.get("response") or {}
            usage = resp.get("usageMetadata") or {}
            tot_in += int(usage.get("promptTokenCount") or 0)
            tot_out += int(usage.get("candidatesTokenCount") or 0)
            tot_thought += int(usage.get("thoughtsTokenCount") or 0)
            img_bytes = None
            ext = ".jpg"
            for cand in resp.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    if part.get("thought"):
                        continue
                    inl = part.get("inlineData") or part.get("inline_data")
                    if inl and inl.get("data"):
                        img_bytes = base64.b64decode(inl["data"])
                        mime = (inl.get("mimeType") or "").lower()
                        ext = ".png" if "png" in mime else ".jpg"
                        break
                if img_bytes:
                    break
            if not img_bytes:
                failed += 1
                continue
            out_dir = OUT_ROOT / project / item["asset_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            real_mime = detect_image_mime(img_bytes, default="image/jpeg" if ext == ".jpg" else "image/png")
            real_ext = ext_for_mime(real_mime, default=ext)
            out_file = out_dir / f"{item['variant_id']}{real_ext}"
            out_file = save_image_bytes(out_file, img_bytes, match_ext=True)

            row_usd = (
                (int(usage.get("promptTokenCount") or 0) / 1e6) * 0.75
                + (int(usage.get("candidatesTokenCount") or 1120) / 1e6) * 15.0
                + (int(usage.get("thoughtsTokenCount") or 0) / 1e6) * 3.75
            )
            foundry.register_variant(
                project=project,
                asset_id=item["asset_id"],
                category=item["category"],
                name=item["name"],
                series=item["series"],
                path=str(out_file),
                variant=item["variant"],
                label=item["label"],
                model="gemini-nano-banana-3:batch",
                cost_usd=row_usd,
                prompt=item["prompt"],
                tags=item["tags"] + ["batch-1k", wave_name],
                external_url=item["external_url"],
                parent_id=item.get("parent_id", ""),
                slot=item.get("slot", ""),
                derived_from=item.get("derived_from", ""),
            )
            saved += 1

    est_usd = _log_batch_ledger(
        project=project,
        wave_name=wave_name,
        n_imgs=saved,
        in_toks=tot_in,
        out_toks=tot_out,
        thought_toks=tot_thought,
    )
    print(f"[{wave_name}] COMPLETE: {saved}/{len(items)} saved ({failed} failed), est ${est_usd:.4f} USD (~${est_usd*1.387:.4f} CAD)", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Vertex AI GCS Batch 1K Multi-Variant Foundry Runner.")
    ap.add_argument("spec", nargs="?", help="Path to wave JSON spec.")
    ap.add_argument("--spec", dest="spec_flag", default=None, help="Path to wave JSON spec (flag alias).")
    ap.add_argument("--poll-interval", type=int, default=30)
    ap.add_argument("--resume", action="store_true", help="Resume polling & harvesting an existing job.json instead of resubmitting.")
    args = ap.parse_args(argv)
    spec_path = args.spec_flag or args.spec
    if not spec_path:
        ap.error("A wave JSON spec path is required (positional or --spec).")
    run_wave(Path(spec_path), poll_interval=args.poll_interval, resume=args.resume)


if __name__ == "__main__":
    main()
