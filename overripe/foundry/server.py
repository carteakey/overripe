#!/usr/bin/env python3
"""Bootstrapped Studio Asset Review & Approval Dashboard (served via Tailscale on :8232).

Features:
  - Per-project tabs & deep-links (#18-dawns, #k-squared, #overripe)
  - Structured Asset IDs + 5-6+ side-by-side variant shelves
  - Instant Approve / Winner / Revise (+ note) / Reject persisted to reviews.json
  - Full-res Lightbox with 84px Game Scale preview, checkerboard RGBA toggle, keyboard nav
  - Interactive Sprite Sheet animation player (when frames > 1)
  - Interactive SVG Layer toggle inspector (for NB3 SVG_LAYERING assets)
  - Live daily CAD/USD spend bar reading ledger.jsonl + 18-dawns usage.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import json
import mimetypes
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from overripe.foundry import registry as foundry
from overripe.foundry import spend as spend_report
from overripe.workflows import arena as arena_wf

DEFAULT_ARENA_MANIFEST = Path("/home/kchauhan/repos/overripe/data/output/arena_v2/arena_manifest.json")


def _arena_manifest_path() -> Path:
    override = os.environ.get("OVERRIPE_ARENA_MANIFEST", "").strip()
    return Path(override) if override else DEFAULT_ARENA_MANIFEST


def _arena_votes_path() -> Path:
    return foundry.STATE_DIR / "arena_votes.json"


def _load_arena_votes() -> dict:
    p = _arena_votes_path()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def load_arena_payload() -> dict:
    mpath = _arena_manifest_path()
    votes = _load_arena_votes()
    if not mpath.exists():
        return {
            "available": False,
            "manifest_path": str(mpath),
            "manifest": None,
            "votes": votes,
            "leaderboard": None,
        }
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    leaderboard = arena_wf.compute_leaderboard(manifest, votes)
    return {
        "available": True,
        "manifest_path": str(mpath),
        "manifest": manifest,
        "votes": votes,
        "leaderboard": leaderboard,
    }


def save_arena_vote(body: dict) -> dict:
    mpath = _arena_manifest_path()
    if not mpath.exists():
        raise FileNotFoundError(f"Arena manifest not found at {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    arena_id = str(body.get("arena_id") or manifest.get("arena_id") or "arena_v2")
    votes = _load_arena_votes()
    bucket = votes.setdefault(arena_id, {"grid": {}, "knockout": {}})
    bucket.setdefault("grid", {})
    bucket.setdefault("knockout", {})

    action = str(body.get("action") or "vote")
    if action == "reset":
        votes[arena_id] = {"grid": {}, "knockout": {}}
    else:
        mode = str(body.get("mode") or "grid")
        prompt_id = str(body.get("prompt_id") or "").strip()
        if not prompt_id:
            raise ValueError("prompt_id is required")
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if mode == "grid":
            entry = bucket["grid"].setdefault(prompt_id, {})
            if "winner" in body:
                entry["winner"] = body["winner"] or None
                if entry.get("runner_up") and entry["runner_up"] == entry["winner"]:
                    entry["runner_up"] = None
            if "runner_up" in body:
                entry["runner_up"] = body["runner_up"] or None
                if entry.get("winner") and entry["winner"] == entry["runner_up"]:
                    entry["winner"] = None
            entry["updated_at"] = now_iso
        elif mode == "knockout":
            bucket["knockout"][prompt_id] = {
                "champion": body.get("champion"),
                "matches": list(body.get("matches") or []),
                "updated_at": now_iso,
            }
        else:
            raise ValueError(f"Unsupported arena vote mode: {mode}")

    vpath = _arena_votes_path()
    foundry._atomic_write_json(vpath, votes)
    leaderboard = arena_wf.compute_leaderboard(manifest, votes)
    return {"ok": True, "votes": votes, "leaderboard": leaderboard}

ALLOWED_ROOTS = (
    Path("/home/kchauhan/repos/18-dawns").resolve(),
    Path("/home/kchauhan/repos/k-squared").resolve(),
    Path("/mnt/media/k2/k-squared").resolve(),
    Path("/home/kchauhan/repos/overripe").resolve(),
    Path("/home/kchauhan/.local/state/vertex-sprint").resolve(),
    Path("/home/kchauhan/.gemini/antigravity-cli/brain").resolve(),
)


def _path_allowed(target: Path) -> bool:
    try:
        resolved = target.resolve()
    except OSError:
        return False
    return any(resolved == r or r in resolved.parents for r in ALLOWED_ROOTS)


def _spend_snapshot() -> dict:
    rep = spend_report.compute_spend_report(since_date="2026-12-15", fx=spend_report.DEFAULT_FX)
    anc = rep.get("anchor")
    out = {
        "credit_cad": rep["credit_cad"],
        "credit_usd": rep["credit_usd"],
        "safe_cap_usd": rep["safe_cap_usd"],
        "safe_cap_cad": rep["safe_cap_cad"],
        "spent_usd": rep["local_spent_usd"],
        "spent_cad": rep["local_spent_cad"],
        "remaining_cad": anc["anchored_remaining_cad"] if anc else rep["local_remaining_cad"],
        "remaining_usd": anc["anchored_remaining_usd"] if anc else rep["local_remaining_usd"],
        "local_remaining_cad": rep["local_remaining_cad"],
        "local_remaining_usd": rep["local_remaining_usd"],
        "images": rep["images"],
        "days_left": rep["days_left"],
        "expiry": rep["expiry"],
        "by_source": rep["by_source"],
        "anchor": anc,
    }
    return out


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Asset Foundry — Studio Review & Approval Hub</title>
<style>
  :root {
    --bg: #0f1015;
    --panel: #171923;
    --card: #1d202d;
    --border: #2c3144;
    --text: #eceef5;
    --muted: #939bb4;
    --accent: #f59e0b;
    --green: #22c55e;
    --blue: #38bdf8;
    --red: #ef4444;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    position: sticky; top: 0; z-index: 20;
    background: rgba(15, 16, 21, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
  }
  .top-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab {
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #111; border-color: var(--accent); }
  .spend-bar {
    display: flex; align-items: center; gap: 14px; font-size: 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px;
  }
  .spend-track { width: 110px; height: 8px; background: #262a3a; border-radius: 99px; overflow: hidden; }
  .spend-fill { height: 100%; background: linear-gradient(90deg, var(--green), var(--accent)); width: 1%; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px;
  }
  .pill {
    border: 1px solid var(--border); background: transparent; color: var(--muted);
    padding: 4px 10px; border-radius: 99px; cursor: pointer; font-size: 12px;
  }
  .pill.active { background: #2b3146; color: #fff; border-color: var(--blue); }
  input.search {
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 5px 10px; font-size: 13px; min-width: 210px;
  }
  .spacer { flex: 1; }
  main { padding: 18px 20px 60px; max-width: 1700px; margin: 0 auto; }
  .asset-shelf {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 18px;
  }
  .shelf-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
  }
  .asset-id {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; font-weight: 700; color: var(--accent);
    background: rgba(245,158,11,0.12); padding: 3px 8px; border-radius: 6px;
  }
  .cat-tag {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;
    color: var(--blue); background: rgba(56,189,248,0.12); padding: 3px 8px; border-radius: 6px;
  }
  .shelf-title { font-size: 16px; font-weight: 700; margin: 0; }
  .shelf-meta { font-size: 12px; color: var(--muted); display: flex; gap: 10px; align-items: center; }
  .ext-link { color: var(--blue); text-decoration: none; font-weight: 600; }
  .ext-link:hover { text-decoration: underline; }
  .variants-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 14px;
  }
  .vcard {
    background: var(--card); border: 2px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column;
  }
  .vcard.st-winner { border-color: var(--accent); box-shadow: 0 0 0 1px rgba(245,158,11,0.35); }
  .vcard.st-approved { border-color: var(--green); }
  .vcard.st-revise { border-color: var(--purple); }
  .vcard.st-rejected { border-color: #4b2329; opacity: 0.58; }
  .thumb-wrap {
    position: relative; height: 240px; display: flex; align-items: center; justify-content: center;
    cursor: zoom-in; overflow: hidden;
  }
  .bg-dark .thumb-wrap, .bg-dark .lb-stage { background: #101218; }
  .bg-light .thumb-wrap, .bg-light .lb-stage { background: #e5e7eb; }
  .bg-checker .thumb-wrap, .bg-checker .lb-stage {
    background-image: linear-gradient(45deg, #2a2e3d 25%, transparent 25%),
      linear-gradient(-45deg, #2a2e3d 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #2a2e3d 75%),
      linear-gradient(-45deg, transparent 75%, #2a2e3d 75%);
    background-size: 18px 18px;
    background-position: 0 0, 0 9px, 9px -9px, -9px 0;
    background-color: #1c1f2b;
  }
  .thumb-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; image-rendering: auto; }
  .thumb-wrap img.pixelated {
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    max-width: 96%;
    max-height: 92%;
    height: auto;
    width: auto;
  }
  .thumb-wrap img.pixelated.tall-px { height: 88%; width: auto; }
  .badge {
    position: absolute; top: 8px; right: 8px; font-size: 11px; font-weight: 700;
    padding: 3px 8px; border-radius: 99px; text-transform: uppercase; letter-spacing: 0.4px;
  }
  .b-pending { background: rgba(15,16,21,0.82); color: var(--muted); border: 1px solid var(--border); }
  .b-winner { background: var(--accent); color: #111; }
  .b-approved { background: var(--green); color: #081c0f; }
  .b-revise { background: var(--purple); color: #150b29; }
  .b-rejected { background: var(--red); color: #fff; }
  .kind-badge {
    position: absolute; top: 8px; left: 8px; font-size: 10px; font-weight: 700;
    background: rgba(15,16,21,0.84); color: var(--blue); padding: 2px 7px; border-radius: 6px;
  }
  .vbody { padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
  .vid-row { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }
  .vid { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); }
  .vlabel { font-size: 13px; font-weight: 600; }
  .vmeta { font-size: 11px; color: var(--muted); }
  .actions { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
  .act {
    border: 1px solid var(--border); background: #141722; color: var(--text);
    padding: 5px 4px; border-radius: 6px; cursor: pointer; font-size: 11px; font-weight: 600;
  }
  .act:hover { border-color: #6b7280; }
  .act.on-winner { background: var(--accent); color: #111; border-color: var(--accent); }
  .act.on-approved { background: var(--green); color: #052e16; border-color: var(--green); }
  .act.on-revise { background: var(--purple); color: #150b29; border-color: var(--purple); }
  .act.on-rejected { background: var(--red); color: #fff; border-color: var(--red); }
  .note-row { display: flex; align-items: center; gap: 6px; }
  .note-input {
    flex: 1; min-width: 0; background: #12141d; border: 1px solid var(--border); color: var(--text);
    border-radius: 6px; padding: 5px 8px; font-size: 12px;
  }
  .note-input:focus { outline: none; border-color: var(--purple); }
  .note-status { font-size: 10px; color: var(--muted); white-space: nowrap; min-width: 40px; text-align: right; }
  .note-status.saving { color: var(--accent); }
  .note-status.saved { color: var(--green); }
  .note-status.err { color: var(--red); }
  .playtest-link {
    color: var(--green); background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.35);
    padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; text-decoration: none;
  }
  .playtest-link:hover { background: rgba(34,197,94,0.22); }
  .empty { text-align: center; padding: 48px; color: var(--muted); }
  /* Lightbox */
  .modal {
    display: none; position: fixed; inset: 0; z-index: 100;
    background: rgba(8, 9, 13, 0.92); padding: 20px;
    flex-direction: column; gap: 12px;
  }
  .modal.open { display: flex; }
  .lb-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .lb-stage {
    flex: 1; min-height: 0; border-radius: 12px; border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center; overflow: auto; padding: 16px; position: relative;
  }
  .lb-stage img.fit { max-width: 100%; max-height: 100%; object-fit: contain; }
  .lb-stage img.pixelated { image-rendering: pixelated; image-rendering: crisp-edges; }
  .lb-stage img.px84 { height: 84px; width: auto; image-rendering: pixelated; image-rendering: crisp-edges; }
  .lb-stage img.px168 { height: 168px; width: auto; image-rendering: pixelated; image-rendering: crisp-edges; }
  .lb-stage img.px252 { height: 252px; width: auto; image-rendering: pixelated; image-rendering: crisp-edges; }
  .lb-stage img.native { max-width: none; max-height: none; }
  .lb-foot {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px;
  }
  .prompt-box { font-size: 12px; color: var(--muted); max-width: 720px; max-height: 54px; overflow: auto; }
  .svg-layers { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .svg-container svg { max-width: 100%; max-height: 68vh; height: auto; width: auto; }
  .workspace { display: flex; align-items: flex-start; max-width: 1920px; margin: 0 auto; }
  .sidebar {
    width: 270px; flex-shrink: 0; position: sticky; top: 108px; max-height: calc(100vh - 116px);
    overflow-y: auto; border-right: 1px solid var(--border); padding: 12px 10px 28px;
    background: rgba(15, 17, 23, 0.72);
  }
  .sidebar.hidden { display: none; }
  .sb-series {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--muted); padding: 10px 8px 4px;
  }
  .sb-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    width: 100%; text-align: left; background: transparent; border: 1px solid transparent;
    color: var(--text); padding: 5px 8px; border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .sb-item:hover { background: var(--panel-2); border-color: var(--border); }
  .sb-item.active { background: rgba(245, 166, 35, 0.14); border-color: rgba(245, 166, 35, 0.45); }
  .sb-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sb-badges { display: flex; gap: 4px; flex-shrink: 0; font-size: 10px; color: var(--muted); font-family: ui-monospace, monospace; }
  .sb-pill { padding: 1px 5px; border-radius: 99px; background: var(--panel-2); border: 1px solid var(--border); }
  .sb-pill.win { color: var(--gold); border-color: rgba(245,166,35,0.45); }
  .sb-pill.anim { color: #7cc4fa; border-color: rgba(124,196,250,0.35); }
  .workspace main { flex: 1; min-width: 0; padding: 16px 20px 64px; }
  .copy-id {
    cursor: pointer; user-select: all; transition: border-color 0.15s, background 0.15s;
  }
  .copy-id:hover { border-color: var(--accent); background: rgba(245,166,35,0.16); }
  .fs-code { font-family: ui-monospace, monospace; font-size: 11px; font-weight: 800; color: #0f1117; background: #edbe77; padding: 2px 7px; border-radius: 5px; letter-spacing: 0.3px; }
  .rollup-pills { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .rollup-pill {
    font-size: 11px; padding: 2px 8px; border-radius: 99px; background: var(--panel-2);
    border: 1px solid var(--border); color: var(--muted);
  }
  .rollup-pill.anim { color: #7cc4fa; border-color: rgba(124,196,250,0.35); }
  .rollup-pill.vars { color: #c4a7ff; border-color: rgba(196,167,255,0.35); }
  .rollup-pill.win { color: var(--gold); border-color: rgba(245,166,35,0.45); }
  .children-wrap {
    margin-top: 14px; padding-top: 12px; border-top: 1px dashed var(--border);
  }
  .slot-bar { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }
  .slot-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); margin-right: 4px; }
  .child-shelf {
    margin-top: 10px; padding: 10px 12px; border-radius: 9px;
    background: rgba(15, 17, 23, 0.55); border: 1px solid var(--border); border-left: 3px solid #3c6ea8;
  }
  .child-shelf.slot-variations { border-left-color: #9b72cf; }
  .child-shelf.slot-anim { border-left-color: #4aa3df; }
  .child-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 8px;
  }
  .lineage-crumb { font-size: 11px; font-family: ui-monospace, monospace; color: var(--muted); }
  .derived-tag {
    font-size: 10px; font-family: ui-monospace, monospace; color: #8ad4ff;
    background: rgba(74, 163, 223, 0.12); border: 1px solid rgba(74, 163, 223, 0.3);
    padding: 1px 6px; border-radius: 4px;
  }
  @media (max-width: 960px) { .sidebar { display: none; } }
  /* --- MKBHD Blind Arena (carteakey.dev editorial workbench style) --- */
  .arena-wrap {
    max-width: 1520px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px;
    --ba-rule: #2d3140; --ba-paper: #14161c; --ba-card: #1a1d26;
  }
  .arena-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    background: var(--ba-paper); border: 1px solid var(--ba-rule); border-radius: 2px; padding: 12px 15px;
  }
  .arena-prompts-strip { display: flex; flex-wrap: wrap; gap: 6px; }
  .arena-pbtn {
    border: 1px solid var(--ba-rule); background: var(--ba-paper); color: var(--muted);
    padding: 5px 10px; border-radius: 2px; cursor: pointer; font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600;
  }
  .arena-pbtn.active { background: rgba(245,158,11,0.16); color: var(--text); border-color: var(--accent); }
  .arena-pbtn.voted { border-color: rgba(34,197,94,0.55); color: #86efac; }
  .arena-brief {
    background: var(--ba-paper); border: 1px solid var(--ba-rule); border-radius: 2px; padding: 14px 16px;
  }
  .arena-brief h2 { margin: 0 0 6px; font-size: 18px; font-family: Georgia, "Iowan Old Style", serif; font-weight: 600; }
  .arena-brief .trap { font-size: 12px; font-family: ui-monospace, monospace; color: var(--accent); margin: 4px 0 8px; }
  .arena-brief .ptext { font-size: 14px; color: var(--text); line-height: 1.55; margin: 0; }
  .arena-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .arena-grid.is-dense { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 820px) { .arena-grid, .arena-grid.is-dense { grid-template-columns: 1fr; } }
  .arena-card {
    background: var(--ba-card); border: 1px solid var(--ba-rule); border-radius: 2px; overflow: hidden;
    display: flex; flex-direction: column;
  }
  .arena-card.is-winner { border-color: var(--accent); outline: 2px solid var(--accent); }
  .arena-card.is-runner { border-color: var(--blue); outline: 1px solid var(--blue); }
  .arena-img-wrap {
    aspect-ratio: 1 / 1; background: #0a0b0e; cursor: zoom-in; overflow: hidden; display: flex; align-items: center; justify-content: center;
  }
  .arena-img-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .arena-card-foot {
    padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; border-top: 1px solid var(--ba-rule);
  }
  .arena-card-meta { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 13px; }
  .arena-slot { font-family: ui-monospace, monospace; font-weight: 800; letter-spacing: 0.4px; }
  .arena-tier { font-size: 10px; font-family: ui-monospace, monospace; padding: 2px 6px; border-radius: 2px; border: 1px solid var(--ba-rule); color: var(--muted); text-transform: uppercase; }
  .arena-tier.local { color: #86efac; border-color: rgba(34,197,94,0.45); }
  .arena-tier.cloud { color: #7dd3fc; border-color: rgba(56,189,248,0.45); }
  .arena-actions { display: flex; gap: 6px; }
  .arena-actions button {
    flex: 1; padding: 6px 8px; border-radius: 2px; border: 1px solid var(--ba-rule);
    background: var(--ba-paper); color: var(--text); cursor: pointer; font-size: 12px;
    font-family: ui-monospace, monospace; font-weight: 600;
  }
  .arena-actions button.win-active { background: var(--accent); color: #0f1015; border-color: var(--accent); }
  .arena-actions button.run-active { background: rgba(56,189,248,0.22); color: #bae6fd; border-color: var(--blue); }
  .arena-wipe-frame {
    position: relative; width: min(100%, 780px); aspect-ratio: 1 / 1; margin: 0 auto;
    border: 1px solid var(--ba-rule); background: #0a0b0e; overflow: hidden; user-select: none;
  }
  .arena-wipe-frame img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block; }
  .arena-wipe-top { position: absolute; inset: 0; overflow: hidden; }
  .arena-wipe-div { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--accent); pointer-events: none; }
  .arena-wipe-tag {
    position: absolute; top: 10px; padding: 3px 8px; background: rgba(10,11,14,0.82); border: 1px solid var(--ba-rule);
    font-family: ui-monospace, monospace; font-size: 11px; font-weight: 700; color: #fff; pointer-events: none;
  }
  .arena-wipe-tag.l { left: 10px; } .arena-wipe-tag.r { right: 10px; }
  .arena-wipe-range { display: block; width: min(100%, 780px); margin: 10px auto 0; accent-color: var(--accent); }
  .ko-stage { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 820px) { .ko-stage { grid-template-columns: 1fr; } }
  .ko-card {
    background: var(--ba-card); border: 1px solid var(--ba-rule); border-radius: 2px; overflow: hidden;
    display: flex; flex-direction: column;
  }
  .ko-card:hover { border-color: var(--accent); }
  .ko-pick {
    width: 100%; padding: 12px; border: 0; border-top: 1px solid var(--ba-rule);
    background: var(--ba-paper); color: var(--text); font-size: 13px; font-family: ui-monospace, monospace; font-weight: 700; cursor: pointer;
  }
  .ko-pick:hover { background: var(--accent); color: #0f1015; }
  .lb-panel {
    background: var(--ba-paper); border: 1px solid var(--ba-rule); border-radius: 2px; padding: 16px;
  }
  .lb-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
  .lb-table th, .lb-table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--ba-rule); }
  .lb-table th { color: var(--muted); font-size: 11px; font-family: ui-monospace, monospace; text-transform: uppercase; letter-spacing: 0.5px; }
  .bar-track { height: 7px; background: #10121a; border-radius: 1px; overflow: hidden; min-width: 80px; }
  .bar-fill { height: 100%; background: var(--accent); }
</style>
</head>
<body class="bg-checker">
<header>
  <div class="top-row">
    <div class="brand">
      <h1>Asset Foundry</h1>
      <div class="tabs" id="projectTabs">
        <button class="tab" data-proj="all">All</button>
        <button class="tab" data-proj="18-dawns">18 Dawns (18D)</button>
        <button class="tab" data-proj="k-squared">K² Studios (K2)</button>
        <button class="tab" data-proj="overripe">Overripe (OVR)</button>
        <button class="tab" data-proj="arena">Blind Arena</button>
      </div>
    </div>
    <div class="spend-bar" id="spendBar">Loading spend…</div>
  </div>
  <div class="controls">
    <input class="search" id="searchBox" placeholder="Search Asset ID, name, prompt, tag…">
    <div id="catPills" style="display:flex;gap:5px;flex-wrap:wrap"></div>
    <div class="spacer"></div>
    <div id="statusPills" style="display:flex;gap:5px;flex-wrap:wrap">
      <button class="pill active" data-st="all">All</button>
      <button class="pill" data-st="unreviewed">Unreviewed</button>
      <button class="pill" data-st="reviewed">Reviewed</button>
      <button class="pill" data-st="pending">Pending</button>
      <button class="pill" data-st="winner">★ Winners</button>
      <button class="pill" data-st="approved">Approved</button>
      <button class="pill" data-st="revise">↻ Revise</button>
      <button class="pill" data-st="rejected">Rejected</button>
    </div>
    <button class="pill" id="bulkWaveBtn" title="Bulk mark currently visible pending variants as reviewed (approved)">✓ Mark wave reviewed</button>
    <button class="pill active" id="viewBtn" title="Toggle Hierarchical Tree vs Flat list">View: Tree</button>
    <button class="pill" id="sbBtn" title="Toggle entity hierarchy sidebar">☰ Sidebar</button>
    <button class="pill" id="bgBtn" title="Cycle preview backdrop">BG: Checker</button>
    <button class="pill" id="refreshBtn">↻ Refresh</button>
  </div>
</header>

<div class="workspace">
  <aside class="sidebar" id="sidebar"></aside>
  <main id="main"></main>
</div>

<div class="modal" id="lightbox">
  <div class="lb-head">
    <div style="display:flex;align-items:center;gap:10px">
      <span class="asset-id" id="lbId"></span>
      <strong id="lbTitle"></strong>
      <span class="vmeta" id="lbMeta"></span>
    </div>
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
      <button class="pill" data-zoom="fit">Fit</button>
      <button class="pill" data-zoom="px84">84px Game Scale</button>
      <button class="pill" data-zoom="px168">2× (168px)</button>
      <button class="pill" data-zoom="px252">3× Crisp (252px)</button>
      <button class="pill" data-zoom="native">1:1 Native</button>
      <button class="pill" id="lbSvgToggle" style="display:none">Inspect SVG Layers</button>
      <button class="pill" id="lbClose">Close (Esc)</button>
    </div>
  </div>
  <div class="lb-stage" id="lbStage"></div>
  <div class="lb-foot">
    <div class="prompt-box" id="lbPrompt"></div>
    <div id="lbActions" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"></div>
  </div>
</div>

<script>
let DATA = { assets: [], tree: [], spend: {} };
let ARENA = {
  data: null,
  promptIdx: 0,
  mode: 'grid', // 'grid' | 'compare' | 'knockout'
  density: 'large', // 'large' | 'dense'
  compareLeft: 0,
  compareRight: 1,
  wipePct: 50,
  revealed: false,
  koSession: {}, // prompt_id -> { queue, round, matches, champion }
  lbCandIdx: null,
};
let STATE = {
  project: (location.hash.replace('#', '') || 'all'),
  category: 'all',
  status: 'all',
  q: '',
  viewMode: 'tree',
  sidebarOpen: true,
  collapsed: {},
  slotFilter: {},
  bgIdx: 0,
  lb: null,
  zoom: 'fit',
  svgMode: false,
  animTimer: null,
};
const BGS = [
  { cls: 'bg-checker', label: 'BG: Checker' },
  { cls: 'bg-dark', label: 'BG: Dark' },
  { cls: 'bg-light', label: 'BG: Light' },
];

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function fetchData() {
  const res = await fetch('/api/assets');
  DATA = await res.json();
  renderSpend();
  renderCategories();
  renderAssets();
}

function renderSpend() {
  const s = DATA.spend || {};
  const anc = s.anchor || null;
  const shownSpent = anc ? (anc.anchored_spent_cad || 0) : (s.spent_cad || 0);
  const creditCad = s.credit_cad || 415.91;
  const pct = Math.min(100, Math.max(0.5, (shownSpent / creditCad) * 100));
  const detail = anc
    ? `<strong>$${shownSpent.toFixed(2)} CAD</strong> <span style="color:var(--muted)">GCP / $${creditCad.toFixed(2)} credit · $${(anc.available_after_reserve_cad||0).toFixed(2)} avail (est $${(s.spent_cad||0).toFixed(2)})</span>`
    : `<strong>$${(s.spent_cad||0).toFixed(2)} CAD</strong> <span style="color:var(--muted)">/ $${(s.safe_cap_cad||344).toFixed(0)} safe cap ($${creditCad.toFixed(2)} credit)</span>`;
  document.getElementById('spendBar').innerHTML = `
    <div>${detail}</div>
    <div class="spend-track"><div class="spend-fill" style="width:${pct}%"></div></div>
    <div style="color:var(--muted)">${s.images||0} imgs · <strong>${s.days_left??9}d</strong> left (${esc(s.expiry)})</div>
  `;
}

function renderCategories() {
  const cats = new Set(['all']);
  DATA.assets
    .filter(a => STATE.project === 'all' || a.project === STATE.project)
    .forEach(a => cats.add(a.category));
  const el = document.getElementById('catPills');
  el.innerHTML = [...cats].map(c =>
    `<button class="pill ${STATE.category===c?'active':''}" data-cat="${esc(c)}">${c==='all'?'All Types':esc(c)}</button>`
  ).join('');
  el.querySelectorAll('button').forEach(b => b.onclick = () => {
    STATE.category = b.dataset.cat;
    renderCategories();
    renderAssets();
  });
}

function copyText(text, el) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).catch(() => {});
  }
  if (el) {
    const prev = el.textContent;
    el.textContent = '✓ ' + text;
    setTimeout(() => { el.textContent = prev; }, 900);
  }
}

function statusMatches(status) {
  const st = status || 'pending';
  if (STATE.status === 'all') return true;
  if (STATE.status === 'reviewed') return st !== 'pending';
  if (STATE.status === 'unreviewed') return st === 'pending';
  return st === STATE.status;
}

function variantMatches(a, v, q, matchParent) {
  if (!statusMatches(v.review.status)) return false;
  if (!q || matchParent) return true;
  return [v.variant_id, v.label, v.prompt, v.review.note].join(' ').toLowerCase().includes(q);
}

function assetMatchesQuery(a, q) {
  if (!q) return true;
  return [a.id, a.code, a.name, a.series, a.category, a.slot, a.parent_id, ...(a.tags||[])].join(' ').toLowerCase().includes(q);
}

function filterTreeRoots() {
  const q = STATE.q.trim().toLowerCase();
  const roots = DATA.tree || [];
  const out = [];
  for (const r of roots) {
    if (STATE.project !== 'all' && r.project !== STATE.project) continue;
    const matchRootMeta = assetMatchesQuery(r, q);
    const catOkRoot = (STATE.category === 'all' || r.category === STATE.category);
    const matchedBase = catOkRoot ? r.variants.filter(v => variantMatches(r, v, q, matchRootMeta)) : [];

    const matchedChildren = [];
    for (const c of (r.children || [])) {
      const catOkChild = (STATE.category === 'all' || c.category === STATE.category || catOkRoot);
      if (!catOkChild) continue;
      const matchChildMeta = matchRootMeta || assetMatchesQuery(c, q);
      const cvars = c.variants.filter(v => variantMatches(c, v, q, matchChildMeta));
      if (cvars.length > 0) {
        matchedChildren.push({ ...c, _visibleVars: cvars });
      }
    }
    if (matchedBase.length > 0 || matchedChildren.length > 0) {
      out.push({ ...r, _visibleBase: matchedBase, _visibleChildren: matchedChildren });
    }
  }
  return out;
}

function renderSidebar(roots) {
  const sb = document.getElementById('sidebar');
  sb.classList.toggle('hidden', !STATE.sidebarOpen || STATE.viewMode !== 'tree');
  if (!STATE.sidebarOpen || STATE.viewMode !== 'tree') return;
  const groups = new Map();
  for (const r of roots) {
    const key = r.series || r.category || 'General';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  let html = `<div style="display:flex;justify-content:space-between;align-items:center;padding:0 8px 6px;border-bottom:1px solid var(--border);margin-bottom:4px">
    <span style="font-size:11px;font-weight:700;color:var(--muted)">ENTITY TREE (${roots.length})</span>
    <span style="font-size:10px;color:var(--muted)">click to jump</span>
  </div>`;
  for (const [series, items] of groups.entries()) {
    html += `<div class="sb-series">${esc(series)}</div>`;
    for (const r of items) {
      const st = r.stats || {};
      const anims = st.anim_count || 0;
      const wins = st.winners || 0;
      html += `<button class="sb-item" data-jump="${esc(r.id)}" title="${esc(r.id)} — ${esc(r.name)}">
        <span class="sb-name">${r.code ? `<code style="color:#edbe77;margin-right:4px">${esc(r.code)}</code>` : ``}${esc(r.name)}</span>
        <span class="sb-badges">
          ${wins ? `<span class="sb-pill win">★${wins}</span>` : ''}
          ${anims ? `<span class="sb-pill anim">${anims}a</span>` : ''}
          <span class="sb-pill">${st.total_variants || r.variants.length}v</span>
        </span>
      </button>`;
    }
  }
  sb.innerHTML = html;
  sb.querySelectorAll('.sb-item').forEach(btn => {
    btn.onclick = () => {
      const target = document.getElementById('entity-' + btn.dataset.jump);
      if (target) {
        STATE.collapsed[btn.dataset.jump] = false;
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        sb.querySelectorAll('.sb-item').forEach(x => x.classList.remove('active'));
        btn.classList.add('active');
      }
    };
  });
}

function renderChildShelf(parentNode, c) {
  const sl = c.slot || c.category || 'child';
  const slotCls = sl === 'variations' ? 'slot-variations' : (sl.startsWith('anim:') ? 'slot-anim' : '');
  const derived = c.derived_from ? `<span class="derived-tag">↳ from ${esc(c.derived_from)}</span>` : '';
  return `
    <div class="child-shelf ${slotCls}">
      <div class="child-head">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span class="lineage-crumb">${esc(parentNode.id)} › <strong>${esc(sl)}</strong></span>
          ${c.code ? `<span class="fs-code copy-id" data-copy="${esc(c.code)}" title="FromSoft Code (click to copy)">${esc(c.code)}</span>` : ``}<span class="asset-id copy-id" data-copy="${esc(c.id)}" title="Click to copy Asset ID">${esc(c.id)}</span>
          ${derived}
        </div>
        <span class="vmeta">${c._visibleVars.length} variant(s)</span>
      </div>
      <div class="variants-grid">
        ${c._visibleVars.map(v => renderVariantCard(c, v)).join('')}
      </div>
    </div>
  `;
}

function renderAssets() {
  document.querySelectorAll('#projectTabs .tab').forEach(t =>
    t.classList.toggle('active', t.dataset.proj === STATE.project)
  );
  const controls = document.querySelector('.controls');
  const sidebarEl = document.getElementById('sidebar');
  if (STATE.project === 'arena') {
    if (controls) controls.style.display = 'none';
    if (sidebarEl) sidebarEl.classList.add('hidden');
    if (!ARENA.data) {
      fetchArena();
    } else {
      renderArena();
    }
    return;
  }
  if (controls) controls.style.display = '';
  const viewBtn = document.getElementById('viewBtn');
  if (viewBtn) {
    viewBtn.textContent = STATE.viewMode === 'tree' ? 'View: Tree' : 'View: Flat';
    viewBtn.classList.toggle('active', STATE.viewMode === 'tree');
  }
  const main = document.getElementById('main');

  if (STATE.viewMode === 'tree' && DATA.tree && DATA.tree.length) {
    const roots = filterTreeRoots();
    renderSidebar(roots);
    if (!roots.length) {
      main.innerHTML = `<div class="empty">No entities match this filter yet.</div>`;
      return;
    }
    main.innerHTML = roots.map(r => {
      const ext = r.external_url ? `<a class="ext-link" href="${esc(r.external_url)}" target="_blank">Sprite Studio ↗</a>` : '';
      const playtest = r.playtest_url ? `<a class="playtest-link" href="${esc(r.playtest_url)}" target="_blank">Playtest / Compare ↗</a>` : '';
      const isCol = !!STATE.collapsed[r.id];
      const st = r.stats || {};
      const children = r._visibleChildren || [];
      const activeSlot = STATE.slotFilter[r.id] || 'all';
      const shownChildren = activeSlot === 'all' ? children : children.filter(c => (c.slot || c.category) === activeSlot);

      const slotButtons = children.length > 1 ? `
        <div class="slot-bar">
          <span class="slot-label">Children</span>
          <button class="pill ${activeSlot==='all'?'active':''}" data-slot-root="${esc(r.id)}" data-slot="all">All (${children.length})</button>
          ${children.map(c => {
            const sl = c.slot || c.category;
            return `<button class="pill ${activeSlot===sl?'active':''}" data-slot-root="${esc(r.id)}" data-slot="${esc(sl)}">${esc(sl)} (${c._visibleVars.length})</button>`;
          }).join('')}
        </div>
      ` : (children.length === 1 ? `<div class="slot-bar"><span class="slot-label">Nested Child</span></div>` : '');

      return `
        <section class="asset-shelf" id="entity-${esc(r.id)}">
          <div class="shelf-head">
            <div style="display:flex;align-items:center;gap:9px;flex-wrap:wrap">
              <button class="pill" data-collapse="${esc(r.id)}" style="padding:2px 7px">${isCol ? '▸' : '▾'}</button>
              ${r.code ? `<span class="fs-code copy-id" data-copy="${esc(r.code)}" title="FromSoft Inventory Code (click to copy)">${esc(r.code)}</span>` : ``}<span class="asset-id copy-id" data-copy="${esc(r.id)}" title="Click to copy Entity ID">${esc(r.id)}</span>
              <h2 class="shelf-title">${esc(r.name)}</h2>
              <span class="cat-tag">${esc(r.category)}</span>
              ${r.series ? `<span class="vmeta">· ${esc(r.series)}</span>` : ''}
            </div>
            <div class="rollup-pills">
              <span class="rollup-pill">${r._visibleBase.length} base</span>
              ${st.anim_count ? `<span class="rollup-pill anim">${st.anim_count} anims</span>` : ''}
              ${st.var_groups ? `<span class="rollup-pill vars">${st.var_groups} var pack</span>` : ''}
              ${st.winners ? `<span class="rollup-pill win">★ ${st.winners}</span>` : ''}
              ${playtest}
              ${ext}
            </div>
          </div>
          ${isCol ? '' : `
            ${r._visibleBase.length ? `<div class="variants-grid">${r._visibleBase.map(v => renderVariantCard(r, v)).join('')}</div>` : ''}
            ${children.length ? `<div class="children-wrap">${slotButtons}${shownChildren.map(c => renderChildShelf(r, c)).join('')}</div>` : ''}
          `}
        </section>
      `;
    }).join('');
    bindCardEvents(main);
    return;
  }

  // Flat View fallback
  document.getElementById('sidebar').classList.add('hidden');
  const q = STATE.q.trim().toLowerCase();
  const filtered = DATA.assets.filter(a => {
    if (STATE.project !== 'all' && a.project !== STATE.project) return false;
    if (STATE.category !== 'all' && a.category !== STATE.category) return false;
    const matchAsset = assetMatchesQuery(a, q);
    const matchingVars = a.variants.filter(v => variantMatches(a, v, q, matchAsset));
    return matchingVars.length > 0;
  });

  if (!filtered.length) {
    main.innerHTML = `<div class="empty">No assets match this filter yet.</div>`;
    return;
  }

  main.innerHTML = filtered.map(a => {
    const vars = a.variants.filter(v => statusMatches(v.review.status));
    const ext = a.external_url ? `<a class="ext-link" href="${esc(a.external_url)}" target="_blank">Sprite Studio ↗</a>` : '';
    const playtest = a.playtest_url ? `<a class="playtest-link" href="${esc(a.playtest_url)}" target="_blank">Playtest / Compare ↗</a>` : '';
    return `
      <section class="asset-shelf">
        <div class="shelf-head">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
            <span class="asset-id copy-id" data-copy="${esc(a.id)}" title="Click to copy Asset ID">${esc(a.id)}</span>
            <h2 class="shelf-title">${esc(a.name)}</h2>
            <span class="cat-tag">${esc(a.category)}</span>
            ${a.parent_id ? `<span class="derived-tag">↳ ${esc(a.lineage_path)}</span>` : ''}
            ${a.series ? `<span class="vmeta">· ${esc(a.series)}</span>` : ''}
          </div>
          <div class="shelf-meta">
            <span>${vars.length} variant(s)</span>
            ${playtest}
            ${ext}
          </div>
        </div>
        <div class="variants-grid">
          ${vars.map(v => renderVariantCard(a, v)).join('')}
        </div>
      </section>
    `;
  }).join('');
  bindCardEvents(main);
}

function bindCardEvents(main) {
  main.querySelectorAll('.copy-id').forEach(el => {
    el.onclick = e => { e.stopPropagation(); copyText(el.dataset.copy, el); };
  });
  main.querySelectorAll('[data-collapse]').forEach(btn => {
    btn.onclick = () => {
      const id = btn.dataset.collapse;
      STATE.collapsed[id] = !STATE.collapsed[id];
      renderAssets();
    };
  });
  main.querySelectorAll('[data-slot-root]').forEach(btn => {
    btn.onclick = () => {
      STATE.slotFilter[btn.dataset.slotRoot] = btn.dataset.slot;
      renderAssets();
    };
  });
  main.querySelectorAll('.thumb-wrap').forEach(el => {
    el.onclick = () => openLightbox(el.dataset.aid, el.dataset.vid);
  });
  main.querySelectorAll('.act').forEach(btn => {
    btn.onclick = () => submitReview(btn.dataset.aid, btn.dataset.vid, btn.dataset.proj, btn.dataset.status);
  });
  main.querySelectorAll('.note-input').forEach(inp => {
    let debounceTimer = null;
    let lastSaved = inp.value.trim();
    const statusEl = inp.parentElement && inp.parentElement.querySelector('.note-status');
    const setNoteState = (label, cls) => {
      if (!statusEl) return;
      statusEl.textContent = label;
      statusEl.className = 'note-status' + (cls ? ' ' + cls : '');
    };
    const saveNote = async () => {
      if (debounceTimer) { clearTimeout(debounceTimer); debounceTimer = null; }
      const val = inp.value.trim();
      if (val === lastSaved) return;
      const curStatus = inp.dataset.status === 'pending' && val ? 'revise' : inp.dataset.status;
      setNoteState('Saving…', 'saving');
      try {
        const res = await fetch('/api/review', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            asset_id: inp.dataset.aid,
            variant_id: inp.dataset.vid,
            project: inp.dataset.proj,
            status: curStatus,
            note: val,
          }),
        });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        lastSaved = val;
        inp.dataset.status = curStatus;
        // Keep in-memory state synced without re-rendering & losing cursor focus
        const pair = findPair(inp.dataset.aid, inp.dataset.vid);
        if (pair.v && pair.v.review) {
          pair.v.review.note = val;
          pair.v.review.status = curStatus;
        }
        setNoteState('Saved', 'saved');
      } catch (err) {
        setNoteState('Error', 'err');
      }
    };
    inp.oninput = () => {
      if (debounceTimer) clearTimeout(debounceTimer);
      setNoteState('…', 'saving');
      debounceTimer = setTimeout(saveNote, 600);
    };
    inp.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); saveNote(); } };
    inp.onblur = () => { saveNote(); };
  });
}

function isPixelArt(a, v) {
  if (typeof v.pixel_art === 'boolean') return v.pixel_art;
  const p = (v.path || '').toLowerCase();
  const tags = (a.tags || []).map(t => t.toLowerCase());
  return tags.includes('pixel-art') || tags.includes('84px') || p.includes('/art/pixel/') || p.includes('/pixel_previews/') || /-(84|144)\.(png|gif)$/.test(p);
}

function renderVariantCard(a, v) {
  const st = v.review.status || 'pending';
  const imgUrl = '/file?path=' + encodeURIComponent(v.path);
  const px = isPixelArt(a, v);
  const isAnimGif = (v.path || '').toLowerCase().endsWith('.gif');
  const kindTag = v.kind === 'svg' ? 'SVG LAYERS' : (isAnimGif ? (px ? 'PIXEL ANIM' : 'ANIM GIF') : (v.frames > 1 ? `SHEET · ${v.frames}f` : (px ? 'PIXEL ART' : '')));
  const imgCls = px ? ((v.height > 0 && v.height <= 260 && v.width <= v.height * 2.2) ? 'pixelated tall-px' : 'pixelated') : '';
  return `
    <div class="vcard st-${esc(st)}">
      <div class="thumb-wrap" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}">
        ${kindTag ? `<span class="kind-badge">${esc(kindTag)}</span>` : ''}
        <span class="badge b-${esc(st)}">${st==='winner'?'★ winner':esc(st)}</span>
        <img class="${imgCls}" src="${imgUrl}" loading="lazy" alt="${esc(v.variant_id)}">
      </div>
      <div class="vbody">
        <div class="vid-row">
          <span class="vlabel">${esc(v.label)}</span>
          <span class="vid copy-id" data-copy="${esc(v.variant_id)}" title="Click to copy Variant ID">${esc(v.variant_id)}</span>
        </div>
        <div class="vmeta">${v.width||'?'}×${v.height||'?'} · ${esc(v.model)} · $${(v.cost_usd||0).toFixed(3)}${v.playtest_url ? ` · <a class="ext-link" href="${esc(v.playtest_url)}" target="_blank">Compare ↗</a>` : ''}</div>
        <div class="actions">
          <button class="act ${st==='winner'?'on-winner':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="winner">★ Win</button>
          <button class="act ${st==='approved'?'on-approved':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="approved">✓ OK</button>
          <button class="act ${st==='revise'?'on-revise':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="revise">↻ Fix</button>
          <button class="act ${st==='rejected'?'on-rejected':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="rejected">✕ No</button>
        </div>
        <div class="note-row">
          <input class="note-input" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="${esc(st)}"
                 placeholder="Revision note (auto-saves)…" value="${esc(v.review.note || '')}">
          <span class="note-status">${v.review.note ? 'Saved' : ''}</span>
        </div>
      </div>
    </div>
  `;
}

async function submitReview(assetId, variantId, project, status, noteOverride) {
  let note = noteOverride;
  if (note === undefined) {
    const inp = document.querySelector(`.note-input[data-vid="${CSS.escape(variantId)}"]`);
    note = inp ? inp.value.trim() : '';
  }
  await fetch('/api/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ asset_id: assetId, variant_id: variantId, project, status, note }),
  });
  await fetchData();
  if (STATE.lb && STATE.lb.variant_id === variantId) {
    openLightbox(assetId, variantId);
  }
}

function findPair(aid, vid) {
  const a = DATA.assets.find(x => x.id === aid);
  const v = a && a.variants.find(x => x.variant_id === vid);
  return { a, v };
}

async function openLightbox(aid, vid) {
  if (STATE.animTimer) { clearInterval(STATE.animTimer); STATE.animTimer = null; }
  const { a, v } = findPair(aid, vid);
  if (!a || !v) return;
  STATE.lb = { asset_id: aid, variant_id: vid, project: a.project };
  STATE.svgMode = false;
  STATE.zoom = (isPixelArt(a, v) && v.height > 0 && v.height <= 260) ? 'px252' : 'fit';
  document.getElementById('lbId').textContent = v.variant_id;
  document.getElementById('lbTitle').textContent = `${a.name} — ${v.label}`;
  document.getElementById('lbMeta').textContent = `${v.width}×${v.height} · ${v.model} · $${(v.cost_usd||0).toFixed(3)}`;
  document.getElementById('lbPrompt').textContent = v.prompt || '(no prompt recorded)';

  const svgBtn = document.getElementById('lbSvgToggle');
  svgBtn.style.display = v.svg_path ? 'inline-block' : 'none';
  svgBtn.textContent = 'Inspect SVG Layers';
  svgBtn.onclick = () => { STATE.svgMode = !STATE.svgMode; renderLightboxStage(a, v); };

  renderLightboxStage(a, v);

  const st = v.review.status || 'pending';
  const actEl = document.getElementById('lbActions');
  actEl.innerHTML = `
    <button class="act ${st==='winner'?'on-winner':''}" data-s="winner">★ Winner (W)</button>
    <button class="act ${st==='approved'?'on-approved':''}" data-s="approved">✓ Approve (A)</button>
    <button class="act ${st==='revise'?'on-revise':''}" data-s="revise">↻ Revise (R)</button>
    <button class="act ${st==='rejected'?'on-rejected':''}" data-s="rejected">✕ Reject (X)</button>
  `;
  actEl.querySelectorAll('button').forEach(b =>
    b.onclick = () => submitReview(a.id, v.variant_id, a.project, b.dataset.s)
  );
  document.getElementById('lightbox').classList.add('open');
}

async function renderLightboxStage(a, v) {
  if (STATE.animTimer) { clearInterval(STATE.animTimer); STATE.animTimer = null; }
  const stage = document.getElementById('lbStage');
  const imgUrl = '/file?path=' + encodeURIComponent(v.path);

  if (STATE.svgMode && v.svg_path) {
    document.getElementById('lbSvgToggle').textContent = 'Show Flattened Preview';
    stage.innerHTML = '<div style="color:var(--muted)">Loading layered SVG…</div>';
    const rawSvg = await (await fetch('/file?path=' + encodeURIComponent(v.svg_path))).text();
    stage.innerHTML = `<div style="display:flex;flex-direction:column;gap:10px;align-items:center;width:100%">
      <div class="svg-layers" id="svgLayerControls"></div>
      <div class="svg-container" id="svgMount">${rawSvg}</div>
    </div>`;
    const svg = stage.querySelector('svg');
    const layers = svg ? [...svg.querySelectorAll('g, image')] : [];
    const ctrl = document.getElementById('svgLayerControls');
    ctrl.innerHTML = layers.map((el, i) => {
      const label = el.id || `${el.tagName} #${i+1}`;
      return `<label class="pill active" style="display:flex;gap:5px;align-items:center"><input type="checkbox" checked data-li="${i}"> ${esc(label)}</label>`;
    }).join('');
    ctrl.querySelectorAll('input').forEach(cb => {
      cb.onchange = () => { layers[+cb.dataset.li].style.display = cb.checked ? '' : 'none'; };
    });
    return;
  }

  document.getElementById('lbSvgToggle').textContent = 'Inspect SVG Layers';
  if (v.kind === 'spritesheet' && v.frames > 1) {
    stage.innerHTML = `
      <div style="display:flex;flex-direction:column;align-items:center;gap:12px">
        <canvas id="sheetCanvas" style="image-rendering:pixelated;border:1px solid var(--border);border-radius:8px"></canvas>
        <div style="display:flex;gap:8px;align-items:center">
          <button class="pill" id="spPlay">Pause</button>
          <span class="vmeta" id="spFrame">Frame 1/${v.frames}</span>
          <label class="vmeta">FPS: <input id="spFps" type="range" min="1" max="24" value="${v.fps||8}"></label>
        </div>
        <img class="${isPixelArt(a, v) ? 'pixelated' : ''}" src="${imgUrl}" style="max-height:110px;max-width:90vw;opacity:0.85;border:1px solid var(--border);border-radius:6px">
      </div>`;
    const img = new Image();
    img.src = imgUrl;
    img.onload = () => {
      const fw = Math.floor(img.width / v.frames), fh = img.height;
      const canvas = document.getElementById('sheetCanvas');
      const scale = Math.min(4, Math.max(1, Math.floor(320 / fh)));
      canvas.width = fw * scale; canvas.height = fh * scale;
      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = false;
      let idx = 0, playing = true;
      const draw = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, idx * fw, 0, fw, fh, 0, 0, canvas.width, canvas.height);
        const fEl = document.getElementById('spFrame');
        if (fEl) fEl.textContent = `Frame ${idx+1}/${v.frames}`;
      };
      draw();
      const restart = () => {
        if (STATE.animTimer) clearInterval(STATE.animTimer);
        const fps = +document.getElementById('spFps').value || 8;
        STATE.animTimer = setInterval(() => { if (playing) { idx = (idx + 1) % v.frames; draw(); } }, 1000 / fps);
      };
      restart();
      document.getElementById('spFps').oninput = restart;
      document.getElementById('spPlay').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
    };
    return;
  }

  const pxCls = isPixelArt(a, v) ? ' pixelated' : '';
  stage.innerHTML = `<img class="${STATE.zoom}${pxCls}" src="${imgUrl}" alt="${esc(v.variant_id)}">`;
}

function closeLightbox() {
  if (STATE.animTimer) { clearInterval(STATE.animTimer); STATE.animTimer = null; }
  STATE.lb = null;
  ARENA.lbCandIdx = null;
  document.getElementById('lightbox').classList.remove('open');
}

async function fetchArena() {
  const main = document.getElementById('main');
  main.innerHTML = `<div class="empty">Loading Blind Arena…</div>`;
  const res = await fetch('/api/arena');
  ARENA.data = await res.json();
  renderArena();
}

async function postArenaVote(payload) {
  const res = await fetch('/api/arena/vote', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  if (out.ok && ARENA.data) {
    ARENA.data.votes = out.votes;
    ARENA.data.leaderboard = out.leaderboard;
    renderArena();
  }
}

function getArenaVotesBucket() {
  if (!ARENA.data || !ARENA.data.manifest) return { grid: {}, knockout: {} };
  const aid = ARENA.data.manifest.arena_id || 'arena_v2';
  return (ARENA.data.votes && ARENA.data.votes[aid]) || { grid: {}, knockout: {} };
}

function ensureKoSession(promptObj) {
  const pid = promptObj.id;
  const saved = (getArenaVotesBucket().knockout || {})[pid];
  if (!ARENA.koSession[pid]) {
    if (saved && saved.champion) {
      ARENA.koSession[pid] = {
        done: true,
        champion: saved.champion,
        matches: saved.matches || [],
        queue: [],
        nextRound: [],
      };
    } else {
      const cands = (promptObj.candidates || []).map(c => c.contender_id);
      ARENA.koSession[pid] = {
        done: cands.length < 2,
        champion: cands.length === 1 ? cands[0] : null,
        matches: [],
        queue: cands.slice(),
        nextRound: [],
        roundNum: 1,
      };
    }
  }
  return ARENA.koSession[pid];
}

function openArenaLightbox(promptObj, candIdx) {
  const cands = promptObj.candidates || [];
  const cand = cands[candIdx];
  if (!cand) return;
  ARENA.lbCandIdx = candIdx;
  STATE.lb = { arenaPrompt: promptObj, candIdx };
  const meta = (ARENA.data.manifest.contenders || {})[cand.contender_id] || {};
  document.getElementById('lbId').textContent = ARENA.revealed ? (meta.label || cand.contender_id) : `Model ${cand.slot}`;
  document.getElementById('lbTitle').textContent = promptObj.title;
  document.getElementById('lbMeta').textContent = `${cand.width || '?'}×${cand.height || '?'} · ←/→ switch candidate`;
  document.getElementById('lbPrompt').textContent = promptObj.prompt;
  document.getElementById('lbSvgToggle').style.display = 'none';
  const imgUrl = `/file?path=${encodeURIComponent(cand.path)}`;
  document.getElementById('lbStage').innerHTML = `<img class="fit" src="${imgUrl}" alt="Model ${esc(cand.slot)}">`;
  const cur = (getArenaVotesBucket().grid || {})[promptObj.id] || {};
  document.getElementById('lbActions').innerHTML = `
    <button class="pill" id="lbPrevCand">← Prev</button>
    <button class="pill" id="lbNextCand">Next →</button>
    <button class="pill ${cur.winner===cand.contender_id?'active':''}" id="lbPickWin">★ Pick Winner (3pt)</button>
    <button class="pill ${cur.runner_up===cand.contender_id?'active':''}" id="lbPickRun">2nd Place (1pt)</button>
  `;
  document.getElementById('lbPrevCand').onclick = () => openArenaLightbox(promptObj, (candIdx - 1 + cands.length) % cands.length);
  document.getElementById('lbNextCand').onclick = () => openArenaLightbox(promptObj, (candIdx + 1) % cands.length);
  document.getElementById('lbPickWin').onclick = async () => {
    await postArenaVote({ mode: 'grid', prompt_id: promptObj.id, winner: cand.contender_id });
    openArenaLightbox(promptObj, candIdx);
  };
  document.getElementById('lbPickRun').onclick = async () => {
    await postArenaVote({ mode: 'grid', prompt_id: promptObj.id, runner_up: cand.contender_id });
    openArenaLightbox(promptObj, candIdx);
  };
  document.getElementById('lightbox').classList.add('open');
}

function renderArena() {
  const main = document.getElementById('main');
  if (!ARENA.data || !ARENA.data.available || !ARENA.data.manifest) {
    main.innerHTML = `<div class="empty">No Arena manifest found yet. Run <code>overripe arena run</code> on yeti, then click Refresh.</div>`;
    return;
  }
  const m = ARENA.data.manifest;
  const prompts = m.prompts || [];
  if (!prompts.length) {
    main.innerHTML = `<div class="empty">Arena manifest has 0 prompts.</div>`;
    return;
  }
  ARENA.promptIdx = Math.max(0, Math.min(ARENA.promptIdx, prompts.length - 1));
  const p = prompts[ARENA.promptIdx];
  const votes = getArenaVotesBucket();
  const gridVotedCount = Object.values(votes.grid || {}).filter(v => v && v.winner).length;
  const koVotedCount = Object.values(votes.knockout || {}).filter(v => v && v.champion).length;
  const manualLoaded = prompts.filter(pr => (pr.candidates || []).some(c => c.contender_id === 'chatgpt_2_6')).length;
  const lb = ARENA.data.leaderboard || { rankings: [], tier_summary: {} };

  const stripHtml = prompts.map((pr, idx) => {
    const isVoted = ARENA.mode === 'grid'
      ? Boolean((votes.grid || {})[pr.id]?.winner)
      : Boolean((votes.knockout || {})[pr.id]?.champion);
    return `<button class="arena-pbtn ${idx===ARENA.promptIdx?'active':''} ${isVoted?'voted':''}" data-apidx="${idx}">${String(idx+1).padStart(2,'0')}. ${esc(pr.id.replace(/_/g,' '))} ${isVoted?'✓':''}</button>`;
  }).join('');

  let bodyHtml = '';
  if (ARENA.mode === 'grid') {
    const pick = (votes.grid || {})[p.id] || {};
    bodyHtml = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
        <span style="font-size:11px;font-family:ui-monospace,monospace;color:var(--muted)">Click any image for zero-jump A/B flip (keys 1-${(p.candidates||[]).length} / ← →) & 1:1 native zoom</span>
        <div style="display:flex;gap:6px">
          <button class="pill ${ARENA.density==='large'?'active':''}" id="arenaDenLarge">2-Up Large</button>
          <button class="pill ${ARENA.density==='dense'?'active':''}" id="arenaDenDense">3-Up Overview</button>
        </div>
      </div>
      <div class="arena-grid ${ARENA.density==='dense'?'is-dense':''}">
        ${(p.candidates || []).map((c, cidx) => {
          const meta = (m.contenders || {})[c.contender_id] || {};
          const isW = pick.winner === c.contender_id;
          const isR = pick.runner_up === c.contender_id;
          const titleLabel = ARENA.revealed ? esc(meta.label || c.contender_id) : `Model ${esc(c.slot)}`;
          const badgeHtml = ARENA.revealed
            ? `<span class="arena-tier ${esc(meta.tier||'cloud')}">${esc(meta.tier||'cloud')}${c.elapsed_sec ? ` · ${c.elapsed_sec}s` : ''}</span>`
            : `<span class="arena-tier">Blinded</span>`;
          return `
            <article class="arena-card ${isW?'is-winner':''} ${isR?'is-runner':''}">
              <div class="arena-img-wrap" data-arena-zoom="${cidx}">
                <img src="/file?path=${encodeURIComponent(c.path)}" alt="Model ${esc(c.slot)}" loading="lazy">
              </div>
              <div class="arena-card-foot">
                <div class="arena-card-meta">
                  <span class="arena-slot">${titleLabel}</span>
                  ${badgeHtml}
                </div>
                <div class="arena-actions">
                  <button class="${isW?'win-active':''}" data-pick-win="${esc(c.contender_id)}">${isW?'★ Winner':'★ Pick Winner'}</button>
                  <button class="${isR?'run-active':''}" data-pick-run="${esc(c.contender_id)}">${isR?'2nd Place ✓':'2nd Place'}</button>
                </div>
              </div>
            </article>
          `;
        }).join('')}
      </div>
    `;
  } else if (ARENA.mode === 'compare') {
    const cands = p.candidates || [];
    const lIdx = Math.min(ARENA.compareLeft, Math.max(0, cands.length - 1));
    const rIdx = Math.min(ARENA.compareRight, Math.max(0, cands.length - 1));
    const lc = cands[lIdx], rc = cands[rIdx];
    const opts = sel => cands.map((c, i) => {
      const meta = (m.contenders || {})[c.contender_id] || {};
      const lbl = ARENA.revealed ? (meta.label || c.contender_id) : `Model ${c.slot}`;
      return `<option value="${i}" ${i===sel?'selected':''}>${esc(lbl)}</option>`;
    }).join('');
    const lLbl = lc ? (ARENA.revealed ? (((m.contenders||{})[lc.contender_id]||{}).label || lc.contender_id) : `Model ${lc.slot}`) : '';
    const rLbl = rc ? (ARENA.revealed ? (((m.contenders||{})[rc.contender_id]||{}).label || rc.contender_id) : `Model ${rc.slot}`) : '';
    bodyHtml = `
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <span class="arena-tier">Left</span><select id="arenaCmpL" class="pill">${opts(lIdx)}</select>
        <span class="arena-tier">Right</span><select id="arenaCmpR" class="pill">${opts(rIdx)}</select>
        ${lc ? `<button class="pill" data-pick-win="${esc(lc.contender_id)}">★ Pick ${esc(lLbl)}</button>` : ''}
        ${rc ? `<button class="pill" data-pick-win="${esc(rc.contender_id)}">★ Pick ${esc(rLbl)}</button>` : ''}
      </div>
      ${lc && rc ? `
        <div class="arena-wipe-frame">
          <img src="/file?path=${encodeURIComponent(rc.path)}" alt="${esc(rLbl)}">
          <div class="arena-wipe-top" id="arenaWipeTop" style="clip-path:inset(0 ${100 - ARENA.wipePct}% 0 0)">
            <img src="/file?path=${encodeURIComponent(lc.path)}" alt="${esc(lLbl)}">
          </div>
          <div class="arena-wipe-div" id="arenaWipeDiv" style="left:${ARENA.wipePct}%"></div>
          <span class="arena-wipe-tag l">${esc(lLbl)}</span>
          <span class="arena-wipe-tag r">${esc(rLbl)}</span>
        </div>
        <input type="range" min="0" max="100" value="${ARENA.wipePct}" class="arena-wipe-range" id="arenaWipeRange">
      ` : ''}
    `;
  } else {
    const ko = ensureKoSession(p);
    const candById = Object.fromEntries((p.candidates || []).map(c => [c.contender_id, c]));
    if (ko.done && ko.champion) {
      const champCand = candById[ko.champion];
      const meta = (m.contenders || {})[ko.champion] || {};
      const label = ARENA.revealed ? esc(meta.label || ko.champion) : `Model ${esc(champCand ? champCand.slot : '?')}`;
      bodyHtml = `
        <div class="lb-panel">
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px">
            <div><strong>Prompt Knockout Champion:</strong> <span style="color:var(--accent);font-weight:800">${label}</span> (${ko.matches.length} matches decided)</div>
            <button class="pill" id="koReplayBtn">↻ Replay Bracket for This Prompt</button>
          </div>
          ${champCand ? `<div style="margin-top:12px;max-width:460px"><img src="/file?path=${encodeURIComponent(champCand.path)}" style="width:100%;border-radius:10px;border:2px solid var(--accent)"></div>` : ''}
        </div>
      `;
    } else {
      const leftId = ko.queue[0];
      const rightId = ko.queue[1];
      const leftC = candById[leftId];
      const rightC = candById[rightId];
      const renderKoSide = (cand, sideKey, sideLabel) => {
        if (!cand) return '';
        const meta = (m.contenders || {})[cand.contender_id] || {};
        const name = ARENA.revealed ? esc(meta.label || cand.contender_id) : `Model ${esc(cand.slot)}`;
        return `
          <div class="ko-card">
            <div class="arena-img-wrap" style="aspect-ratio:1/1" data-arena-zoom="${(p.candidates||[]).indexOf(cand)}">
              <img src="/file?path=${encodeURIComponent(cand.path)}" alt="${name}">
            </div>
            <button class="ko-pick" data-ko-win="${esc(cand.contender_id)}" data-ko-lose="${esc(sideKey==='L'?rightId:leftId)}">
              Pick ${sideLabel}: ${name}
            </button>
          </div>
        `;
      };
      bodyHtml = `
        <div style="font-size:12px;color:var(--muted)">1v1 Knockout — Round ${ko.roundNum || 1} · ${ko.queue.length + ko.nextRound.length} contenders remaining (click winner or press <strong>1</strong> / <strong>2</strong>)</div>
        <div class="ko-stage">
          ${renderKoSide(leftC, 'L', 'Left [1]')}
          ${renderKoSide(rightC, 'R', 'Right [2]')}
        </div>
      `;
    }
  }

  let revealHtml = '';
  if (ARENA.revealed) {
    const maxPts = Math.max(1, ...(lb.rankings || []).map(r => r.points || 0));
    const ts = lb.tier_summary || {};
    revealHtml = `
      <section class="lb-panel">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px">
          <h3 style="margin:0">Revealed Leaderboard (${lb.voted_grid_prompts || 0}/${lb.total_prompts || 0} Grid · ${lb.voted_ko_prompts || 0}/${lb.total_prompts || 0} KO)</h3>
          <div style="display:flex;gap:10px;font-size:12px">
            <span class="arena-tier cloud">Cloud: ${(ts.cloud||{}).points||0} pts (${(ts.cloud||{}).wins||0} wins)</span>
            <span class="arena-tier local">Local RTX 4070: ${(ts.local||{}).points||0} pts (${(ts.local||{}).wins||0} wins)</span>
          </div>
        </div>
        <table class="lb-table">
          <thead><tr><th>#</th><th>Model</th><th>Tier</th><th>Points</th><th>1st</th><th>2nd</th><th>KO W-L</th><th>Categories Won</th></tr></thead>
          <tbody>
            ${(lb.rankings || []).map((r, idx) => {
              const cats = Object.entries(r.by_category || {}).map(([k, v]) => `${k.replace(/_/g,' ')} (${v})`).join(', ') || '—';
              const pct = Math.round(((r.points || 0) / maxPts) * 100);
              return `
                <tr>
                  <td><strong>${idx+1}</strong></td>
                  <td><strong>${esc(r.label)}</strong></td>
                  <td><span class="arena-tier ${esc(r.tier)}">${esc(r.tier)}</span></td>
                  <td>
                    <div style="display:flex;align-items:center;gap:8px">
                      <strong>${r.points}</strong>
                      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
                    </div>
                  </td>
                  <td>${r.total_prompt_wins}</td>
                  <td>${r.grid_runner_ups}</td>
                  <td>${r.ko_match_wins}-${r.ko_match_losses}</td>
                  <td style="color:var(--muted);font-size:12px">${esc(cats)}</td>
                </tr>
              `;
            }).join('')}
          </tbody>
        </table>
      </section>
    `;
  }

  main.innerHTML = `
    <div class="arena-wrap">
      <div class="arena-bar">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <strong>${esc(m.title)}</strong>
          <span class="arena-tier">${gridVotedCount}/${prompts.length} Grid Voted · ${koVotedCount}/${prompts.length} KO</span>
          <span class="arena-tier ${manualLoaded===prompts.length?'local':''}">ChatGPT 2.6 Drop: ${manualLoaded}/${prompts.length}</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button class="pill ${ARENA.mode==='grid'?'active':''}" id="arenaModeGrid">Grid Pick</button>
          <button class="pill ${ARENA.mode==='compare'?'active':''}" id="arenaModeCompare">A/B Wipe</button>
          <button class="pill ${ARENA.mode==='knockout'?'active':''}" id="arenaModeKo">1v1 Knockout</button>
          <button class="pill ${ARENA.revealed?'active':''}" id="arenaRevealBtn">${ARENA.revealed ? 'Hide Identities' : 'Reveal Leaderboard'}</button>
          <button class="pill" id="arenaExportBtn">Export Votes JSON</button>
          <button class="pill" id="arenaResetBtn">Reset Votes</button>
        </div>
      </div>

      <div class="arena-prompts-strip">${stripHtml}</div>

      <section class="arena-brief">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
          <h2>${String(ARENA.promptIdx+1).padStart(2,'0')}. ${esc(p.title)}</h2>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="arena-tier">${esc(p.category.replace(/_/g,' '))}</span>
            ${p.anchor_v1 ? `<span class="arena-tier cloud">v1 anchor</span>` : `<span class="arena-tier local">2026 stress test</span>`}
            <button class="pill" id="arenaPrevPrompt">← Prev</button>
            <button class="pill" id="arenaNextPrompt">Next →</button>
          </div>
        </div>
        ${p.trap_note ? `<div class="trap">Trap: ${esc(p.trap_note)}</div>` : ''}
        <p class="ptext">${esc(p.prompt)}</p>
      </section>

      ${bodyHtml}
      ${revealHtml}
    </div>
  `;

  main.querySelectorAll('[data-apidx]').forEach(b => b.onclick = () => {
    ARENA.promptIdx = Number(b.dataset.apidx);
    renderArena();
  });
  main.querySelectorAll('[data-arena-zoom]').forEach(el => el.onclick = () => {
    openArenaLightbox(p, Number(el.dataset.arenaZoom));
  });
  main.querySelectorAll('[data-pick-win]').forEach(b => b.onclick = () => {
    const cid = b.dataset.pickWin;
    const cur = (votes.grid || {})[p.id] || {};
    postArenaVote({ mode: 'grid', prompt_id: p.id, winner: cur.winner === cid ? null : cid });
  });
  main.querySelectorAll('[data-pick-run]').forEach(b => b.onclick = () => {
    const cid = b.dataset.pickRun;
    const cur = (votes.grid || {})[p.id] || {};
    postArenaVote({ mode: 'grid', prompt_id: p.id, runner_up: cur.runner_up === cid ? null : cid });
  });
  main.querySelectorAll('[data-ko-win]').forEach(b => b.onclick = () => {
    advanceKnockout(p, b.dataset.koWin, b.dataset.koLose);
  });
  const replay = document.getElementById('koReplayBtn');
  if (replay) replay.onclick = () => {
    delete ARENA.koSession[p.id];
    const cands = (p.candidates || []).map(c => c.contender_id);
    ARENA.koSession[p.id] = { done: false, champion: null, matches: [], queue: cands.slice(), nextRound: [], roundNum: 1 };
    renderArena();
  };
  document.getElementById('arenaModeGrid').onclick = () => { ARENA.mode = 'grid'; renderArena(); };
  document.getElementById('arenaModeCompare').onclick = () => { ARENA.mode = 'compare'; renderArena(); };
  document.getElementById('arenaModeKo').onclick = () => { ARENA.mode = 'knockout'; renderArena(); };
  const denL = document.getElementById('arenaDenLarge');
  if (denL) denL.onclick = () => { ARENA.density = 'large'; renderArena(); };
  const denD = document.getElementById('arenaDenDense');
  if (denD) denD.onclick = () => { ARENA.density = 'dense'; renderArena(); };
  const cmpL = document.getElementById('arenaCmpL');
  if (cmpL) cmpL.onchange = () => { ARENA.compareLeft = Number(cmpL.value); renderArena(); };
  const cmpR = document.getElementById('arenaCmpR');
  if (cmpR) cmpR.onchange = () => { ARENA.compareRight = Number(cmpR.value); renderArena(); };
  const wr = document.getElementById('arenaWipeRange');
  if (wr) wr.oninput = () => {
    ARENA.wipePct = Number(wr.value);
    const t = document.getElementById('arenaWipeTop');
    const d = document.getElementById('arenaWipeDiv');
    if (t) t.style.clipPath = `inset(0 ${100 - ARENA.wipePct}% 0 0)`;
    if (d) d.style.left = `${ARENA.wipePct}%`;
  };
  document.getElementById('arenaRevealBtn').onclick = () => { ARENA.revealed = !ARENA.revealed; renderArena(); };
  document.getElementById('arenaPrevPrompt').onclick = () => { ARENA.promptIdx = (ARENA.promptIdx - 1 + prompts.length) % prompts.length; renderArena(); };
  document.getElementById('arenaNextPrompt').onclick = () => { ARENA.promptIdx = (ARENA.promptIdx + 1) % prompts.length; renderArena(); };
  document.getElementById('arenaResetBtn').onclick = () => {
    if (confirm('Reset all Blind Arena votes?')) {
      ARENA.koSession = {};
      postArenaVote({ action: 'reset' });
    }
  };
  document.getElementById('arenaExportBtn').onclick = () => {
    const blob = new Blob([JSON.stringify({ votes: ARENA.data.votes, leaderboard: ARENA.data.leaderboard }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `${m.arena_id || 'arena'}-votes.json`; a.click();
    URL.revokeObjectURL(url);
  };
}

function advanceKnockout(promptObj, winnerId, loserId) {
  const ko = ensureKoSession(promptObj);
  ko.matches.push({ winner: winnerId, loser: loserId });
  ko.queue = ko.queue.slice(2);
  ko.nextRound.push(winnerId);
  if (ko.queue.length === 1) {
    ko.nextRound.push(ko.queue.shift());
  }
  if (ko.queue.length === 0) {
    if (ko.nextRound.length === 1) {
      ko.champion = ko.nextRound[0];
      ko.done = true;
      postArenaVote({ mode: 'knockout', prompt_id: promptObj.id, champion: ko.champion, matches: ko.matches });
      return;
    }
    ko.queue = ko.nextRound;
    ko.nextRound = [];
    ko.roundNum = (ko.roundNum || 1) + 1;
  }
  renderArena();
}

document.querySelectorAll('#projectTabs .tab').forEach(t => t.onclick = () => {
  STATE.project = t.dataset.proj;
  STATE.category = 'all';
  location.hash = STATE.project === 'all' ? '' : STATE.project;
  renderCategories();
  renderAssets();
});
document.querySelectorAll('#statusPills .pill').forEach(p => p.onclick = () => {
  STATE.status = p.dataset.st;
  document.querySelectorAll('#statusPills .pill').forEach(x => x.classList.toggle('active', x === p));
  renderAssets();
});
document.getElementById('searchBox').oninput = e => { STATE.q = e.target.value; renderAssets(); };
document.getElementById('viewBtn').onclick = () => {
  STATE.viewMode = STATE.viewMode === 'tree' ? 'flat' : 'tree';
  renderAssets();
};
document.getElementById('sbBtn').onclick = () => {
  STATE.sidebarOpen = !STATE.sidebarOpen;
  renderAssets();
};
document.getElementById('bgBtn').onclick = () => {
  STATE.bgIdx = (STATE.bgIdx + 1) % BGS.length;
  document.body.className = BGS[STATE.bgIdx].cls;
  document.getElementById('bgBtn').textContent = BGS[STATE.bgIdx].label;
};
document.getElementById('bulkWaveBtn').onclick = async () => {
  const cards = [...document.querySelectorAll('#main .note-input')];
  const pendingItems = cards
    .filter(el => (el.dataset.status || 'pending') === 'pending')
    .map(el => ({ asset_id: el.dataset.aid, variant_id: el.dataset.vid, project: el.dataset.proj }));
  if (!pendingItems.length) {
    alert('No unreviewed/pending variants are currently visible.');
    return;
  }
  const label = STATE.q.trim() ? ` matching "${STATE.q.trim()}"` : '';
  if (!confirm(`Mark ${pendingItems.length} visible pending variant(s)${label} as reviewed (approved)? Winners & revisions are preserved.`)) {
    return;
  }
  const res = await fetch('/api/review/bulk', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ items: pendingItems, status: 'approved', only_if_pending: true }),
  });
  const out = await res.json();
  if (!out.ok) {
    alert('Bulk review failed: ' + (out.error || res.status));
    return;
  }
  await fetchData();
};
document.getElementById('refreshBtn').onclick = () => {
  if (STATE.project === 'arena') fetchArena();
  else fetchData();
};
document.getElementById('lbClose').onclick = closeLightbox;
document.querySelectorAll('[data-zoom]').forEach(b => b.onclick = () => {
  STATE.zoom = b.dataset.zoom;
  if (STATE.lb) {
    const { a, v } = findPair(STATE.lb.asset_id, STATE.lb.variant_id);
    if (a && v) renderLightboxStage(a, v);
  }
});
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (STATE.lb && STATE.lb.arenaPrompt) {
    const cands = STATE.lb.arenaPrompt.candidates || [];
    if (e.key === 'Escape') closeLightbox();
    if (e.key === 'ArrowLeft') openArenaLightbox(STATE.lb.arenaPrompt, (STATE.lb.candIdx - 1 + cands.length) % cands.length);
    if (e.key === 'ArrowRight') openArenaLightbox(STATE.lb.arenaPrompt, (STATE.lb.candIdx + 1) % cands.length);
    if (/^[1-9]$/.test(e.key)) {
      const idx = Number(e.key) - 1;
      if (idx < cands.length) openArenaLightbox(STATE.lb.arenaPrompt, idx);
    }
    return;
  }
  if (STATE.project === 'arena' && ARENA.mode === 'knockout' && !STATE.lb && ARENA.data?.manifest) {
    const p = ARENA.data.manifest.prompts[ARENA.promptIdx];
    const ko = p && ARENA.koSession[p.id];
    if (ko && !ko.done && ko.queue.length >= 2) {
      if (e.key === '1') advanceKnockout(p, ko.queue[0], ko.queue[1]);
      if (e.key === '2') advanceKnockout(p, ko.queue[1], ko.queue[0]);
    }
    return;
  }
  if (!STATE.lb) return;
  if (e.key === 'Escape') closeLightbox();
  if (e.key.toLowerCase() === 'w') submitReview(STATE.lb.asset_id, STATE.lb.variant_id, STATE.lb.project, 'winner');
  if (e.key.toLowerCase() === 'a') submitReview(STATE.lb.asset_id, STATE.lb.variant_id, STATE.lb.project, 'approved');
  if (e.key.toLowerCase() === 'r') submitReview(STATE.lb.asset_id, STATE.lb.variant_id, STATE.lb.project, 'revise');
  if (e.key.toLowerCase() === 'x') submitReview(STATE.lb.asset_id, STATE.lb.variant_id, STATE.lb.project, 'rejected');
});

fetchData();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write(f"[foundry] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: dict, code: int = 200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/assets":
            proj = (qs.get("project") or [None])[0]
            self._send_json({
                "assets": foundry.load_all_enriched(proj),
                "tree": foundry.build_tree(proj),
                "spend": _spend_snapshot(),
            })
            return

        if parsed.path == "/api/tree":
            proj = (qs.get("project") or [None])[0]
            self._send_json({
                "tree": foundry.build_tree(proj),
                "spend": _spend_snapshot(),
            })
            return

        if parsed.path == "/api/arena":
            self._send_json(load_arena_payload())
            return

        if parsed.path == "/api/queue":
            proj = (qs.get("project") or [None])[0]
            assets = foundry.load_all_enriched(proj)
            winners, revisions, pending = [], [], []
            for a in assets:
                for v in a["variants"]:
                    st = v["review"]["status"]
                    row = {"asset_id": a["id"], "project": a["project"], "category": a["category"],
                           "variant_id": v["variant_id"], "path": v["path"], "note": v["review"]["note"]}
                    if st == "winner":
                        winners.append(row)
                    elif st == "revise":
                        revisions.append(row)
                    elif st == "pending":
                        pending.append(row)
            self._send_json({"winners": winners, "revisions": revisions, "pending": pending})
            return

        if parsed.path == "/file":
            raw_path = (qs.get("path") or [""])[0]
            target = Path(raw_path)
            if not raw_path or not _path_allowed(target) or not target.is_file():
                self.send_error(404, "File not found or not allowed")
                return
            mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=300")
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length") or "0")
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if parsed.path == "/api/arena/vote":
            try:
                self._send_json(save_arena_vote(body))
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, code=400)
            return
        if parsed.path == "/api/review/bulk":
            try:
                items = list(body.get("items") or [])
                if not items and (body.get("wave") or body.get("project")):
                    rows = foundry.query_assets(
                        project=body.get("project") or None,
                        wave=body.get("wave") or None,
                    )
                    for a in rows:
                        for v in a["variants"]:
                            items.append({
                                "asset_id": a["asset_id"],
                                "variant_id": v["variant_id"],
                                "project": a["project"],
                            })
                result = foundry.bulk_update_reviews(
                    items,
                    status=str(body.get("status") or "approved"),
                    note=str(body.get("note") or ""),
                    only_if_pending=bool(body.get("only_if_pending", True)),
                )
                self._send_json({"ok": True, **result})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, code=400)
            return
        if parsed.path != "/api/review":
            self.send_error(404, "Not found")
            return
        try:
            saved = foundry.save_review(
                asset_id=body["asset_id"],
                variant_id=body["variant_id"],
                status=body["status"],
                note=body.get("note", ""),
                project=body.get("project", ""),
            )
            self._send_json({"ok": True, "review": saved})
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, code=400)


def main():
    ap = argparse.ArgumentParser(description="Run Asset Foundry Review Dashboard.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8232)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Asset Foundry listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
