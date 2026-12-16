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
    entries = spend_report.load_entries("2026-12-15", spend_report.DEFAULT_FX)
    total_usd = sum(e["usd"] for e in entries)
    total_cad = sum(e["cad"] for e in entries)
    total_imgs = sum(e["images"] for e in entries)
    by_src: dict[str, dict] = {}
    for e in entries:
        b = by_src.setdefault(e["source"], {"images": 0, "usd": 0.0, "cad": 0.0})
        b["images"] += e["images"]
        b["usd"] += e["usd"]
        b["cad"] += e["cad"]
    today = datetime.date.today()
    days_left = max(0, (spend_report.EXPIRY_DATE - today).days)
    safe_cap_usd = 248.0
    safe_cap_cad = round(safe_cap_usd * spend_report.DEFAULT_FX, 2)
    return {
        "credit_cad": spend_report.CREDIT_CAD_START,
        "credit_usd": round(spend_report.CREDIT_CAD_START / spend_report.DEFAULT_FX, 2),
        "safe_cap_usd": safe_cap_usd,
        "safe_cap_cad": safe_cap_cad,
        "spent_usd": round(total_usd, 2),
        "spent_cad": round(total_cad, 2),
        "remaining_cad": round(spend_report.CREDIT_CAD_START - total_cad, 2),
        "remaining_usd": round((spend_report.CREDIT_CAD_START - total_cad) / spend_report.DEFAULT_FX, 2),
        "images": total_imgs,
        "days_left": days_left,
        "expiry": spend_report.EXPIRY_DATE.isoformat(),
        "by_source": by_src,
    }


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
  .note-input {
    width: 100%; background: #12141d; border: 1px solid var(--border); color: var(--text);
    border-radius: 6px; padding: 5px 8px; font-size: 12px;
  }
  .note-input:focus { outline: none; border-color: var(--purple); }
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
      <button class="pill" data-st="pending">Pending</button>
      <button class="pill" data-st="winner">★ Winners</button>
      <button class="pill" data-st="approved">Approved</button>
      <button class="pill" data-st="revise">↻ Revise</button>
      <button class="pill" data-st="rejected">Rejected</button>
    </div>
    <button class="pill" id="bgBtn" title="Cycle preview backdrop">BG: Checker</button>
    <button class="pill" id="refreshBtn">↻ Refresh</button>
  </div>
</header>

<main id="main"></main>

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
let DATA = { assets: [], spend: {} };
let STATE = {
  project: (location.hash.replace('#', '') || 'all'),
  category: 'all',
  status: 'all',
  q: '',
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
  const pct = Math.min(100, Math.max(0.5, ((s.spent_cad || 0) / (s.safe_cap_cad || 344)) * 100));
  document.getElementById('spendBar').innerHTML = `
    <div><strong>$${(s.spent_cad||0).toFixed(2)} CAD</strong> <span style="color:var(--muted)">/ $${(s.safe_cap_cad||344).toFixed(0)} safe cap ($${(s.credit_cad||355.92).toFixed(2)} credit)</span></div>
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

function renderAssets() {
  document.querySelectorAll('#projectTabs .tab').forEach(t =>
    t.classList.toggle('active', t.dataset.proj === STATE.project)
  );
  const q = STATE.q.trim().toLowerCase();
  const filtered = DATA.assets.filter(a => {
    if (STATE.project !== 'all' && a.project !== STATE.project) return false;
    if (STATE.category !== 'all' && a.category !== STATE.category) return false;
    const matchAsset = !q || [a.id, a.name, a.series, a.category, ...(a.tags||[])].join(' ').toLowerCase().includes(q);
    const matchingVars = a.variants.filter(v => {
      if (STATE.status !== 'all' && v.review.status !== STATE.status) return false;
      if (!q || matchAsset) return true;
      return [v.variant_id, v.label, v.prompt, v.review.note].join(' ').toLowerCase().includes(q);
    });
    return matchingVars.length > 0;
  });

  const main = document.getElementById('main');
  if (!filtered.length) {
    main.innerHTML = `<div class="empty">No assets match this filter yet.</div>`;
    return;
  }

  main.innerHTML = filtered.map(a => {
    const vars = a.variants.filter(v => STATE.status === 'all' || v.review.status === STATE.status);
    const ext = a.external_url ? `<a class="ext-link" href="${esc(a.external_url)}" target="_blank">Open in Sprite Studio ↗</a>` : '';
    return `
      <section class="asset-shelf">
        <div class="shelf-head">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
            <span class="asset-id">${esc(a.id)}</span>
            <h2 class="shelf-title">${esc(a.name)}</h2>
            <span class="cat-tag">${esc(a.category)}</span>
            ${a.series ? `<span class="vmeta">· ${esc(a.series)}</span>` : ''}
          </div>
          <div class="shelf-meta">
            <span>${vars.length} variant(s)</span>
            ${ext}
          </div>
        </div>
        <div class="variants-grid">
          ${vars.map(v => renderVariantCard(a, v)).join('')}
        </div>
      </section>
    `;
  }).join('');

  // Bind card events
  main.querySelectorAll('.thumb-wrap').forEach(el => {
    el.onclick = () => openLightbox(el.dataset.aid, el.dataset.vid);
  });
  main.querySelectorAll('.act').forEach(btn => {
    btn.onclick = () => submitReview(btn.dataset.aid, btn.dataset.vid, btn.dataset.proj, btn.dataset.status);
  });
  main.querySelectorAll('.note-input').forEach(inp => {
    const saveNote = () => {
      const curStatus = inp.dataset.status === 'pending' && inp.value.trim() ? 'revise' : inp.dataset.status;
      submitReview(inp.dataset.aid, inp.dataset.vid, inp.dataset.proj, curStatus, inp.value.trim());
    };
    inp.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); inp.blur(); } };
    inp.onblur = saveNote;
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
          <span class="vid">${esc(v.variant_id)}</span>
        </div>
        <div class="vmeta">${v.width||'?'}×${v.height||'?'} · ${esc(v.model)} · $${(v.cost_usd||0).toFixed(3)}</div>
        <div class="actions">
          <button class="act ${st==='winner'?'on-winner':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="winner">★ Win</button>
          <button class="act ${st==='approved'?'on-approved':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="approved">✓ OK</button>
          <button class="act ${st==='revise'?'on-revise':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="revise">↻ Fix</button>
          <button class="act ${st==='rejected'?'on-rejected':''}" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="rejected">✕ No</button>
        </div>
        <input class="note-input" data-proj="${esc(a.project)}" data-aid="${esc(a.id)}" data-vid="${esc(v.variant_id)}" data-status="${esc(st)}"
               placeholder="Revision note (Enter to save)…" value="${esc(v.review.note || '')}">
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
  document.getElementById('lightbox').classList.remove('open');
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
document.getElementById('bgBtn').onclick = () => {
  STATE.bgIdx = (STATE.bgIdx + 1) % BGS.length;
  document.body.className = BGS[STATE.bgIdx].cls;
  document.getElementById('bgBtn').textContent = BGS[STATE.bgIdx].label;
};
document.getElementById('refreshBtn').onclick = fetchData;
document.getElementById('lbClose').onclick = closeLightbox;
document.querySelectorAll('[data-zoom]').forEach(b => b.onclick = () => {
  STATE.zoom = b.dataset.zoom;
  if (STATE.lb) {
    const { a, v } = findPair(STATE.lb.asset_id, STATE.lb.variant_id);
    if (a && v) renderLightboxStage(a, v);
  }
});
document.addEventListener('keydown', e => {
  if (!STATE.lb || e.target.tagName === 'INPUT') return;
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
                "spend": _spend_snapshot(),
            })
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
        if parsed.path != "/api/review":
            self.send_error(404, "Not found")
            return
        length = int(self.headers.get("Content-Length") or "0")
        body = json.loads(self.rfile.read(length).decode("utf-8"))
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
