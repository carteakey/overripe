# Review Notes

Living review log for `overripe` (formerly `nanoghibli`): what the 2026-11-16 restructure and public cleanup did, what the 2026-11-17 follow-up review found and fixed, and the remaining product/release calls.

---

## Round 1 — 2026-11-16: Library/Workflows Split, Public Cleanup & Rename (`v3.0.0`)

### Architecture (`overripe` package)
- **`overripe/core/`** (the library): Gemini/Vertex client (`client.py`), model catalog & rotation (`catalog.py`), styles (`styles.py`), single-image & concurrent restyling (`stylize.py`), Gemini Batch API + job registry (`batch.py`), manual ChatGPT Images queue (`manual.py`), shared `stylize_scenes()` engine (`run.py`), photo discovery (`inputs.py`), per-model cost meter (`models.py`), and config loading (`config.py`).
- **`overripe/video/`** (`pip install -e ".[video]"`): scene/motion extraction (`extract.py`), multimodal Director script (`director.py`), Veo clip generation (`veo.py`), and OpenCV/GIF assembly (`assemble.py`). Image workflows no longer require OpenCV.
- **`overripe/workflows/`** (`overripe <workflow>`): `images` (replaces `--mode photo`), `batch submit`, `batch pull`, `grid`, `trailer` (replaces `--mode video`), `stills`, `sequence`, and `audit`.

### Styles & Fixes
- Neutral `painterly` default preset; `watercolor` and `ghibli-homage` (the original prompt word for word, preserving prior batch keys) as presets; `--style-text` and `--style-file` for custom prompts with `FAITHFUL` appended automatically.
- **Per-style caching:** stylized images (`data/cache/stylized/<style>/`) and synced Veo segments (`data/cache/segments/<style>/`) are isolated by style so cached frames never bleed across styles.
- Fixed crash in `batch submit` caused by reading an undefined `--top_k` flag.
- Merged account-free CI (`CAR-202`): pinned `requirements.lock`, GitHub Actions workflow, socket network guard (`tests/conftest.py`), 85 passing tests, plus a live Nano Banana 2 smoke run ($0.07 initial, $0.0003 cached rerun).

### History & Public Repo Cleanup
- Purged `screenrant.md`, copied Google API docs (`api*.txt`), `api-pricing.md`, `run_30s_sample.log`, and the non-git email address across rewritten history; pre-rewrite backup saved under `~/repos/.backups/nanoghibli-2026-11-16-*`.
- Renamed repository, package, and CLI from `nanoghibli` to `overripe`.
- Stale remote feature branches were deleted (`origin` now holds only `master`).

---

## Round 2 — 2026-11-17: Codebase & Release-Readiness Review

### Fixed (`96 passed`)

- [x] **Remove leftover `RATE_LIMITS.md` dashboard dump.** `RATE_LIMITS.md` was an unformatted 235-line copy-paste from a personal AI Studio usage table; removed alongside the earlier `api*.txt` cleanup.
- [x] **Make the video Director prompt style-neutral.** `overripe/video/director.py` still prompted Gemini as a `"Studio Ghibli director"` regardless of `--style`; updated to `"animation director"` and guarded in `tests/test_styles.py`.
- [x] **Replace dead Linear tracker links.** Updated `README.md` and `TODO.md` from the retired Linear project URL to [GitHub Issues](https://github.com/carteakey/overripe/issues).
- [x] **Skip `thought` draft images in Batch API results (`overripe/core/batch.py`).** `process_batch_results()` previously grabbed the first `inlineData` part without checking `part.get("thought")`, which could save Gemini 3 Flash/Pro's intermediate thinking draft instead of the final render and poison the global cache. Also wired Batch `usageMetadata` into `UsageMetrics`.
- [x] **Fix Batch API input MIME types and transcode unsupported inline formats (`overripe/core/batch.py`).** `_frame_to_request()` previously hardcoded `"mimeType": "image/jpeg"` even for `.png`, `.webp`, `.bmp`, `.tiff`, and `.heic` files. `.jpg`/`.png`/`.webp` now send their real MIME type, and other supported formats transcode cleanly to PNG bytes in memory.
- [x] **Map `pro-2k` to a real provider model ID + `2K` image config (`overripe/core/catalog.py`, `stylize.py`, `batch.py`).** `gemini-3-pro-image-preview-2k` was sent verbatim as the API `model=` name. Added `api_model_and_image_size()` so API calls target `gemini-3-pro-image-preview` with `image_size="2K"` (and `response_modalities=["TEXT", "IMAGE"]` in sync mode) while keeping `pro_2k` separate in cache slugs and pricing.
- [x] **Write checkpoint JSON files atomically (`overripe/core/config.py`).** Added `atomic_write_json()` (`mkstemp` + `os.replace`) across `scenes.json`, `batch_jobs.json`, `chatgpt_manual_queue.json`, `director_script.json`, and `veo_progress.json` so a mid-run interrupt cannot leave truncated JSON and break `--session_id` resume. Closed `Image.open()` handles with context managers in `stylize.py` and `grid.py`.
- [x] **Align `batch submit` and `batch pull` model aliases and photo discovery (`batch_submit.py`, `batch_pull.py`, `inputs.py`).** `batch pull` now accepts `--model` / `--model_id` and normalizes aliases (fixing cache-slug mismatches like `--model_id nano-banana-2`), and both batch commands share `list_photo_paths()` (case-insensitive suffixes including `.heic`/`.tif`/`.bmp`).
- [x] **Print per-model image counts and `[batch 50%]` in cost summaries (`overripe/core/models.py`).** `UsageMetrics.__str__()` previously listed only `self.tokens`, hiding which image models ran (and the `[batch 50%]` tag) on Batch, Imagen, and OpenAI runs.
- [x] **Keep `load_dotenv()` out of library code (`overripe/core/client.py`).** Removed `load_dotenv()` from `resolve_genai_config()` so library calls and unit tests are not mutated by a local `.env` in `cwd` (CLI entrypoints still load `.env`).
- [x] **Polish CLI & video edge cases (`cli.py`, `common.py`, `veo.py`, `trailer.py`, `stills.py`, `sequence.py`).** Added `overripe --version` and `overripe batch --help`; silenced the missing-`config.yaml` warning unless `--config` was explicitly passed; wired `config.yaml`'s `models.animator` (`name`, `person_generation`) into `generate_scene_video()`; namespaced `session_id` per input video when multiple videos share `--session_id`; and changed FFmpeg audio mapping to optional (`-map 1:a:0?`) so silent source videos do not fail muxing.
- [x] **Isolate test output directories (`tests/test_extractor.py`, `tests/test_animator.py`).** Replaced hardcoded `tests/test_output` with `tempfile.mkdtemp()`.

---

### Open Decisions (Needs Owner Call)

- [x] **Choose and add a `LICENSE` + PyPI metadata.** Added MIT `LICENSE` and PyPI `license`, `authors`, `keywords`, `classifiers`, and `[project.urls]` in `pyproject.toml`.
- [x] **Make per-photo scene descriptions opt-in (or parallel) for `overripe images`.** Parallelized `get_scene_description()` via `ThreadPoolExecutor` in `overripe/core/run.py` and added `--describe` / `--no-describe` CLI flag (default on).
- [x] **Global CLI output and cache locations (`pipx install overripe`).** Added `resolve_cache_base()` (`OVERRIPE_CACHE_DIR` -> `./data/cache` inside a repo checkout -> `~/.cache/overripe`), `-o / --output` on `overripe images`, and automatic side-by-side `gallery.html`.
- [x] **Single dependency source of truth & Python 3.12+ CI.** Recompiled `requirements.lock` directly from `pyproject.toml --all-extras`, removed redundant `requirements.txt`, and expanded `.github/workflows/ci.yml` to a Python `3.11` / `3.12` / `3.13` matrix.
- [x] **CLI flag naming consistency.** Added hyphenated primary flags (`--stylizer-model`, `--session-id`, `--input-dir`, `--top-p`, `--top-k`, etc.) across all workflows while keeping underscore aliases for backwards compatibility.
- [ ] **Release & GitHub PR cache housekeeping.**
  - Tag `v3.0.0` (or `v3.1.0`) and add an `overripe` row to the Forge `Projects` board if tracking public releases there.
  - PR #1 and PR #2 on GitHub still hold pre-rewrite commit objects in GitHub's PR cache; if you want the old Screen Rant file completely unreachable via PR commit hashes, either ask GitHub Support to purge cached PR commits or delete and recreate `carteakey/overripe` (0 stars, 0 forks).

---

## Round 3 — 2026-12-08: Nano Banana 3, AI Studio Hardening & Naming Note

- [x] **Nano Banana 3 (`gemini-nano-banana-3`) integration.** Added `nano-banana-3` / `nb3` (1K) plus `nb3-2k`, `nb3-4k`, `nb3-8k` variants across `catalog.py`, `models.py`, `stylize.py`, `batch.py`, and `grid.py`. Verified live against Google AI Studio (`supported_actions=['generateContent', 'countTokens', 'batchGenerateContent']`).
- [x] **Google AI Studio hardening.** Added `--aistudio` / `--ai-studio` and `--api-key` CLI flags across workflows, fixed `GOOGLE_API_KEY` backend inference in `client.py`, set `config.yaml` `use_vertexai: null` so `.env` works cleanly, moved AI Studio to Option A in `.env.example`, and fixed `metrics.add_image()` overcounting on retries in `stylize.py`.
- [x] **Added `ghibli-full` style preset (`107 passed`).** Kept `ghibli-homage` untouched (restrained / realistic-background hybrid on NB3) and added `ghibli-full` for warm, luminous full-frame 90s Studio Ghibli anime renders (characters + hand-painted watercolor/gouache backgrounds).

### Naming Decision

- **Current name (`overripe`):** Strong — distinctive, trademark-safe, and the Nano Banana pun ("gone soft and painterly") is clever. The only downsides are that it's tied to the Nano Banana inside joke and sounds slightly "spoiled" out of context.
- **Future alternative (only saved candidate):** **`gouache`** — opaque watercolor paint used for classic Studio Ghibli backgrounds; short, warm, zero IP risk, and model-agnostic. All other alternative names discarded.
