# overripe

Restyle folders of images with Gemini's image models (Nano Banana 2 and Pro), in batch, cached and cost-tracked.
A small library, and a few workflows built on it.

The name is a nod to [Nano Banana](https://gemini.google/overview/image-generation/), the late-night LMArena codename
(two of a product manager's nicknames, smushed together) that stuck to Google's image model: an overripe banana has
gone soft, the way a photo goes painterly here. Formerly *nanoghibli*.

```bash
overripe images photos/ --style watercolor
overripe images photos/ --style-text "a linocut print, two colours" --batch
```

- **Batch API at half price** (`--batch`): frames go to the Gemini Batch API, asynchronous, usually done in minutes.
- **Never pay twice:** every restyled image is cached by its source file's hash, model and style, across all runs.
- **Resume after a quota stop:** progress is written as it goes; rerun with the same `--session_id`.
- **Costs per run:** printed at the end, per model, with the batch rate where it applied.
- **Model rotation:** spread a run across models' separate daily limits (`--stylizer_models flash,pro-2k`).
- **Scene context:** each image gets a one-line description (Flash-Lite) that is put in its prompt.

## Library and workflows

```
overripe/
  core/        the library: what every workflow builds on
    client.py    Google AI Studio or Vertex AI client
    catalog.py   model ids, aliases (flash, pro, pro-2k), rotation
    styles.py    the style presets, custom styles, and the "keep the source" instruction
    stylize.py   restyle one image, or a list concurrently
    batch.py     the Gemini Batch API: submit, poll, collect, a job registry for resuming
    manual.py    the ChatGPT Images fallback: a queue you fill by hand
    run.py       stylize_scenes(): descriptions, cache, rotation, batch or concurrent, progress
    inputs.py    finding images in a folder
    models.py    types, pricing and the cost meter
    config.py    config.yaml
  video/       library parts for video (install the [video] extra)
    extract.py   frames per scene (scene detection and motion), or by a director's script
    director.py  Gemini watches a low-res proxy and writes an edit script
    veo.py       a Veo clip per scene
    assemble.py  frames to video
  workflows/   one command each: `overripe <workflow>`
    images.py        restyle folders of images
    batch_submit.py  submit a folder to the Batch API and return (`overripe batch submit`)
    batch_pull.py    collect a submitted batch (`overripe batch pull`)
    grid.py          compare image models and prompts
    trailer.py       restyle a video into a trailer
    stills.py        a stills-only trailer from restyled frames and the source audio
    sequence.py      a trailer from a numbered sequence of restyled frames
    audit.py         audit trailer frame sets, contact sheets
```

A new workflow is a module in `workflows/` with a `main(argv)`, added to `WORKFLOWS` in `overripe/cli.py`; it calls
`core.run.stylize_scenes()` for the restyling and adds what comes before and after.

## Setup

CPython 3.11 or later. `requirements.lock` pins the whole dependency graph (every extra) for 3.11, as CI uses it.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e .              # the library and the image workflows
.venv/bin/pip install -e ".[video]"     # plus the video workflows (OpenCV, scene detection); they also need ffmpeg
```

Keys go in `.env` (see `.env.example`): `GEMINI_API_KEY` for Google AI Studio, or `GOOGLE_GENAI_USE_VERTEXAI=true` with
`GOOGLE_CLOUD_PROJECT` for Vertex AI (or pass `--vertexai --project <id>`). The Batch API path needs AI Studio; on
Vertex the run falls back to concurrent requests. OpenAI models in a rotation need `OPENAI_API_KEY` and the `[openai]` extra.

## Styles

| `--style` | Look |
|---|---|
| `painterly` (default) | a hand-painted illustration: clean outlines, restrained painted texture |
| `watercolor` | loose watercolor: transparent washes, soft edges |
| `ghibli-homage` | the project's original prompt, kept as an example of a fuller style |

Or bring your own: `--style-text "..."` or `--style-file style.txt`. Every style ends with the same instruction to keep
the source's composition, colours and framing and invent nothing (`FAITHFUL` in `core/styles.py`). Each style has its own
cache folder (`data/cache/stylized/<style>/`), so a cached image is only reused for the style that made it.
`style:` in `config.yaml` sets a default.

## Images

```bash
overripe images data/input/my_photos/ --stylizer_model pro --session_id my_collection
```

- Output: `data/output/<session_id>/stylized_frames/`, with `scenes.json` (descriptions, what is done).
- **Models:** `--stylizer_model pro` (Nano Banana Pro), `flash` (Nano Banana 2), or `nano-banana` (Gemini 2.5 Flash
  Image, a larger daily pool). `--stylizer_models flash,pro-2k,gpt-image-1.5-high-fidelity,pro` round-robins across
  models' separate daily limits.
- **Manual ChatGPT fallback:** put `chatgpt-manual` in the rotation when the API limits are tight. The run writes a
  queue to `data/output/<session_id>/manual_chatgpt/README.md`; save the ChatGPT Images results under the listed
  `uploads/` names and rerun the same `--session_id` to import them.
- **Batch:** `--batch` blocks while it polls. The job is recorded in `data/output/<session_id>/batch_jobs.json`, so a
  restarted run picks up the same job instead of submitting again. To submit and come back later instead:
  `overripe batch submit --input_dir ... --session_dir ...`, then `overripe batch pull --job_name ...`.
- **Resuming:** if a daily quota runs out, the run stops with `Daily quota exhausted` and saves where it got to.
  Rerun with the same `--session_id` after the reset; finished images are skipped.

## Trailer (video)

```bash
overripe trailer my_video.mp4 --use_director --use_veo --session_id final_trailer
overripe trailer my_video.mp4 --use_director --skip_video     # restyle only, before spending Veo quota
```

0. **Director** (`--use_director`): Gemini watches a low-res proxy of the whole video in one pass and writes an edit
   script (dialogue, action, landscape; how important each scene is), so frames are sampled more densely where it
   matters. One global pass rather than chunks: the model sees setups and payoffs together, and there are no chunk
   boundaries to reconcile. Very long videos (90+ minutes) would need a sliding window.
1. **Frames** per scene, by the script, or by scene detection and motion.
2. **Restyle:** the same engine as `images`.
3. **Assemble:** the restyled frames with the source audio, or (`--use_veo`) one Veo clip per scene, each conformed
   to its scene's exact length (`setpts`) so the audio stays in sync, then concatenated.

Every phase saves its state (`scenes.json`, `veo_progress.json`, `batch_jobs.json`): a rerun with the same
`--session_id` skips finished scenes and picks up pending Veo segments. Veo allows about 10 clips a day.

### Still-frame trailers

`overripe sequence` assembles a trailer from a numbered sequence of restyled stills at exact timing, filling
missing, title and black frames from the source:

```bash
overripe sequence --preset clean_still_trailer \
  --image_dir data/output/<session_id>/stylized_frames --audio_source data/input/trailer.mp4 \
  --output data/output/<session_id>/trailer.mp4 --input_fps 12 --output_fps 12 --expected_frames 1290 \
  --width 1920 --height 1080 --source_image_dir data/input/<trailer>/frames \
  --title_source_ranges 49-63 --tail_source_range 1130-1289 --overlay_letterbox_pixels 129 --fill_missing
```

The `clean_still_trailer` preset gives generated frames a stable cover fit, crops a source frame's own bars before
fitting it, keeps true-black source frames, and merges the title and tail ranges into the source overrides.
`--overlay_letterbox_pixels` lays fixed bars over everything, so mixed source and generated frames do not pulse.
For a version where missing frames flash back to the source, use `--source_flash_for_missing` instead of `--fill_missing`.

`overripe audit` compares source and restyled frames and builds contact sheets; `overripe stills` builds a
stills-only trailer from restyled images and the source audio. `--help` on each for the options.

## Model comparison grid

`overripe grid` runs a prompt library (`prompts/image_grid.yaml`) through Nano Banana Pro, Nano Banana 2 and Imagen 4,
and writes the images, a CSV leaderboard, an HTML report and a manual lane for ChatGPT Images.

```bash
overripe grid --prepare_only --session_id image_grid_test     # the grid and the ChatGPT instructions, no API calls
overripe grid --session_id image_grid_test
overripe grid --session_id image_grid_test --score_existing   # after saving the ChatGPT images
```

## Development

The tests make no network calls and need no keys: `tests/conftest.py` fails any socket connection. CI
(`.github/workflows/ci.yml`) runs the same gates on every push and pull request.

```bash
.venv/bin/pip install -r requirements.lock -e . --no-deps
env -u GEMINI_API_KEY -u GOOGLE_API_KEY -u OPENAI_API_KEY .venv/bin/python -m pytest --strict-config --strict-markers -q
```

`requirements.txt` is the human-edited input list; after changing it, regenerate the lock and review the diff:

```bash
uv pip compile --universal --python-version 3.11 --no-annotate --output-file requirements.lock requirements.txt
```

Committed work is tracked in the [Linear project](https://linear.app/carteakey/project/nanoghibli-7904a51da414);
`TODO.md` holds only speculative ideas.
