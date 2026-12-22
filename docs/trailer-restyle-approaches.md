# Trailer & Video Restyling Approaches in `overripe`

A complete technical reference of every video-restyling approach tested and benchmarked across the *Logan* Trailer #1 ("Hurt", `107.48s`, `2,577` frames @ `23.976 fps`, `2.40:1` active cinema crop `y=140..940` inside `1920×1080`) iterations — from v1 stills through v2 Veo, v3 controlled experiments, v3 Hybrid production, and local RTX 4070 V2V options.

---

## 1. Master Comparison Matrix

| # | Approach | Models / Tech | Motion Fidelity (`grid_cos` vs Source) | Zoom-Drift Control | Temporal Smoothness | Safety / Refusal Risk | Full-Trailer Cost (107s) | Best Use Case |
|---|---|---|---:|---|---|---|---:|---|
| **0** | **v1 Independent Frame Stills** | Legacy Gemini image model (`12fps`, per-frame) | High (tracks source) | Poor (letterbox zoom pulse if uncropped) | **Poor** (heavy frame-to-frame flicker & face boil) | Low–Med | ~$15–$25 | Legacy baseline only — superseded by Grid-Lock |
| **1** | **v2 Fixed-Matte Veo + Batch Flashes** | `gemini-3.8-flash` + NB3 2K + `veo-3.1-fast` (1-frame) + `veo-3.1-generate` (2-frame) + NB3 Batch 1K (`<1s` flashes) | Low (`0.195` mean across 33 shots) | **Poor on 1-frame shots** (compensating pan-ins / dolly-ins; `+0.28 px/f` on `S13`) | **Very High** (silky 24fps, fixed `y=140..940` matte) | Low (`1/33` filtered: `S21`) | **`$28.76`** | Fast baseline with clean cards/black beats, but feels like "animated postcards" |
| **2** | **v3 Opt 1 — Zero-Drift Veo** | `gemini-4-neon` (`8fps`) Motion Director + 2-image chained NB3 2K `start→end` + Veo 3.1 Full 1080p (`last_frame`, `negative_prompt`, `generate_audio=False`) + end-proximity trim | High on portraits/gestures (`0.76–0.94` in shootout; `0.382` full trailer) | **Strong** (`S13` border rad `0.282 → 0.001 px/f`; kills mid-clip head turns) | **Very High** (silky 24fps native 1080p) | Low (`35561575` on rare close-ups; gentle retry works) | `~$20–$30` | **Close-up actor portraits & emotional hero shots** where 24fps fluidity matters and NB3 grids hit safety filters |
| **3** | **v3 Opt 2A — NB3 4K `2×3` Grid-Lock (`8fps` "on threes")** | Chained `1944×1296` `2×3` storyboard strips -> single `gemini-nano-banana-3` 4K call (`4992×3328`), auto-sliced, held at native `8fps` | **Very High** (`0.767` mean across 17 action shots; up to `0.993`!) | **Near-Zero** (`-78%` radial zoom error vs v2: `0.560 → 0.123 px/f`) | **High** (lowest flow-comp flicker `2.693`; authentic theatrical anime cel cadence) | **High on close-up actor faces** (`IMAGE_PROHIBITED_CONTENT` on `S16`, `S25`, `S33`, `S49`) | `~$15–$17` (`$0.027/frame`) | **Wide shots, walking, vehicles, parallax, dissolves, hand choreography & action** |
| **4** | **v3 Opt 2B — Grid-Lock + DIS Flow `24fps` Blend** | Same NB3 4K `2×3` Grid-Lock + OpenCV DIS optical-flow warping between 8fps keys | **Very High** (`0.628` pixel-level cosine) | **Near-Zero** | Moderate (double-edge ink ghosting on in-betweens: `4.963` flicker vs `2.693` for 8fps) | Same as Opt 2A | `~$15–$17` | Generally **not preferred** over crisp native `8fps` Opt 2A |
| **5** | **v3 Opt 3 — OpenCV Dense DIS Optical-Flow Warp** | Pure Python `cv2.DISOpticalFlow` forward/backward cycle-consistent warp on v2 NB3 keyframes | **Very High** (`0.85–0.95` flow cosine, `~0` excess zoom) | **Exact** (zero AI zoom) | Clean on locked 2-anchor portraits (`21%` disocc); **smears on action** (`68–76%` peak disocc) | **Zero** (local CPU) | **`$0.00`** | **Automated QA metric gate** + `$0` rescue fallback for locked dual-anchor portraits (`S21` `0.263 → 0.793`) |
| **6** | **Local GPU V2V (RTX 4070 12GB — Audited)** | (A) Wan 2.1/2.2 VACE (`1.3B`/`14B Q4` ComfyUI)<br>(B) C++ EbSynth + sparse NB3 keys<br>(C) Practical-RIFE / Vulkan (`2×`) | High (source-conditioned) | Exact | (A) Soft `480p` upscale<br>(B) Crisp `1920×800` patch-match<br>(C) Clean at `12→24fps` | **Zero** (local) | (A) `$0` (`3–7m/clip`)<br>(B) `~$4–$9`<br>(C) `$0` (`<2s/clip`) | (B) Strongest future local hybrid; (C) optional selective smoothing on tracking shots; skip (A) as primary |
| **7** | **v3 Hybrid Production (Recommended Winner)** | **`gemini-4-neon` (`8fps`)** + **Opt 2A Grid-Lock (`8fps`)** for action/wide + **Opt 1 Zero-Drift Veo** for portraits/fallbacks + **Opt 3 DIS Warp** (`S21`) + **Deterministic Source Fades** + **DIS QA Gate** | **Strongest Overall** (`0.195 → 0.545` all 33; `0.767` on Grid-Lock) | **`-78%` zoom drift on action shots**; zero letterbox pulse (`0.052/255`) | **High** (crisp `8fps` action cels + silky `24fps` portraits) | **Resilient** (auto-fallback chain: Grid-Lock → Dual-KF Veo → Gentle Veo → DIS Warp / v2) | **`$19.57`** (**32% cheaper than v2!**) | **Default production architecture for `overripe` trailer & video restyling** |

---

## 2. Detailed Breakdown of Every Approach

### Approach 0 — v1 Independent Frame-by-Frame Stills (Historical Baseline)
- **Method:** Extract frames at `12fps` and restyle each frame independently with a single-image Gemini call, then reassemble with source audio.
- **What broke (documented in `2026-05-17-loganime-test-v1.md`):**
  1. **Severe temporal flicker & identity boil:** Each independent call re-invented hair, beard, background textures, and ink thickness.
  2. **Letterbox zoom pulse:** Passing letterboxed `1920×1080` frames caused the image model to slightly shift black-bar heights frame-to-frame, producing a rhythmic pulsing zoom.
  3. **Corrupted structural cards & black beats:** Studio logos, title cards, MPAA green band, and true-black beats were hallucinated into painterly noise.

---

### Approach 1 — v2 Fixed-Matte Veo + Batch 1K Flashes (`$28.76 USD`)
- **Artifact:** `data/output/logan_v2/ghibli_full/logan_trailer_v2_ghibli_full_1080p.mp4` | Foundry: `OVR-LOGAN-V2-GHIBLI`, `OVR-LOGAN-V2-FINAL-AUDIT`, `OVR-LOGAN-V2-HERO-CLIPS`.
- **Method:**
  1. Exact active cinema crop `y=140..940` (`1920×800`) before any AI call, re-matted onto pure `#000000` `1920×1080` after generation (max bar luma `0.0396 / 255`).
  2. Split the 67 detected shots strictly around true-black intervals into **91 contiguous segments**: 5 `source_keep` (MPAA green band, Fox/Marvel logos, `LOGAN`/`MARCH 3` cards), 25 `black_keep`, 10 `veo_full` hero shots (`start + end` NB3 2K KFs), 23 `veo_fast` shots (`start` KF only), and 28 `<1.0s` rapid `batch_stills` (212 frames via Vertex GCS Batch 1K @ 50% off; 202/212 returned, holding nearest stylized neighbor so zero raw live-action leaked).
  3. Native **1080p video-only Veo 3.1** (`generate_audio=False` cut Veo rates from `$0.40/$0.15` down to `$0.20/$0.10` per second while upgrading output from 720p to native 1080p).
- **What still fell short:**
  - **Compensating pan-ins & zoom-ins:** Because 22/32 Veo clips only received `start_keyframe` (no `last_frame`) plus a generic prompt asking for *"smooth, subtle cinematic camera movement"*, Veo defaulted to slow dolly-ins/zoom-ins instead of following live-action walking, driving, or hand gestures (aggregate motion cosine vs source was only `0.195`).
  - Even dual-keyframe hero shots (`seg_028_S16`) occasionally hallucinated mid-clip head turns between start and end frames.
  - Double-exposure dissolves (`seg_060_S42`) got stuck on the opening exterior frame.

---

### Approach 2 — v3 Option 1: Zero-Drift Veo (`$2.58` 3-shot shootout)
- **Artifact:** `data/output/logan_v3_experiments/opt1_zero_drift_veo/` | Foundry: `OVR-LOGAN-V3-OPT1-VEO`.
- **Core Innovations:**
  1. **High-FPS Multimodal Clip Director (`gemini-4-neon` @ `VideoMetadata(fps=8.0)`):**
     - Sampling at default `1fps` caused `gemini-3.8-flash` to hallucinate actions from movie priors (e.g., claiming Pierce *removed* his sunglasses when he actually pushed them *up*).
     - Upgrading to **`gemini-4-neon`** (`$0.02` for 3 clips, `$0.17` for all 33 shots!) at `8fps` accurately classified subtle camera geometry (`LOCKED_STATIC`, `SLOW_TRACK`, `HANDHELD`, `DOLLY_IN`), traced exact spatial trajectories, and explicitly moved `fade from black, fade to black` + unwanted zoom into `negative_prompt`.
  2. **2-Image Chained End-Keyframe Stylization (NB3 2K):**
     - Passing `[v2_stylized_start_frame, raw_end_frame]` to `gemini-nano-banana-3` (`image_size="2K"`, `global`, no sampling params) locked background details (barn siding, rust streaks, tattoos, lighting) across start and end poses.
  3. **Constrained Veo 3.1 Full 1080p (`veo-3.1-generate-001`):**
     - Verified Vertex accepts `image`, `last_frame`, `negative_prompt`, `resolution="1080p"`, `aspect_ratio="16:9"`, and `generate_audio=False` (`$0.20/s`) simultaneously.
  4. **End-Keyframe Proximity Trimming (`<2.0s` shots):**
     - Because Veo's minimum clip is `4s` (`96f`), short gestures reach `last_frame` around `f=86–88` and drift/blur on `f89–95`. Resampling `0..argmin(L1(frame, end_styled))` boosted `seg_052_S34` motion alignment from `0.456 → 0.940` (`0.900` untrimmed).
- **Strengths:** Silky 24fps, immune to NB3 multi-panel portrait refusals, eliminated `+0.282 px/f` artificial zoom on `S13` (`→ +0.001 px/f`) and killed v2's mid-clip head turn on `S16`.
- **Limits:** Still interpolates between 2 endpoints rather than copying complex multi-step choreography; occasional `35561575` third-party filter on close-up actor prompts (mitigated by stripping IP names like Logan/Xavier/Laura/Pierce/Ghibli/Miyazaki and falling back to a minimal watercolor prompt).

---

### Approach 3 — v3 Option 2: NB3 4K `2×3` Multi-Frame Grid-Lock Rotoscope (`$0.96` shootout / `$6.89` for 15 full shots)
- **Artifact:** `data/output/logan_v3_experiments/opt2_grid_lock_nb3/` & `data/output/logan_v3/gridlock/` | Foundry: `OVR-LOGAN-V3-OPT2-GRIDLOCK`, `OVR-LOGAN-V3-GRIDLOCK-SHEETS`.
- **Core Innovations:**
  1. **Simultaneous Multi-Frame Self-Attention (`2×3` Storyboard Strips):**
     - Sample a shot at **`8fps`** (classic theatrical anime *on threes*, `ceil(frame_count / 3)` frames) and pack 6 consecutive `1920×800` frames into a single `1944×1296` (`3:2`) grid with `8px` vertical / `24px` horizontal solid black dividers.
     - Stylize all 6 panels in ONE `gemini-nano-banana-3` **4K** call (`~$0.16/grid` = **`$0.027/frame`**). Because NB3 attends across all 6 panels jointly, character likeness, ink weight, palette, and background stay locked with virtually zero flicker.
  2. **Deterministic Auto-Slicing (`detect_grid_panel_boxes()`):**
     - Across **49/49** successful NB3 4K calls (6 in shootout + 43 in v3 production), Vertex returned exact `4992×3328` (`3:2`), and divider auto-detection succeeded `100%` (`0` fallbacks, `0` divider border bleed).
  3. **Sequential Chunk Chaining:**
     - Grid `0` conditions on `[v2_stylized_start, raw_grid_0]`; Grid `k >= 1` conditions on `[v2_stylized_start, last_sliced_panel_of_grid_{k-1}, raw_grid_k]`.
  4. **De-Fade Normalization:**
     - Normalize fade-in/fade-out raw frames to full exposure before packing grids so dark frames don't collapse ink detail, then re-apply exact source fade envelopes deterministically in post assembly.
  5. **Native `8fps` (`Opt 2A`) vs DIS Flow `24fps` (`Opt 2B`):**
     - Holding sliced panels at **native `8fps` ("on threes")** produced crisp theatrical cel animation with *lower* flow-compensated flicker (`2.693`) than v2 Veo (`2.788`), whereas DIS optical-flow blending to 24fps (`Opt 2B`) introduced mild double-edge ink ghosting (`4.963`). **Native `8fps` won decisively.**
- **Strengths:** 100% faithful live-action blocking, stride, parallax, vehicle movement, helicopter flybys, and even double-exposure cross-dissolves (`seg_060_S42`), cutting radial zoom-drift error by **`-78.0%`** (`0.560 → 0.123 px/f`) at ~41% lower cost than Veo.
- **Hard Boundary Discovered:** Multi-panel close-up grids of recognizable live-action celebrity faces (`seg_028_S16`, `seg_043_S25`, `seg_051_S33`, `seg_067_S49`) trigger NB3 **`FinishReason.IMAGE_PROHIBITED_CONTENT`**, even with a neutral non-IP prompt at `2K`. Do **not** loop retries — immediately hand off to Option 1 Zero-Drift Veo!

---

### Approach 4 — v3 Option 3: OpenCV Dense DIS Optical-Flow Propagation (`$0.00`)
- **Artifact:** `data/output/logan_v3_experiments/opt3_optflow_local/` | Foundry: `OVR-LOGAN-V3-OPT3-OPTFLOW`.
- **Method:** Compute exposure-normalized dense bidirectional optical flow (`cv2.DISOpticalFlow_create(MEDIUM)`) on the live-action source frames, chain backward lookup maps from stylized anchor keyframe(s), and mask disocclusions via forward-backward cycle consistency error. Also tested `cv2.inpaint(TELEA)` vs Lab-detail luminance transfer for filling disocclusions.
- **Empirical Findings:**
  - **Where it fails:** Single-keyframe warping across action/parallax shots hits **`68%–76%` peak disocclusion** (`seg_022_S13`, `seg_052_S34`), dragging occluders (Pierce's sunglasses) across newly revealed skin as smeared blobs. Neither `TELEA` nor Lab-detail repair matches native NB3 ink quality.
  - **Where it shines:**
    1. **Dual-anchor locked portraits:** Cut mean disocclusion on `seg_028_S16` from `32%` (1-anchor) to `21%` while preserving crisp facial ink. In v3 production, rescued `seg_036_S21` (which Veo filtered with `35561575`) from `0.263 → 0.793` motion cosine — vastly better than v2's Ken Burns fallback!
    2. **Zero-cost automated QA gate:** Measuring `border_rad` (outer-30% radial divergence), `shot_avg_grid_cos` (8×4 spatial flow alignment), and `flow_comp_flicker_l1` directly from decoded MP4s caught every zoom-drift regression automatically.

---

### Approach 5 — Local GPU V2V Options on `yeti` (RTX 4070 12 GB, Read-Only Audit)
Full engineering analysis in `data/output/logan_v3_experiments/opt3_optflow_local/local_gpu_v2v_assessment.md`:
1. **Wan 2.1 / 2.2 VACE in ComfyUI (`1.3B` vs `14B Q4_K_M GGUF`):**
   - `14B Q4` needs `16–20 GB` disk, `~10.5–11.6 GB` VRAM (conflicts with resident L3MS model `strata-nemochonk`), runs `~3–7 min/clip` (`2.5–4.5h` full trailer), and outputs `~480p` latent resolution (softens crisp NB3 ink lines when upscaled to `1920×800`). **Not recommended as primary renderer;** selective local rescue only.
2. **C++ EbSynth (Multi-Scale Guided Patch-Match MRF) + Sparse NB3 Keyframes (`0.5–1.0s`):**
   - `0 GB VRAM` (multi-threaded CPU, L3MS stays up), `<50 MB` disk, native `1920×800`, `~35–100s/clip` on i5-12600K. Unlike naive DIS flow warp, patch-match synthesizes clean texture into disoccluded regions using neighboring source/style patches when 2+ keyframes span the shot (`~$4–$9` full trailer in NB3 keys). **Strongest future local-hybrid candidate.**
3. **Practical-RIFE / `rife-ncnn-vulkan` (`<1.2 GB VRAM`, `<2s/clip`):**
   - Lightweight post-pass if smooth `24fps` is ever desired over Grid-Lock (`12fps → 24fps` `2×` is much cleaner for ink lines than `8fps → 24fps` `3×`).

---

### Approach 6 — v3 Hybrid Production Pipeline (`$19.57 USD` — Current Winner)
- **Artifacts:** `data/output/logan_v3/final/logan_trailer_v3_hybrid_ghibli_1080p.mp4` (`2,577f`, `171 MB`, `0.052/255` max bar luma) | Foundry: `OVR-LOGAN-V3-HYBRID`, `OVR-LOGAN-V3-AUDIT`, `OVR-LOGAN-V3-GRIDLOCK-SHEETS`.
- **Architecture (3-Stage Orcherd DAG on Gemini Helium (High)):**
  1. **Stage 1 — `gemini-4-neon` (`8fps`) Motion Director + Fade Envelopes (`$0.17`):**
     - Inspects all 33 substantive clips at `8fps`, measures exact per-frame source fade-in/fade-out luminance envelopes, and routes shots into `GRIDLOCK_ACTION` (wide/action/vehicles/choreography) vs `VEO_PORTRAIT` (close-up faces/emotional hero scenes).
  2. **Stage 2 — Serialized NB3 4K `2×3` Grid-Lock (`$6.89`):**
     - Renders all `GRIDLOCK_ACTION` shots (`concurrency=1`, auto-429 backoff + `401` token refresh, de-fade normalized, native `8fps` "on threes"). Any shot triggering `IMAGE_PROHIBITED_CONTENT` after 1 neutral retry is immediately written to `fallback_to_veo.json`.
  3. **Stage 3 — Zero-Drift Veo Portraits + Final Assembly + DIS QA (`$12.50`):**
     - Runs 2-image chained NB3 2K end keyframes + Veo 3.1 Full 1080p (`last_frame`, `negative_prompt`, `generate_audio=False`, end-proximity trim on `<2s` shots) on `VEO_PORTRAIT ∪ fallback_to_veo`.
     - Fallback ladder if Veo hits `35561575`: (1) neutral gentle prompt (`start`-only preferred over `end`-only to preserve opening pose!), (2) Option 3 bidirectional DIS optical-flow warp if locked portrait (`seg_036_S21`), (3) v2 clip fallback (`seg_089_S65`).
     - Assembles all 91 segments (`5 source_keep` + `25 black_keep` + `28 batch_stills` + `17 Grid-Lock` + `16 Veo/Portrait`), re-applies deterministic source fade envelopes (skipping any clip with `has_baked_fade=true`), muxes original audio, runs `overripe audit` + DIS optical-flow `v2 vs v3` QA, and registers all deliverables in Asset Foundry.
- **Measured Impact vs v2:**
  - **Motion alignment (`shot_avg_grid_cos`):** `0.1954 → 0.5445` across all 33 shots (**`+179%`**); `0.2628 → 0.7668` across the 17 Grid-Lock action shots!
  - **Zoom-drift error (`rad_err_vs_src`):** **`-78.0%`** on the 17 Grid-Lock action shots (`0.5603 → 0.1231 px/f`).
  - **Total Cost:** **`$19.57 USD`** vs v2's `$28.76 USD` (**32% cheaper**).

---

## 3. Practical Lessons & Guardrails for Future `overripe` Runs

1. **Always crop to exact active cinema box (`y=140..940`) before AI calls, and re-matte onto pure `#000000` after.** Never feed letterboxed frames to NB3 or Veo.
2. **Never direct video at `1fps`.** Always pass `types.VideoMetadata(fps=8.0)` to **`gemini-4-neon`** on Vertex `locations/global`, and explicitly instruct it to put `fade from black, fade to black` in `negative_prompt`.
3. **Handle fades deterministically in post, not inside AI models.** De-fade raw keyframes/grids before stylization, then multiply the measured source fade-in/fade-out curve back in assembly.
4. **Keep Vertex NB3 interactive concurrency strictly `<= 1`–`2`** (serialized `1` for 4K grids) with 60s+jitter backoff on `429` and automatic credential refresh on `401` (`gcloud` tokens expire at 60m).
5. **Always set `generate_audio=False` + `resolution="1080p"` on Veo 3.1** when muxing original trailer audio — native 1080p at half price (`$0.20/s` Full, `$0.10/s` Fast).
6. **Always trim `<2.0s` Veo clips at `argmin(L1 vs end_styled)`** to eliminate 4s tail-overshoot blur.
7. **On Veo `35561575` retries, prefer `start_keyframe` over `end_keyframe`** (or Option 3 bidirectional DIS warp for locked portraits) so the opening pose doesn't jump to the end pose (`seg_051_S33` lesson).
8. **Use `batch` (`--batch`) only for NB3 `1K`**, never `2K`/`4K` (Vertex Batch hits a 10 MB per-row RPC cap on 2K/4K).
