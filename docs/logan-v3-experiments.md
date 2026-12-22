# Logan Trailer v3 — Eliminating Compensating Pan-Ins & Zoom-Ins

## 1. v2 Retrospective (Why v2 Still Feels Like "Animated Postcards" in Places)

Logan Trailer v2 (`data/output/logan_v2/ghibli_full/logan_trailer_v2_ghibli_full_1080p.mp4`, `$28.76 USD` total) solved all major v1 defects:
- Exact `1920x800` cinema crop (`y=140..940`) + fixed pure-black `1920x1080` matte (max bar luminance `0.0396 / 255` — **zero zoom pulse**).
- Preserved MPAA green card, 20th Century Fox + Marvel logos, `"LOGAN"` / `"MARCH 3"` cards, and all 25 true-black beats verbatim.
- Cohesive `ghibli-full` Studio Ghibli look across 43 NB3 2K keyframes, 32 native 1080p Veo 3.1 clips, and 202 NB3 Batch 1K rapid flash stills.

**Remaining v2 weakness (the v3 target):**
Many Veo shots compensate for missing motion cues by **slowly panning in or zooming in** on the opening keyframe rather than reproducing the original live-action blocking, gestures, and camera choreography.

### Root Causes
1. **Single-frame I2V on 22/32 Veo clips (`veo_fast`):** Only `image=start_keyframe` was passed (no `last_frame`), and the global prompt included `"smooth, subtle cinematic camera movement"`. Without a target end pose or camera lock, Veo defaults to gentle dolly-in / zoom-in.
2. **Static scene captions instead of motion choreography:** The Director described *what is in the shot*, not *camera movement* (`LOCKED_STATIC` vs `TRACKING` vs `HANDHELD`) or beat-by-beat physical motion, and never used `negative_prompt` to forbid zoom/dolly drift.
3. **No source-video motion transfer:** Even with `start + end` interpolation, I2V invents its own path between two stills instead of following the true live-action optical flow, footsteps, and hand-to-face timing.

---

## 2. Controlled 3-Shot Benchmark Suite

All v3 experiments are evaluated head-to-head on the **exact same 3 diverse shots** from `data/output/logan_v2/shot_manifest.json` (`1920x800` active box at `y=140..940`, fixed `1920x1080` matte, exact frame count):

| Shot ID | Frames (`23.976fps`) | Duration | v2 Baseline | Why It Tests v3 |
|---|---:|---:|---|---|
| `seg_022_S13` | `847..921` (74f) | `3.086s` | `veo_fast` (1-frame) | **Wide walk + parallax:** Logan walking toward collapsed desert water tower. v2 zoomed/panned instead of walking forward. |
| `seg_028_S16` | `1066..1136` (70f) | `2.920s` | `veo_full` (start+end) | **Portrait / subtle gaze:** Grim Logan close-up in bright daylight. Benchmarks whether v3 beats v2 best Veo Full tier without drift/morphing. |
| `seg_052_S34` | `1568..1600` (32f) | `1.335s` | `veo_fast` (1-frame) | **Crisp physical gesture:** Donald Pierce removing gold sunglasses with his metallic right hand. Tests true choreography fidelity. |

### Shared v2 Assets (Reused Directly)
- Source trailer: `data/input/logan/logan_trailer_1080p.mp4`
- `seg_022_S13` v2 clip: `data/output/logan_v2/ghibli_full/veo_clips/seg_022_S13.mp4` | stylized start (`f0858`): `data/output/logan_v2/ghibli_full/veo_keyframes/stylized_frames/stylized_000013.png`
- `seg_028_S16` v2 clip: `data/output/logan_v2/ghibli_full/veo_clips/seg_028_S16.mp4` | stylized start (`f1066`): `data/output/logan_v2/ghibli_full/veo_keyframes/stylized_frames/stylized_000019.png` | stylized end (`f1124`): `data/output/logan_v2/ghibli_full/veo_keyframes/stylized_frames/stylized_000018.png`
- `seg_052_S34` v2 clip: `data/output/logan_v2/ghibli_full/veo_clips/seg_052_S34.mp4` | stylized start (`f1568`): `data/output/logan_v2/ghibli_full/veo_keyframes/stylized_frames/stylized_000032.png`

---

## 3. Parallel Experiments (3 Hydrogen Orcherd Workers)

Total experiment budget cap: **`<= $5.50 USD`** across all 3 workers combined (well within remaining `$209 USD` Vertex credits).

| Option | Orcherd Seat (`gemini-4-hydrogen-high`) | Hypothesis & Method | Vertex Budget Cap | Asset Foundry ID |
|---|---|---|---:|---|
| **Option 1 — Zero-Drift Veo** | `v3-opt1-veo` | Feed each cropped source MP4 to `gemini-3.8-flash` for explicit `camera_motion` + beat-by-beat choreography + anti-zoom `negative_prompt`; generate **2-image chained end keyframes** (`[v2_start_styled, raw_end]`) on NB3 2K so character/palette stay locked; render all 3 clips with Veo 3.1 Full 1080p (`last_frame` + `generate_audio=False`). | `<= $3.00 USD` | `OVR-LOGAN-V3-OPT1-VEO` |
| **Option 2 — NB3 Multi-Frame Grid-Lock** | `v3-opt2-gridlock` | Sample each shot at **8fps** (classic anime *on threes*) and pack **6 consecutive frames into a 3x2 storyboard strip** stylized in a SINGLE NB3 4K call anchored by the v2 stylized start frame as Reference Image 1 (10 calls total across all 3 shots). Preserves 100% live-action blocking/motion with zero AI zoom, followed by OpenCV DIS optical-flow temporal smoothing / 24fps comparison. | `<= $2.50 USD` | `OVR-LOGAN-V3-OPT2-GRIDLOCK` |
| **Option 3 — Optical-Flow Propagation & Local GPU V2V** | `v3-opt3-optflow` | Pure `$0.00` source-motion-driven keyframe warping using OpenCV dense bidirectional DIS optical flow + forward-backward occlusion masking (EbSynth-style propagation) on the v2 stylized keyframes, PLUS concrete feasibility/benchmark assessment of local RTX 4070 12GB V2V (Wan VACE GGUF / ComfyUI / EbSynth C++). | `$0.00 USD` | `OVR-LOGAN-V3-OPT3-OPTFLOW` |

---

## 4. Review & Promotion Criteria

After all 3 Hydrogen workers call `orcherd done`, we review all outputs in Asset Foundry (`https://yeti-cachy.llama-alnair.ts.net:8232/#overripe`) and score each option on:
1. **Motion Fidelity vs Source** (eliminates compensating pan-in/zoom-in; optical-flow vector alignment with original shot).
2. **Temporal Stability** (flicker / line boil / morphing artifacts).
3. **Artistic & Character Consistency** (`ghibli-full` fidelity + likeness lock across the shot).
4. **Full-Trailer Scalability** (projected USD cost & wall-clock runtime for all 33 substantive shots of *Logan* Trailer #1).

The winning approach (or hybrid: e.g., Option 1 for portraits/atmospheric shots + Option 2 for action/choreography shots) will then be implemented directly into `overripe` for v3.

---

## 5. Experiment Results & 3-Way Review (Completed 2026-12-21)

All three Hydrogen (`Gemini Hydrogen (High)`) Orcherd workers completed cleanly (`task-fdc53496fc70`, `task-d1b6999c477f`, `task-e5f9d99c10f9`) for **`$3.54 USD` total combined Vertex spend** (`$2.58` Opt1 + `$0.96` Opt2 + `$0.00` Opt3; cap was `$5.50 USD`), with every comparison registered in Asset Foundry (`https://yeti-cachy.llama-alnair.ts.net:8232/#overripe`).

### Head-to-Head Scorecard

| Option (Foundry ID) | Spend | Motion Fidelity & Anti-Zoom | Temporal Stability | Failure Mode / Boundary | Full-Trailer Projection (33 shots) |
|---|---:|---|---|---|---|
| **Option 1 — Zero-Drift Veo** (`OVR-LOGAN-V3-OPT1-VEO`) | `$2.58` | **Huge win vs v2:** `seg_022_S13` border radial zoom `0.2817 -> 0.0008 px/f`; `seg_028_S16` killed mid-clip head turn (`grid_cos 0.563 -> 0.759`); `seg_052_S34` nailed sunglasses-up gesture (`grid_cos 0.456 -> 0.940`) via end-trim (`f0..88`). **`gemini-4-neon` (`$0.02`)** caught subtle `SLOW_TRACK` / `DOLLY_IN` that `gemini-3.8-flash` missed. | **Silky 24fps** (native 1080p Veo, zero line-boil). | 4s Veo minimum causes tail overshoot on `<2s` shots unless trimmed at `argmin(L1 vs end_styled)`. Still interpolates between 2 poses rather than tracking every live-action step. | `~$29–$34 USD` (all Veo Full) or `~$20–$22 USD` (hybrid Fast/Full) |
| **Option 2 — NB3 4K Grid-Lock** (`OVR-LOGAN-V3-OPT2-GRIDLOCK`) | `$0.96` | **Breakout winner on wide/action shots:** 6/6 grids returned exact `4992x3328` (`auto_detected` dividers, zero bleed). Preserved exact live-action stride, parallax, fade-in (`seg_022_S13`), and millimeter-by-millimeter sunglasses slide (`seg_052_S34`) at **`$0.027/frame`**. | **Opt2A (8fps "on threes")** gives crisp theatrical anime cels with lowest flicker (`2.693` vs v2 `2.788`). **Opt2B (DIS flow blend to 24fps)** adds mild ink ghosting (`4.963`). | **Close-up celebrity portrait grids (`seg_028_S16`) blocked by NB3 `IMAGE_PROHIBITED_CONTENT`** (both 4K Ghibli and 2K neutral non-IP prompt). | `~$15–$17 USD` (all 33 shots sync 4K; ~41% cheaper than v2) |
| **Option 3 — `$0` DIS Optical Flow + Local GPU Audit** (`OVR-LOGAN-V3-OPT3-OPTFLOW`) | `$0.00` | Exact motion vectors (`cos 0.85–0.95`, `~0` excess zoom). Dual-anchor bidirectional warp works cleanly on locked portraits (`seg_028_S16`, `21%` mean disocc). | Clean on locked portraits; **smears badly on action/occlusions** (`68–76%` peak disocclusion drags sunglasses across Pierce's cheek). | Cannot hallucinate disoccluded geometry. Local RTX 4070 audit: skip Wan VACE 14B as primary (`480p`, L3MS VRAM conflict); **C++ EbSynth (`0 GB VRAM`, `1920x800`)** or **RIFE** are viable lightweight post-passes. | `$0.00` (use DIS flow as **automated QA gate**, not standalone renderer) |

---

## 6. Recommended `overripe` v3 Production Blueprint (Best of All 3)

Combine the exact strengths of Option 1 + Option 2 + Option 3's QA metrics into a single `overripe` v3 hybrid pipeline (**projected `~$20–$24 USD` full trailer**, cheaper than v2's `$28.76 USD` while completely eliminating compensating zoom-ins!):

1. **Motion Director Upgrade -> `gemini-4-neon` at `fps=8.0`:**
   - Replace `gemini-3.8-flash` (`1fps`) with **`gemini-4-neon` (`VideoMetadata(fps=8.0)`)** on Vertex `global` (`~$0.22 USD` for all 33 shots).
   - Output `camera_motion`, `subject_choreography`, `shot_tier` (`GRIDLOCK_ACTION` vs `VEO_PORTRAIT`), and `negative_prompt` (always banning `fade from black`, `fade to black`, `zooming in`, `dolly in` when not in source).
2. **Primary Action / Blocking Path -> Option 2 (NB3 4K 2×3 Grid-Lock, Native 8fps "On Threes"):**
   - Route wide, walking, driving, combat, and physical gesture shots (`~20–24` shots) through **chained 2×3 NB3 4K grids** anchored to `[v2_stylized_start, prev_grid_last_panel]`, auto-sliced (`detect_grid_panel_boxes`) and held at **8fps** (classic anime *on threes*, avoiding DIS-blend ink ghosting; optionally test C++ EbSynth or selective RIFE on smooth tracking shots).
3. **Portrait / Hero / Safety-Fallback Path -> Option 1 (Zero-Drift Veo 3.1 Full 1080p):**
   - Route close-up actor portraits (`seg_028_S16`, `S05`, `S12`, `S15`, `S64`, `S65`) AND any shot that hits NB3 `IMAGE_PROHIBITED_CONTENT` automatically to **Option 1**: 2-image chained NB3 2K `start -> end` keyframes + `gemini-4-neon` choreography prompt + `veo-3.1-generate-001` (`1080p`, `last_frame`, `negative_prompt`, `generate_audio=False`) + automatic **end-keyframe proximity trimming (`0..argmin(L1 vs end_styled)`)** for `<2s` shots.
4. **Automated Post-Assembly QA -> Option 3 DIS Optical-Flow Gate + Deterministic Source Fades:**
   - Re-apply original source fade-in/fade-out brightness envelopes deterministically in post assembly (keeping all AI keyframes full-brightness).
   - Run OpenCV DIS optical-flow QA (`border_rad` excess zoom + `grid_cos` motion alignment + fixed matte check) automatically on every clip so any drifting shot is flagged before final mux.

---

## 7. v3 Hybrid Production Results (Completed 2026-12-22 via Gemini Helium DAG)

Executed the 3-stage Orcherd DAG on **`Gemini Helium (High)`** (`task-91bc267aac15` → `task-d4e79a146de3` → `task-16e7fdef5f7f`), producing the full 2,577-frame **Logan Trailer v3 Hybrid (`ghibli-full` 1080p)** for **`$19.57 USD` (`$27.14 CAD`)** — **32% cheaper than v2 (`$28.76 USD`)** and `$8.43 USD` under the `$28.00 USD` cap.

### Production Spend & Routing Summary (68 Vertex Calls)
- **Stage 1 (`v3-helium-director`, `$0.17 USD`):** `gemini-4-neon` (`VideoMetadata(fps=8.0)`) across 33 shots + per-frame source fade envelopes (`16` fade-in, `9` fade-out) -> routed 20 `GRIDLOCK_ACTION` + 13 `VEO_PORTRAIT`.
- **Stage 2 (`v3-helium-gridlock`, `$6.89 USD`):** 43 new NB3 4K `2×3` grids (`4992×3328`, `100%` auto-detected dividers, de-fade normalized) across 15 new + 2 reused (`S13`, `S34`) shots; 3 shots (`seg_043_S25`, `seg_051_S33`, `seg_067_S49`) auto-handed off to Stage 3 via `fallback_to_veo.json` on `IMAGE_PROHIBITED_CONTENT`.
- **Stage 3 (`v3-helium-assemble`, `$12.50 USD`):** 4 chained NB3 2K end keyframes (`$0.50`) + 14 Veo 3.1 Full 1080p video-only calls (`$12.00`, incl. `$0.80` for one lost disk-full write on `S19`); reused `seg_028_S16` (Opt 1), `seg_089_S65` (v2 fallback), and `seg_036_S21` via Option 3 bidirectional DIS optical-flow warp.

### Measured `v2` → `v3 Hybrid` DIS Optical-Flow QA (`qa_v2_vs_v3_metrics.json`)
| Subset | Shots | `shot_avg_grid_cos` (`v2 → v3`) | `rad_err_vs_src` (`v2 → v3`) |
|---|---:|---:|---:|
| **`all_33_shots`** | 33 | `0.1954 → 0.5445` (**`+179%`**) | `0.6130 → 0.6585 px/f` |
| **`gridlock_17`** | 17 | `0.2628 → 0.7668` (**`+0.5040`**) | `0.5603 → 0.1231 px/f` (**`-78.03%`**) |
| **`veo_portrait_13`** | 13 | `0.2294 → 0.3822` (**`+0.1529`**) | `0.5221 → 0.8745 px/f` *(2 moving-bg outliers: `S22`, `S26`)* |
| **`fallback_3`** | 3 | `-0.3338 → -0.0122` (`+0.3216`) | `1.3053 → 2.7568 px/f` *(`S33` single-end retry)* |

- **Final Deliverable:** `data/output/logan_v3/final/logan_trailer_v3_hybrid_ghibli_1080p.mp4` (`1920×1080`, `23.976fps`, `2,577/2,577f`, max letterbox bar luma `0.0520/255`, `100%` black-frame match on `overripe audit`).
- **Asset Foundry IDs:** `OVR-LOGAN-V3-HYBRID` (`v01..v03`), `OVR-LOGAN-V3-AUDIT` (`v01..v02`), `OVR-LOGAN-V3-GRIDLOCK-SHEETS` (`v01`).
- **Known Minor Blemishes:** `seg_008_S05` (brief open-mouth grimace in Veo) and `seg_051_S33` (single-end-frame fallback starts turned away; swappable with v2 clip at `$0`).

For the full cross-generation reference comparing every approach from v1 through v3 Hybrid and local GPU V2V, see `docs/trailer-restyle-approaches.md`.
