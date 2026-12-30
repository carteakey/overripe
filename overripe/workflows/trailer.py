"""overripe trailer: restyle a video into a trailer.

    overripe trailer film.mp4 [--use_director] [--use_veo] [--style ...] [--batch] [--session_id NAME]

  0. director (optional): Gemini watches a low-res proxy and writes an edit script (what matters, how densely to sample)
  1. frames: extracted per scene, by the script or by scene detection and motion
  2. restyle: the shared engine (overripe.core.run), the same one `overripe images` uses
  3. assemble: the restyled frames as a video with the source audio, or (--use_veo) a Veo clip per scene, each
     conformed to its scene's exact length, concatenated
Every phase writes its progress to data/output/<session_id>/; rerun with the same --session_id to resume.
Needs the video extra: pip install "overripe[video]".
"""
import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
import uuid

from overripe.core.config import atomic_write_json, load_config, pick  # noqa: F401  (load_config kept importable from here)
from overripe.core.run import style_prompt_hash, stylize_scenes
from overripe.video.assemble import create_video_from_frames
from overripe.video.director import get_video_script
from overripe.video.extract import extract_frames_from_script, extract_scenes_from_video
from overripe.video.ffmpeg import build_mux_command, has_audio_stream, should_mux_audio
from overripe.video.veo import generate_scene_video, resolve_animator_settings
from overripe.workflows.common import CACHE_BASE, OUTPUT_BASE, add_common_args, get_slug, resolve_cache_base, run_guarded, setup


def resolve_session_id(session_id_arg, inputs, index: int) -> str:
    """Session directory name for inputs[index].

    No --session_id: a fresh uuid_slug per input (existing behaviour). One input
    with --session_id: the name as-is, so single-video resume paths are unchanged.
    Multiple inputs sharing --session_id: scoped per input as
    "<session_id>_<input_slug>" (matching images.py), with an "_<index>" suffix
    when two inputs slug-collide (same basename in different folders), so no
    input's extracted_frames/scenes.json or outputs overwrite another's.
    """
    input_path = inputs[index]
    slug = get_slug(input_path) or "video"
    if not session_id_arg:
        return f"{uuid.uuid4().hex[:8]}_{slug}"
    if len(inputs) <= 1:
        return session_id_arg
    slugs = [(get_slug(p) or "video") for p in inputs]
    if slugs.count(slug) > 1:
        return f"{session_id_arg}_{slug}_{index}"
    return f"{session_id_arg}_{slug}"


def add_source_audio(video_path: str, source_path: str, output_format: str):
    """Mux the source audio onto an assembled video; returns the _with_audio path or None.

    Skips cleanly (returns None, runs no ffmpeg) for GIF outputs, which have no
    audio track, and for sources with no audio stream.
    """
    if (output_format or "mp4").lower() == "gif":
        logging.info("GIF output has no audio track; skipping audio mux.")
        return None
    if not has_audio_stream(source_path):
        logging.info(f"No audio stream in {source_path}; skipping audio mux.")
        return None
    root, ext = os.path.splitext(video_path)
    final_with_audio_path = f"{root}_with_audio{ext}"
    try:
        subprocess.run(
            build_mux_command(video_path, source_path, final_with_audio_path),
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        logging.error("Error adding audio with ffmpeg. The silent video is available.")
        return None
    except FileNotFoundError:
        logging.error("ffmpeg not found. The silent video is available.")
        return None
    logging.info(f"Done! Standard Video with original audio saved to: {final_with_audio_path}")
    return final_with_audio_path


def build_sync_command(seg_path, input_path, sync_path, orig_start, orig_duration, veo_src_seconds, include_audio: bool):
    """ffmpeg command conforming one Veo segment to its scene length, with optional source audio."""
    cmd = [
        "ffmpeg", "-y",
        "-i", seg_path,
        "-ss", f"{orig_start:.3f}", "-t", f"{orig_duration:.3f}", "-i", input_path,
        "-filter_complex", f"[0:v]setpts=({orig_duration}/{veo_src_seconds})*PTS[v]",
        "-map", "[v]",
    ]
    if include_audio:
        cmd += ["-map", "1:a:0?"]
    cmd += ["-c:v", "libx264"]
    if include_audio:
        cmd += ["-c:a", "aac"]
    cmd += ["-shortest", sync_path]
    return cmd


def build_concat_command(concat_list_path, output_path, output_format: str):
    """ffmpeg concat command; GIF finals are re-encoded (segments hold H.264, not GIF frames)."""
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list_path]
    if (output_format or "mp4").lower() != "gif":
        cmd += ["-c", "copy"]
    cmd.append(output_path)
    return cmd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="overripe trailer", description="Restyle a video into a trailer.")
    p.add_argument("inputs", nargs="+", help="Video file(s).")
    p.add_argument("--fps", type=float, help="Target FPS for the output video.")
    p.add_argument("--threshold", type=float, help="Motion threshold for video frame extraction.")
    p.add_argument("--scene-threshold", "--scene_threshold", dest="scene_threshold", type=float, help="Scene change threshold.")
    p.add_argument("--max-duration", "--max_duration", dest="max_duration", type=float, help="Maximum duration (in seconds) to process from the video.")
    p.add_argument("--use-veo", "--use_veo", dest="use_veo", action="store_true", help="Use Veo 3.1 to generate a fluid video for each scene.")
    p.add_argument("--use-director", "--use_director", dest="use_director", action="store_true", help="Have Gemini watch the video first and write an edit script.")
    p.add_argument("--output-format", "--output_format", dest="output_format", choices=["mp4", "gif"], help="Output format for the final video.")
    p.add_argument("--skip-stylize", "--skip_stylize", dest="skip_stylize", action="store_true", help="Skip extraction and restyling; assemble from this session's frames.")
    p.add_argument("--skip-video", "--skip_video", dest="skip_video", action="store_true", help="Stop after restyling (no Veo, no assembly): pre-production.")
    p.add_argument("--skip-black-frames", "--skip_black_frames", dest="skip_black_frames", action="store_true", help="Skip black frames during extraction.")
    add_common_args(p)
    return p


def run(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    S = setup(args, parser)
    proc = S.config.get("processing", {})
    fps = pick(args.fps, proc.get("fps"), 12.0)
    threshold = pick(args.threshold, proc.get("motion_threshold"), 20.0)
    scene_threshold = pick(args.scene_threshold, proc.get("scene_threshold"), 35.0)
    max_duration = pick(args.max_duration, proc.get("max_duration"), None)
    output_format = pick(args.output_format, proc.get("output_format"), "mp4")
    # store_true flags: either the CLI or the config can turn them on
    use_veo = args.use_veo or bool(proc.get("use_veo", False))
    use_director = args.use_director or bool(proc.get("use_director", False))
    skip_black_frames = args.skip_black_frames or bool(proc.get("skip_black_frames", False))
    client, metrics, model_tier = S.client, S.metrics, S.model_tier

    animator_settings = resolve_animator_settings(config=S.config)
    veo_model = animator_settings["model_id"]
    veo_person_generation = animator_settings["person_generation"]
    veo_max_wait_seconds = animator_settings["max_wait_seconds"]

    # synced Veo segments are reused across sessions, so they are kept per style too
    segments_cache = os.path.join(resolve_cache_base(), "segments", S.style.slug)
    os.makedirs(segments_cache, exist_ok=True)

    for input_index, input_path in enumerate(args.inputs):
        input_slug = get_slug(input_path)
        session_id = resolve_session_id(args.session_id, args.inputs, input_index)
        logging.info(f"=== Processing: {input_path} (Session ID: {session_id}) ===")

        base_dir = os.path.join(OUTPUT_BASE, session_id)
        frames_dir = os.path.join(base_dir, "extracted_frames")
        stylized_dir = os.path.join(base_dir, "stylized_frames")
        veo_dir = os.path.join(base_dir, "veo_segments")
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(stylized_dir, exist_ok=True)
        if use_veo:
            os.makedirs(veo_dir, exist_ok=True)

        ext = "gif" if output_format == "gif" else "mp4"
        final_output = os.path.join(base_dir, f"trailer.{ext}")
        veo_final_output = os.path.join(base_dir, f"trailer_veo.{ext}")

        scenes = []
        video_fps = 30.0

        if not args.skip_stylize:
            # === Phase 0: the director (optional) ===
            script = None
            if use_director:
                script_file = os.path.join(base_dir, "director_script.json")
                if os.path.exists(script_file):
                    logging.info(f"Loading existing Director Script from {script_file}...")
                    with open(script_file, "r") as f:
                        script = json.load(f)
                else:
                    logging.info("=== Phase 0: The Director Phase ===")
                    script = get_video_script(client, input_path, base_dir, metrics=metrics)
                    if script:
                        atomic_write_json(script_file, script)

            logging.info("=== Phase 1: Frame Extraction ===")
            if not os.path.isfile(input_path):
                logging.error(f"Input video file not found: {input_path}")
                continue
            if script:
                scenes, video_fps = extract_frames_from_script(input_path, frames_dir, script)
            else:
                scenes, video_fps = extract_scenes_from_video(input_path, frames_dir, threshold, scene_threshold, max_duration, skip_black_frames)
            logging.info(f"Original video FPS was: {video_fps}. Target FPS is {fps}.")
            if not scenes:
                logging.warning(f"No scenes/frames extracted for {input_path}. Skipping.")
                continue

            logging.info("=== Phase 2: Restyling ===")
            scenes_file = os.path.join(frames_dir, "scenes.json")

            def save_scenes_progress():
                atomic_write_json(scenes_file, {
                    "fps": video_fps,
                    "style": S.style.name,
                    "style_slug": S.style.slug,
                    "style_prompt_hash": style_prompt_hash(S.style),
                    "model_ids": list(S.model_ids),
                    "scenes": scenes,
                })

            stylize_scenes(
                client, scenes, model_ids=S.model_ids, style=S.style, stylized_dir=stylized_dir, cache_dir=S.cache_dir,
                session_dir=base_dir, metrics=metrics, batch=S.batch, batch_poll_interval=S.batch_poll_interval,
                batch_max_wait_hours=S.batch_max_wait_hours, max_workers=S.max_workers, temperature=S.temperature,
                top_p=S.top_p, top_k=S.top_k, describe=S.describe, save_progress=save_scenes_progress,
            )

        else:
            # --skip_stylize: reuse the scenes and stylized frames of this session
            scenes_file = os.path.join(frames_dir, "scenes.json")
            if os.path.exists(scenes_file):
                with open(scenes_file, "r") as f:
                    data = json.load(f)
                    scenes = data["scenes"]
                    video_fps = data["fps"]
            else:
                logging.error(f"Could not find {scenes_file} to resume scenes for {input_path}.")
                continue
                
            stylized_files = sorted(glob.glob(os.path.join(stylized_dir, "*.png")))
            stylized_frames = [{"path": p, "original_frame_index": int(os.path.basename(p).split('_')[1].split('.')[0])} for p in stylized_files]
            if not stylized_frames:
                 logging.warning(f"No existing stylized frames found for {input_path}. Skipping.")
                 continue
            
            # Map back to scenes
            stylized_dict = {f["original_frame_index"]: f["path"] for f in stylized_frames}
            for scene in scenes:
                scene["stylized_frames"] = []
                for f in scene["frames"]:
                    if f["original_frame_index"] in stylized_dict:
                        scene["stylized_frames"].append({
                            "path": stylized_dict[f["original_frame_index"]],
                            "original_frame_index": f["original_frame_index"]
                        })

        if args.skip_video:
            logging.info("=== Pre-Production Finished! Stylized frames are cached. ===")
            continue

        logging.info("=== Phase 3: Assembly & Output ===")
        if use_veo:
            logging.info(f"Generating Veo segments for {len(scenes)} scenes...")
            # Probe the source once: silent (or GIF-bound) runs sync video-only
            # segments instead of muxing AAC that the final output cannot hold.
            include_audio = should_mux_audio(output_format, has_audio_stream(input_path))
            sync_segments = []

            # Per-segment state file. Keyed by seg_id so reruns can skip
            # scenes already marked 'synced' without re-checking files.
            # States: "pending" -> "veo_done" -> "synced" -> "failed".
            veo_progress_path = os.path.join(base_dir, "veo_progress.json")
            if os.path.exists(veo_progress_path):
                with open(veo_progress_path, "r") as pf:
                    veo_progress = json.load(pf)
            else:
                veo_progress = {}

            def save_veo_progress():
                atomic_write_json(veo_progress_path, veo_progress)

            for scene in scenes:
                idx = scene["scene_index"]
                scene_stylized = scene["stylized_frames"]

                if not scene_stylized:
                    logging.warning(f"Skipping scene {idx}, no stylized frames.")
                    continue

                # 1. Calculate durations
                orig_start = scene.get("start_frame", 0) / video_fps
                orig_end = scene.get("end_frame", 0) / video_fps
                orig_duration = orig_end - orig_start

                # SEMANTIC NAMING: slug_model_start_end.mp4
                # Include stylizer tier in the key so flash/pro runs don't
                # reuse each other's Veo outputs (different stylized frames
                # produce different-looking Veo videos).
                seg_id = f"{input_slug}_{model_tier}_{int(orig_start*1000):06d}_{int(orig_end*1000):06d}"
                if (output_format or "mp4").lower() == "gif":
                    # GIF-bound syncs are video-only; keep them out of the
                    # audio-bearing segment cache used by mp4 runs.
                    seg_id = f"{seg_id}_silent"
                seg_path = os.path.join(veo_dir, f"{seg_id}.mp4")
                sync_seg_path = os.path.join(veo_dir, f"{seg_id}_sync.mp4")
                global_sync_path = os.path.join(segments_cache, f"{seg_id}_sync.mp4")

                # Short-circuit: prior run already marked this scene synced.
                prog = veo_progress.get(seg_id, {})
                if prog.get("state") == "synced" and os.path.exists(sync_seg_path):
                    logging.info(f"Scene {idx} already synced in prior run — reusing.")
                    sync_segments.append(sync_seg_path)
                    continue

                # Check Global Cache First
                if os.path.exists(global_sync_path):
                    logging.info(f"Reusing synced segment from library: {seg_id}")
                    if not os.path.exists(sync_seg_path):
                        shutil.copy(global_sync_path, sync_seg_path)
                    sync_segments.append(sync_seg_path)
                    veo_progress[seg_id] = {"state": "synced", "sync_path": sync_seg_path}
                    save_veo_progress()
                    continue

                # Determine Veo request duration
                if orig_duration <= 4.0:
                    dur_str = "4"
                elif orig_duration <= 6.0:
                    dur_str = "6"
                else:
                    dur_str = "8"

                # Generate Veo if not exists
                if not os.path.exists(seg_path):
                    veo_progress[seg_id] = {"state": "pending", "dur_str": dur_str}
                    save_veo_progress()
                    logging.info(f"Generating Scene {idx}: original {orig_duration:.2f}s -> requesting {dur_str}s Veo")
                    generate_scene_video(
                        scene_stylized,
                        seg_path,
                        duration_seconds=dur_str,
                        scene_description=scene.get("description", ""),
                        metrics=metrics,
                        client=client,
                        video_prompt=S.style.video,
                        model_id=veo_model,
                        person_generation=veo_person_generation,
                        config=S.config,
                        max_wait_seconds=veo_max_wait_seconds,
                    )
                    if os.path.exists(seg_path):
                        veo_progress[seg_id] = {"state": "veo_done", "veo_path": seg_path, "dur_str": dur_str}
                        save_veo_progress()

                # 2. SYNC LOGIC: Slice audio and conform video
                if os.path.exists(seg_path) and not os.path.exists(sync_seg_path):
                    logging.info(f"Synchronizing Scene {idx} to exactly {orig_duration:.2f}s...")
                    try:
                        # Slice original audio and conform Veo video to the
                        # original scene's duration. dur_str is the length
                        # Veo actually produced (4 / 6 / 8s).
                        veo_src_seconds = float(dur_str)
                        subprocess.run(
                            build_sync_command(seg_path, input_path, sync_seg_path, orig_start, orig_duration, veo_src_seconds, include_audio),
                            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        )

                        # Save to global cache
                        shutil.copy(sync_seg_path, global_sync_path)
                        veo_progress[seg_id] = {"state": "synced", "veo_path": seg_path, "sync_path": sync_seg_path}
                        save_veo_progress()

                    except Exception as e:
                        logging.error(f"Failed to sync scene {idx}: {e}")
                        veo_progress[seg_id] = {"state": "failed", "reason": str(e), "veo_path": seg_path}
                        save_veo_progress()
                        if os.path.exists(seg_path):
                            sync_seg_path = seg_path

                if os.path.exists(sync_seg_path):
                    sync_segments.append(sync_seg_path)

            # 3. Final Concat
            if sync_segments:
                concat_list_path = os.path.join(veo_dir, "concat_list.txt")
                with open(concat_list_path, "w") as f:
                    for seg in sync_segments:
                        f.write(f"file '{os.path.abspath(seg)}'\n")

                logging.info(f"Concatenating {len(sync_segments)} synced segments into final trailer...")
                try:
                    subprocess.run(
                        build_concat_command(concat_list_path, veo_final_output, output_format),
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    logging.info(f"Done! Perfectly Synced Trailer saved to: {veo_final_output}")
                except Exception as e:
                    logging.error(f"Final concatenation failed: {e}")
            else:
                logging.error("No valid segments to assemble.")

        else:
            # Assembly without Veo
            all_stylized_ordered = []
            for scene in scenes:
                all_stylized_ordered.extend(scene["stylized_frames"])

            create_video_from_frames(all_stylized_ordered, final_output, fps)
            logging.info(f"Initial assembled video saved to: {final_output}. Now adding original audio if the output format and source allow it...")
            add_source_audio(final_output, input_path, output_format)

    print(metrics)


def main(argv=None) -> None:
    run_guarded(lambda: run(argv))


if __name__ == "__main__":
    main()
