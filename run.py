#!/usr/bin/env python3
"""Audio-First Shorts orchestrator with Gemini 3.8 multi-character TTS, locked characters.json keyframes, and clean 48kHz/24fps FFmpeg assembly."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.agnes_client import AgnesVideoClient
from src.audio_assets import ensure_assets
from src.config import (
    OUTPUT_METADATA,
    OUTPUT_THUMBNAIL,
    OUTPUT_VIDEO,
    WORK_DIR,
    load_config,
    save_json,
)
from src.planner import get_next_pending_item
from src.renderer import (
    assemble_final_short,
    concat_dialogue_wavs,
    detect_scene_keywords,
    mix_master_audio,
    prepare_external_clip,
    render_multi_angle_scene_clip,
    render_scene_clip,
    verify_av_sync,
)
from src.subtitles import generate_ass_subtitles
from src.tts import synthesize_episode_dialogue
from src.upload import upload_short
from src.visuals import (
    build_angle_keyframe_prompts,
    build_keyframe_prompt,
    build_motion_prompt,
    detect_scene_characters,
    find_character_reference_image,
    generate_scene_image,
    load_characters,
    try_animate_character,
)


def produce_video(item: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    ensure_assets()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    ch = cfg["channel"]
    v_cfg = cfg["video"]
    tts_cfg = cfg.get("tts", {})
    anim_cfg = cfg.get("animation", {})
    agnes_cfg = cfg.get("agnes", {})
    agnes_client = AgnesVideoClient(agnes_cfg)
    width = int(v_cfg.get("width", 720))
    height = int(v_cfg.get("height", 1280))
    fps = int(v_cfg.get("fps", 24))
    audio_sr = int(v_cfg.get("audio_sample_rate", 48000))
    crossfade = float(v_cfg.get("crossfade_seconds", 0.0))
    pause_line = float(tts_cfg.get("pause_between_lines_sec", 0.28))
    pause_scene = float(tts_cfg.get("pause_between_scenes_sec", 0.35))
    clip_cap_sec = float(anim_cfg.get("clip_duration_sec", 5.0))

    lang_hint = str(item.get("language") or ch["language"])
    mood = str(item.get("mood", "emotional"))
    scenes = item["scenes"]
    total_parts = int(item.get("total_parts", 1))
    part_num = int(item.get("part_number", 1))
    part_badge = f"PART {part_num} / {total_parts}" if total_parts > 1 else None

    repo_root = Path(__file__).resolve().parent
    series_slug = (
        "one_unlucky_boy"
        if "unlucky_boy" in str(item.get("series_id", "")).lower()
        else str(item.get("series_id", "series"))
    )
    external_clips_dir = repo_root / "clips" / series_slug / f"part_{part_num:02d}"
    agnes_cache_dir = external_clips_dir / "agnes_cache"
    keyframes_dir = repo_root / "keyframes" / series_slug / f"part_{part_num:02d}"
    characters_reg = load_characters()

    print(f"\n[run] Producing (Audio-First Multi-Character): {item['title']}", flush=True)
    print(
        f"[run] Output={width}x{height}@{fps}fps | Audio={audio_sr}Hz stereo | Mood={mood} | "
        f"Scenes={len(scenes)} | Agnes={'ON (' + agnes_client.model + ')' if agnes_client.is_enabled else 'OFF (set AGNES_API_KEY in .env)'}",
        flush=True,
    )

    # === PHASE 1: EMOTIONAL MULTI-CHARACTER VOICEOVER (24 kHz WAV per dialogue line) ===
    tts_out = synthesize_episode_dialogue(
        scenes=scenes,
        cfg=cfg,
        work_dir=WORK_DIR,
        language_hint=lang_hint,
    )
    lang = tts_out["language"]
    flat_lines = tts_out["flat_lines"]
    scene_lines = tts_out["scene_lines"]
    used_voices = tts_out["used_voices"]

    # Build natural pauses: 0.28s between lines within a scene, 0.35s between scenes, 0.0s after final line
    wav_files: list[Path] = []
    pauses_after: list[float] = []
    for idx, ln in enumerate(flat_lines):
        wav_files.append(ln["wav_path"])
        if idx == len(flat_lines) - 1:
            pauses_after.append(0.0)
        elif flat_lines[idx + 1]["scene_index"] != ln["scene_index"]:
            pauses_after.append(pause_scene)
        else:
            pauses_after.append(pause_line)

    dialogue_master_wav = WORK_DIR / "dialogue_master_48k.wav"
    line_start_times, total_audio_dur = concat_dialogue_wavs(
        wav_files=wav_files,
        pauses_after=pauses_after,
        out_wav=dialogue_master_wav,
        sample_rate=audio_sr,
    )

    # Compute exact per-scene start times, exact span durations, and word caption timings
    scene_start_times: list[float] = []
    scene_durations: list[float] = []
    scene_sfx: list[str] = []
    scene_keywords: list[set[str]] = []
    all_words: list[dict[str, Any]] = []

    line_pos = 0
    for s_idx, (scene, s_lns) in enumerate(zip(scenes, scene_lines)):
        sc_start = line_start_times[line_pos]
        scene_start_times.append(sc_start)
        for ln in s_lns:
            ln_start = line_start_times[line_pos]
            for w in ln["words"]:
                all_words.append(
                    {
                        "text": w["text"],
                        "start": round(ln_start + float(w["start"]), 3),
                        "end": round(ln_start + float(w["end"]), 3),
                    }
                )
            line_pos += 1
        scene_sfx.append(str(scene.get("sfx", "whoosh")))
        scene_keywords.append(detect_scene_keywords(scene["narration"], scene["image_prompt"]))

    for s_idx in range(len(scenes)):
        st = scene_start_times[s_idx]
        en = scene_start_times[s_idx + 1] if s_idx + 1 < len(scenes) else total_audio_dur
        scene_durations.append(max(0.5, en - st))

    # === PHASE 2: MIX DIALOGUE (48 kHz stereo, loudnorm=-16) + SOFT BGM (0.14) ===
    mixed_audio = WORK_DIR / "mixed_audio.wav"
    mix_master_audio(
        voice_files=[dialogue_master_wav],
        scene_start_times=[0.0],
        audio_durations=scene_durations,
        scene_sfx=scene_sfx,
        scene_keywords=scene_keywords,
        mood=mood,
        mixed_audio_out=mixed_audio,
        cfg=cfg,
        total_duration_override=total_audio_dur,
    )

    # === PHASE 3: CONSISTENT KEYFRAME FIRST + AGNES MULTI-SHOT / MULTI-ANGLE 3D SHOTS ===
    scene_clips: list[Path] = []
    visual_backends: list[str] = []
    motion_prompts_log: list[dict[str, Any]] = []
    agnes_stats = {"generated": 0, "cached": 0, "failed": 0, "skipped_queue_full": 0}
    agnes_queue_full_tripped = False
    total_keyframe_photos = 0
    multi_angle_enabled = bool(v_cfg.get("multi_angle_shots", True))
    min_photos = int(v_cfg.get("min_photos_per_scene", 2))
    max_photos = int(v_cfg.get("max_photos_per_scene", 3))
    target_shot_sec = float(v_cfg.get("target_shot_seconds", 4.0))
    hero_image: Path | None = None

    for idx, (scene, sc_dur, kw) in enumerate(zip(scenes, scene_durations, scene_keywords)):
        kf_path = WORK_DIR / f"scene_{idx:02d}_keyframe.jpg"
        clip_path = WORK_DIR / f"scene_{idx:02d}.mp4"
        aud_ref_wav = scene_lines[idx][0]["wav_path"]

        if idx < len(scenes) - 1 and crossfade > 0.01:
            xf = min(crossfade, max(0.05, sc_dur * 0.28), max(0.05, scene_durations[idx + 1] * 0.28))
            clip_dur = sc_dur + xf
        else:
            clip_dur = sc_dur

        char_ids = detect_scene_characters(scene["image_prompt"], scene["narration"], characters_reg)
        locked_kf_prompt = build_keyframe_prompt(
            scene["image_prompt"],
            narration=scene["narration"],
            registry=characters_reg,
            width=width,
            height=height,
        )
        motion_prompt, motion_len = build_motion_prompt(
            action_prompt=f"subtle breathing, blinking, and gentle emotional expression matching: {scene['image_prompt'][:160]}",
            duration_sec=min(clip_cap_sec, sc_dur),
            registry=characters_reg,
        )
        ref_img = find_character_reference_image(char_ids)
        motion_prompts_log.append(
            {
                "scene": idx + 1,
                "characters": char_ids,
                "reference_image": str(ref_img) if ref_img else None,
                "keyframe_prompt": locked_kf_prompt,
                "motion_prompt": motion_prompt,
                "motion_clip_seconds": motion_len,
                "target_dialogue_duration": round(sc_dur, 3),
            }
        )

        # Always check/save a consistent Keyframe image FIRST for each scene
        saved_kf = keyframes_dir / f"scene_{idx + 1:02d}.jpg"
        ext_clip = external_clips_dir / f"scene_{idx + 1:02d}.mp4"
        agnes_cached_clip = agnes_cache_dir / f"scene_{idx + 1:02d}.mp4"
        has_ext_clip = ext_clip.exists() and ext_clip.stat().st_size > 20_000

        if has_ext_clip:
            print(
                f"[run] Visual {idx + 1}/{len(scenes)}: EXTERNAL MOVING CLIP {ext_clip.name} "
                f"(muted -an, setpts/cuts -> {clip_dur:.3f}s @ {fps}fps)",
                flush=True,
            )
            prepare_external_clip(
                src_clip=ext_clip,
                duration=clip_dur,
                out_path=clip_path,
                width=width,
                height=height,
                fps=fps,
                crf=int(v_cfg.get("crf", 20)),
                preset=str(v_cfg.get("preset", "veryfast")),
            )
            visual_backends.append("external_clip")
            if hero_image is None:
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.5", "-i", str(ext_clip), "-frames:v", "1", "-q:v", "2", str(kf_path)],
                    check=False,
                )
                if kf_path.exists():
                    hero_image = kf_path
            scene_clips.append(clip_path)
            continue

        if saved_kf.exists() and saved_kf.stat().st_size > 12_000:
            shutil.copy2(saved_kf, kf_path)
            backend = "saved_keyframe"
        else:
            print(
                f"[run] Keyframe {idx + 1}/{len(scenes)} (chars={char_ids or ['none']}): "
                f"target={clip_dur:.3f}s | fx={sorted(kw) or ['bokeh']}",
                flush=True,
            )
            backend = generate_scene_image(
                prompt=locked_kf_prompt,
                out_path=kf_path,
                scene_index=idx,
                width=width,
                height=height,
            )
        if hero_image is None:
            hero_image = kf_path

        # Check Agnes cache first (resumable), else try Agnes Video (skipping rest of run if queue is full)
        agnes_clip: Path | None = None
        if agnes_cached_clip.exists() and agnes_cached_clip.stat().st_size > 20_000:
            agnes_clip = agnes_cached_clip
            agnes_stats["cached"] += 1
            print(
                f"[run] Visual {idx + 1}/{len(scenes)}: CACHED AGNES CLIP {agnes_cached_clip.name} "
                f"(muted -an, setpts/cuts -> {clip_dur:.3f}s @ {fps}fps)",
                flush=True,
            )
        elif agnes_client.is_enabled and not agnes_queue_full_tripped:
            try:
                agnes_raw_out = agnes_cache_dir / f"scene_{idx + 1:02d}.mp4"
                agnes_clip = agnes_client.generate_shot(
                    prompt=motion_prompt,
                    out_path=agnes_raw_out,
                    width=width,
                    height=height,
                    duration_sec=int(round(motion_len)),
                    keyframe_path=kf_path,
                    reference_image_paths=[ref_img] if ref_img else None,
                    seed=1000 + part_num * 100 + idx,
                )
                if agnes_clip is not None:
                    agnes_stats["generated"] += 1
            except Exception as exc:
                agnes_stats["failed"] += 1
                err_str = str(exc)
                print(f"[agnes] Shot {idx + 1}/{len(scenes)} failed: {err_str}", flush=True)
                if not agnes_client.fallback_to_local_render:
                    raise
                if "video_queue_full" in err_str.lower() or "503" in err_str:
                    agnes_queue_full_tripped = True
                    print(
                        "[agnes] SMART MODE: Shared Agnes video queue is full (HTTP 503). "
                        "Skipping video queue retries for remaining scenes and generating multi-angle 3D Pixar shots!",
                        flush=True,
                    )
        elif agnes_client.is_enabled and agnes_queue_full_tripped:
            agnes_stats["skipped_queue_full"] += 1

        if agnes_clip is not None:
            prepare_external_clip(
                src_clip=agnes_clip,
                duration=clip_dur,
                out_path=clip_path,
                width=width,
                height=height,
                fps=fps,
                crf=int(v_cfg.get("crf", 20)),
                preset=str(v_cfg.get("preset", "veryfast")),
            )
            visual_backends.append("agnes_video")
            total_keyframe_photos += 1
            scene_clips.append(clip_path)
            continue

        # Multi-angle 3D Pixar camera shots (2-3 distinct angles per scene with locked character descriptions)
        scene_photo_paths: list[Path] = [kf_path]
        if multi_angle_enabled and clip_dur > 4.8:
            angle_specs = build_angle_keyframe_prompts(
                base_keyframe_prompt=locked_kf_prompt,
                scene_duration=clip_dur,
                scene_index=idx,
                min_photos=min_photos,
                max_photos=max_photos,
                target_shot_sec=target_shot_sec,
            )
            for a_idx, (angle_tag, angle_prompt) in enumerate(angle_specs[1:], start=2):
                angle_path = WORK_DIR / f"scene_{idx:02d}_angle_{a_idx}_{angle_tag}.jpg"
                try:
                    generate_scene_image(
                        prompt=angle_prompt,
                        out_path=angle_path,
                        scene_index=idx * 10 + a_idx,
                        width=width,
                        height=height,
                    )
                    if angle_path.exists() and angle_path.stat().st_size > 12_000:
                        scene_photo_paths.append(angle_path)
                        print(f"[run] Angle {a_idx}/{len(angle_specs)} ({angle_tag}) ready for scene {idx + 1}", flush=True)
                except Exception as exc:
                    print(f"[run] Extra angle {a_idx} ({angle_tag}) skipped for scene {idx + 1}: {exc}", flush=True)

        total_keyframe_photos += len(scene_photo_paths)
        visual_backends.append(f"{backend}_x{len(scene_photo_paths)}" if len(scene_photo_paths) > 1 else backend)

        is_closeup = "close-up" in scene["image_prompt"].lower() or idx == 0
        animated_clip = try_animate_character(
            image_path=kf_path,
            audio_path=aud_ref_wav,
            out_video_path=clip_path,
            cfg=cfg,
            is_closeup=is_closeup,
        )
        if animated_clip is not None:
            norm_clip = WORK_DIR / f"scene_{idx:02d}_norm.mp4"
            prepare_external_clip(
                src_clip=animated_clip,
                duration=clip_dur,
                out_path=norm_clip,
                width=width,
                height=height,
                fps=fps,
                crf=int(v_cfg.get("crf", 20)),
                preset=str(v_cfg.get("preset", "veryfast")),
            )
            shutil.move(str(norm_clip), str(clip_path))
        elif len(scene_photo_paths) > 1:
            print(
                f"[run] Rendering scene {idx + 1}/{len(scenes)}: {len(scene_photo_paths)} camera angles "
                f"with cross-dissolve + zoom/pan/tilt ({clip_dur:.2f}s)",
                flush=True,
            )
            render_multi_angle_scene_clip(
                image_paths=scene_photo_paths,
                duration=clip_dur,
                out_path=clip_path,
                motion=str(scene.get("motion", "zoom_in_slow")),
                sfx=str(scene.get("sfx", "whoosh")),
                scene_index=idx,
                keywords=kw,
                width=width,
                height=height,
                fps=fps,
                crf=int(v_cfg.get("crf", 20)),
                preset=str(v_cfg.get("preset", "veryfast")),
                enable_particles=bool(v_cfg.get("enable_particles", True)),
                enable_vignette=bool(v_cfg.get("enable_vignette", True)),
            )
        else:
            render_scene_clip(
                image_path=kf_path,
                duration=clip_dur,
                out_path=clip_path,
                motion=str(scene.get("motion", "zoom_in_slow")),
                sfx=str(scene.get("sfx", "whoosh")),
                scene_index=idx,
                keywords=kw,
                width=width,
                height=height,
                fps=fps,
                crf=int(v_cfg.get("crf", 20)),
                preset=str(v_cfg.get("preset", "veryfast")),
                enable_particles=bool(v_cfg.get("enable_particles", True)),
                enable_vignette=bool(v_cfg.get("enable_vignette", True)),
            )

        scene_clips.append(clip_path)

    save_json(WORK_DIR / "motion_prompts.json", motion_prompts_log)

    # === PHASE 4: ASS SUBTITLES + FINAL 720x1280 24fps H.264/AAC EXPORT ===
    ass_path = WORK_DIR / "captions.ass"
    generate_ass_subtitles(
        word_events=all_words,
        out_path=ass_path,
        language=lang,
        width=width,
        height=height,
        part_badge=part_badge,
        master_audio_path=mixed_audio,
    )

    assert hero_image is not None
    assemble_final_short(
        scene_clips=scene_clips,
        audio_durations=scene_durations,
        mixed_audio=mixed_audio,
        ass_path=ass_path,
        out_video=OUTPUT_VIDEO,
        thumbnail_source=hero_image,
        thumbnail_out=OUTPUT_THUMBNAIL,
        cfg=cfg,
        work_dir=WORK_DIR,
    )

    # === PHASE 5: AUTOMATED FFPROBE SYNC VERIFICATION ===
    sync_ok, v_dur, a_dur, diff = verify_av_sync(OUTPUT_VIDEO, mixed_audio, tolerance=0.1)

    metadata = {
        "series_id": item["series_id"],
        "topic": item["topic"],
        "part_number": part_num,
        "total_parts": total_parts,
        "language": lang,
        "tts_provider": "gemini_tts",
        "tts_models_used": tts_out["models_used"],
        "used_voices": used_voices,
        "dialogue_line_count": len(flat_lines),
        "mood": mood,
        "title": item["title"],
        "description": item["description"],
        "tags": item["tags"],
        "category_id": ch.get("category_id", "24"),
        "privacy_status": ch.get("privacy_status", "unlisted"),
        "resolution": f"{width}x{height}",
        "fps": fps,
        "audio_sample_rate": audio_sr,
        "duration_seconds": round(v_dur, 3),
        "audio_duration_seconds": round(a_dur, 3),
        "sync_diff_seconds": round(diff, 4),
        "sync_status": "PASS" if sync_ok else "FAIL",
        "visual_backends": visual_backends,
        "total_keyframe_photos": total_keyframe_photos,
        "agnes_model": agnes_client.model if agnes_client.is_enabled else None,
        "agnes_stats": agnes_stats,
    }
    save_json(OUTPUT_METADATA, metadata)
    print(f"[run] Rendered {OUTPUT_VIDEO} ({OUTPUT_VIDEO.stat().st_size / (1024*1024):.2f} MB, {v_dur:.2f}s, sync={metadata['sync_status']})", flush=True)
    if not sync_ok:
        raise RuntimeError(f"Audio-video sync check FAILED: diff={diff:.4f}s > 0.10s")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated AI YouTube Shorts 3D animation pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Generate video without uploading to YouTube")
    parser.add_argument("--force-new", action="store_true", help="Ignore pending queue and plan a fresh series")
    parser.add_argument("--privacy", choices=["public", "unlisted", "private"], default=None, help="Override upload privacy")
    args = parser.parse_args()

    cfg = load_config()
    if args.privacy:
        cfg["channel"]["privacy_status"] = args.privacy

    dry_run = args.dry_run or os.getenv("DRY_RUN", "").strip().lower() in {"true", "1", "yes"}
    force_new = args.force_new or os.getenv("FORCE_NEW_SERIES", "").strip().lower() in {"true", "1", "yes"}

    item = get_next_pending_item(cfg, force_new=force_new)
    meta = produce_video(item, cfg)

    if dry_run:
        print("[run] Dry-run enabled: skipping YouTube upload.")
        return 0

    if not os.getenv("YT_TOKEN_JSON", "").strip() and not Path("token.json").exists():
        print("[run] YT_TOKEN_JSON not configured yet — saved final.mp4 without uploading.")
        return 0

    upload_short(privacy_override=meta["privacy_status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
