#!/usr/bin/env python3
"""Refactored Audio-First orchestrator with exact ffprobe sync, single-voice lock, WhisperX hook, and LivePortrait/MuseTalk hooks."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    detect_scene_keywords,
    mix_master_audio,
    prepare_external_clip,
    render_scene_clip,
    verify_av_sync,
)
from src.subtitles import generate_ass_subtitles
from src.tts import resolve_tts_provider, synthesize_episode_gemini_tts, synthesize_voiceover
from src.upload import upload_short
from src.visuals import generate_scene_image, try_animate_character


def produce_video(item: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    ensure_assets()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    ch = cfg["channel"]
    v_cfg = cfg["video"]
    tts_cfg = cfg.get("tts", {})
    width = int(v_cfg["width"])
    height = int(v_cfg["height"])
    fps = int(v_cfg["fps"])
    crossfade = float(v_cfg.get("crossfade_seconds", 0.25))

    lang = str(item.get("language") or ch["language"])
    rate = ch.get("voice_rate", "+5%")
    pitch = ch.get("voice_pitch", "-2Hz")
    mood = str(item.get("mood", "motivational"))

    # Rule 2: ONE single fixed voice ID across the entire narration (unless [FEMALE] tag present)
    provider, locked_voice, female_voice, mai_model = resolve_tts_provider(cfg, lang)
    strict_single_voice = bool(tts_cfg.get("strict_single_voice", True))
    mai_tempo = float(tts_cfg.get("pollinations_tempo", 1.0))
    gemini_max_gap_sec = float(tts_cfg.get("gemini_max_gap_sec", 0.65))
    default_gemini_style = str(
        tts_cfg.get(
            "gemini_style",
            "deeply emotional, soft, intimate Hindi storyteller speaking slowly from the heart with real human warmth and natural breathing pauses",
        )
    )

    scenes = item["scenes"]
    total_parts = int(item.get("total_parts", 1))
    part_num = int(item.get("part_number", 1))
    part_badge = f"PART {part_num} / {total_parts}" if total_parts > 1 else None

    print(f"\n[run] Producing (Audio-First): {item['title']}")
    print(f"[run] Language={lang} | Provider={provider} | LockedVoice={locked_voice} | Mood={mood} | Scenes={len(scenes)}")

    # === PHASE 1: GENERATE ALL AUDIO FIRST & KEEP NATURAL EMOTIONAL PAUSES ===
    voice_files: list[Path] = []
    audio_durations: list[float] = []
    voice_words: list[list[dict[str, Any]]] = []
    used_voices: list[str] = []
    scene_start_times: list[float] = []
    scene_sfx: list[str] = []
    scene_keywords: list[set[str]] = []
    all_words: list[dict[str, Any]] = []

    batch_results = None
    out_audio_paths = [WORK_DIR / f"scene_{idx:02d}.mp3" for idx in range(len(scenes))]
    if provider == "gemini_tts":
        batch_results = synthesize_episode_gemini_tts(
            scenes=scenes,
            voice=locked_voice,
            model=mai_model or "gemini-3.8-flash-tts",
            default_style=default_gemini_style,
            out_paths=out_audio_paths,
            work_dir=WORK_DIR,
        )

    cursor = 0.0
    for idx, scene in enumerate(scenes):
        aud_path = out_audio_paths[idx]
        if batch_results is not None:
            vo_dur, words, used_voice = batch_results[idx]
        else:
            spoken_text = str(scene.get("tts_text") or scene["narration"])
            scene_style = str(scene.get("emotion_style") or default_gemini_style)
            print(f"[run] Audio {idx + 1}/{len(scenes)}: {scene['narration'][:55]}...")
            vo_dur, words, used_voice = synthesize_voiceover(
                text=spoken_text,
                voice=locked_voice,
                out_path=aud_path,
                rate=rate,
                pitch=pitch,
                language=lang,
                provider=provider,
                female_voice=female_voice,
                pollinations_model=mai_model,
                pollinations_tempo=mai_tempo,
                strict_single_voice=strict_single_voice,
                gemini_style=scene_style,
                gemini_max_gap_sec=gemini_max_gap_sec,
            )
        scene_start_times.append(cursor)
        for w in words:
            all_words.append(
                {
                    "text": w["text"],
                    "start": round(cursor + float(w["start"]), 3),
                    "end": round(cursor + float(w["end"]), 3),
                }
            )
        voice_files.append(aud_path)
        audio_durations.append(vo_dur)
        voice_words.append(words)
        used_voices.append(used_voice)
        scene_sfx.append(str(scene.get("sfx", "whoosh")))
        scene_keywords.append(detect_scene_keywords(scene["narration"], scene["image_prompt"]))
        cursor += vo_dur

    total_audio_dur = cursor

    # === PHASE 2: BUILD MASTER AUDIO FIRST (so WhisperX can align exact mixed speech if enabled) ===
    mixed_audio = WORK_DIR / "mixed_audio.wav"
    mix_master_audio(
        voice_files=voice_files,
        scene_start_times=scene_start_times,
        audio_durations=audio_durations,
        scene_sfx=scene_sfx,
        scene_keywords=scene_keywords,
        mood=mood,
        mixed_audio_out=mixed_audio,
        cfg=cfg,
    )

    # === PHASE 3: MATCH EVERY SCENE VIDEO STRICTLY TO exact_audio_duration ===
    scene_clips: list[Path] = []
    visual_backends: list[str] = []
    hero_image: Path | None = None

    series_slug = "one_unlucky_boy" if "unlucky_boy" in str(item.get("series_id", "")).lower() else str(item.get("series_id", "series"))
    external_clips_dir = Path(__file__).resolve().parent / "clips" / series_slug / f"part_{part_num:02d}"

    for idx, (scene, vo_dur, aud_path, kw) in enumerate(zip(scenes, audio_durations, voice_files, scene_keywords)):
        img_path = WORK_DIR / f"scene_{idx:02d}.jpg"
        clip_path = WORK_DIR / f"scene_{idx:02d}.mp4"

        # Non-final clips carry exact xfade overlap tail; final clip == exact vo_dur (zero drift!)
        if idx < len(scenes) - 1:
            xf = min(crossfade, max(0.05, vo_dur * 0.28), max(0.05, audio_durations[idx + 1] * 0.28))
            clip_dur = vo_dur + xf
        else:
            clip_dur = vo_dur

        # Hybrid Google Flow / Colab moving-clip support: accept scene_01.mp4 (1-based) or scene_00.mp4 (0-based)
        ext_candidates = [
            external_clips_dir / f"scene_{idx + 1:02d}.mp4",
            external_clips_dir / f"scene_{idx:02d}.mp4",
        ]
        ext_clip = next((p for p in ext_candidates if p.exists() and p.stat().st_size > 20_000), None)
        if ext_clip is not None:
            print(f"[run] Visual {idx + 1}/{len(scenes)}: EXTERNAL MOVING CLIP {ext_clip.name} -> exact {clip_dur:.3f}s")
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
                # Extract clean poster frame for thumbnail
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.5", "-i", str(ext_clip), "-frames:v", "1", "-q:v", "2", str(img_path)],
                    check=False,
                )
                if img_path.exists():
                    hero_image = img_path
            scene_clips.append(clip_path)
            continue

        print(f"[run] Visual {idx + 1}/{len(scenes)}: audio={vo_dur:.3f}s, render={clip_dur:.3f}s | fx={sorted(kw) or ['bokeh']}")
        backend = generate_scene_image(
            prompt=scene["image_prompt"],
            out_path=img_path,
            scene_index=idx,
            width=width,
            height=height,
        )
        visual_backends.append(backend)
        if hero_image is None:
            hero_image = img_path

        is_closeup = "close-up" in scene["image_prompt"].lower() or idx == 0
        animated_clip = try_animate_character(
            image_path=img_path,
            audio_path=aud_path,
            out_video_path=clip_path,
            cfg=cfg,
            is_closeup=is_closeup,
        )

        if animated_clip is None:
            render_scene_clip(
                image_path=img_path,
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

    # === PHASE 4: WHISPERX (OPTIONAL) + #FFD700 ASS SUBTITLES + FINAL MERGE ===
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
        audio_durations=audio_durations,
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
        "tts_provider": provider,
        "voice_id": locked_voice,
        "used_voices": sorted(set(used_voices)),
        "mood": mood,
        "title": item["title"],
        "description": item["description"],
        "tags": item["tags"],
        "category_id": ch.get("category_id", "24"),
        "privacy_status": ch.get("privacy_status", "unlisted"),
        "duration_seconds": round(v_dur, 3),
        "audio_duration_seconds": round(a_dur, 3),
        "sync_diff_seconds": round(diff, 4),
        "sync_status": "PASS" if sync_ok else "FAIL",
        "visual_backends": visual_backends,
    }
    save_json(OUTPUT_METADATA, metadata)
    print(f"[run] Rendered {OUTPUT_VIDEO} ({OUTPUT_VIDEO.stat().st_size / (1024*1024):.2f} MB, {v_dur:.2f}s, sync={metadata['sync_status']})")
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
