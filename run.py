#!/usr/bin/env python3
"""End-to-end Audio-First orchestrator implementing docs/studio_config.md rules."""
from __future__ import annotations

import argparse
import os
import shutil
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
from src.renderer import assemble_final_short, detect_scene_keywords, render_scene_clip
from src.subtitles import generate_ass_subtitles
from src.tts import resolve_tts_provider, synthesize_voiceover
from src.upload import upload_short
from src.visuals import generate_scene_image, try_animate_hero_scene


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
    rate = ch.get("voice_rate", "+6%")
    pitch = ch.get("voice_pitch", "+0Hz")
    mood = str(item.get("mood", "motivational"))

    # Rule 1: Pick ONE fixed voice_id for the entire video (never switch mid-video)
    provider, locked_voice, mai_model = resolve_tts_provider(cfg, lang)
    strict_single_voice = bool(tts_cfg.get("strict_single_voice", True))
    mai_tempo = float(tts_cfg.get("pollinations_tempo", 1.24))

    scenes = item["scenes"]
    total_parts = int(item.get("total_parts", 1))
    part_num = int(item.get("part_number", 1))
    part_badge = f"PART {part_num} / {total_parts}" if total_parts > 1 else None

    print(f"\n[run] Producing (Audio-First): {item['title']}")
    print(f"[run] Language={lang} | Provider={provider} | LockedVoice={locked_voice} | Mood={mood} | Scenes={len(scenes)}")

    # === PHASE 1: GENERATE ALL AUDIO FIRST & MEASURE EXACT DURATIONS ===
    voice_files: list[Path] = []
    voice_durations: list[float] = []
    voice_words: list[list[dict[str, Any]]] = []
    for idx, scene in enumerate(scenes):
        aud_path = WORK_DIR / f"scene_{idx:02d}.mp3"
        print(f"[run] Audio {idx + 1}/{len(scenes)}: {scene['narration'][:55]}...")
        vo_dur, words = synthesize_voiceover(
            text=scene["narration"],
            voice=locked_voice,
            out_path=aud_path,
            rate=rate,
            pitch=pitch,
            language=lang,
            provider=provider,
            pollinations_model=mai_model,
            pollinations_tempo=mai_tempo,
            strict_single_voice=strict_single_voice,
        )
        voice_files.append(aud_path)
        voice_durations.append(vo_dur)
        voice_words.append(words)

    # === PHASE 2: MATCH EVERY SCENE VIDEO STRICTLY TO ITS AUDIO DURATION ===
    scene_clips: list[Path] = []
    clip_durations: list[float] = []
    scene_start_times: list[float] = []
    scene_sfx: list[str] = []
    scene_keywords: list[set[str]] = []
    all_words: list[dict[str, Any]] = []
    visual_backends: list[str] = []

    cursor = 0.0
    hero_image: Path | None = None

    for idx, (scene, vo_dur, words, aud_path) in enumerate(zip(scenes, voice_durations, voice_words, voice_files)):
        img_path = WORK_DIR / f"scene_{idx:02d}.jpg"
        clip_path = WORK_DIR / f"scene_{idx:02d}.mp4"
        kw = detect_scene_keywords(scene["narration"], scene["image_prompt"])
        scene_keywords.append(kw)

        # Exact duration match (only add tiny crossfade overlap tail on non-final clips so no word clips)
        tail = crossfade if idx < len(scenes) - 1 else 0.35
        clip_dur = max(1.6, vo_dur + tail)

        print(f"[run] Visual {idx + 1}/{len(scenes)}: {clip_dur:.2f}s | fx={sorted(kw) or ['bokeh']}")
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

        animated_clip = None
        if idx == 0 and cfg.get("animation", {}).get("enable_hf_video", False):
            animated_clip = try_animate_hero_scene(
                image_path=img_path,
                audio_path=aud_path,
                out_video_path=clip_path,
                space_id=cfg["animation"].get("hf_video_space", "vinthony/SadTalker"),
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

        scene_start_times.append(cursor)
        for w in words:
            all_words.append(
                {
                    "text": w["text"],
                    "start": round(cursor + float(w["start"]), 3),
                    "end": round(cursor + float(w["end"]), 3),
                }
            )

        scene_clips.append(clip_path)
        clip_durations.append(clip_dur)
        scene_sfx.append(str(scene.get("sfx", "whoosh")))

        if idx < len(scenes) - 1:
            xf = min(crossfade, clip_dur * 0.28)
            cursor += clip_dur - xf
        else:
            cursor += clip_dur

    # === PHASE 3: BURN #FFD700 POP CAPTIONS + MIX 0dB/-20dB/-15dB AUDIO ===
    ass_path = WORK_DIR / "captions.ass"
    generate_ass_subtitles(
        word_events=all_words,
        out_path=ass_path,
        language=lang,
        width=width,
        height=height,
        part_badge=part_badge,
    )

    assert hero_image is not None
    assemble_final_short(
        scene_clips=scene_clips,
        clip_durations=clip_durations,
        voice_files=voice_files,
        scene_start_times=scene_start_times,
        scene_sfx=scene_sfx,
        scene_keywords=scene_keywords,
        mood=mood,
        ass_path=ass_path,
        out_video=OUTPUT_VIDEO,
        thumbnail_source=hero_image,
        thumbnail_out=OUTPUT_THUMBNAIL,
        cfg=cfg,
        work_dir=WORK_DIR,
    )

    metadata = {
        "series_id": item["series_id"],
        "topic": item["topic"],
        "part_number": part_num,
        "total_parts": total_parts,
        "language": lang,
        "tts_provider": provider,
        "voice_id": locked_voice,
        "mood": mood,
        "title": item["title"],
        "description": item["description"],
        "tags": item["tags"],
        "category_id": ch.get("category_id", "24"),
        "privacy_status": ch.get("privacy_status", "unlisted"),
        "duration_seconds": round(cursor, 2),
        "visual_backends": visual_backends,
    }
    save_json(OUTPUT_METADATA, metadata)
    print(f"[run] Rendered {OUTPUT_VIDEO} ({OUTPUT_VIDEO.stat().st_size / (1024*1024):.2f} MB, ~{cursor:.1f}s)")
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
