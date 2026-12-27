#!/usr/bin/env python3
"""Main Audio-First orchestrator for the 100% FREE open-source YouTube Shorts pipeline."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from animate_hook import animate_scene_to_audio, concat_scenes_with_crossfade
from generate_audio import ffprobe_duration, generate_all_audio
from mix_audio import mix_audio_tracks
from render_subtitles import build_ass_subtitles

HERE = Path(__file__).resolve().parent


def _escape_ass_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def verify_sync(video_path: Path, audio_path: Path, tolerance: float = 0.1) -> bool:
    v_dur = ffprobe_duration(video_path)
    a_dur = ffprobe_duration(audio_path)
    diff = abs(v_dur - a_dur)
    passed = diff <= tolerance
    print(f"\n=== SYNC VERIFICATION ===")
    print(f"video_duration : {v_dur:.4f}s")
    print(f"audio_duration : {a_dur:.4f}s")
    print(f"difference     : {diff:.4f}s (limit <= {tolerance:.2f}s)")
    print(f"RESULT         : {'PASS' if passed else 'FAIL'}")
    return passed


def run_pipeline(
    scenes_path: Path,
    voice_id: str,
    mood: str,
    language: str,
    out_path: Path,
    crossfade: float = 0.25,
    ref_audio: str | None = None,
    ref_text: str = "",
) -> int:
    work_dir = HERE / "work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = HERE / "clips"
    images_dir = HERE / "images"

    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
    if not scenes:
        raise ValueError("scenes.json is empty.")

    # 1. Generate ALL narration audio FIRST with ONE locked voice ID + silence trim
    print(f"[main] Phase 1: Audio-First synthesis ({len(scenes)} scenes, voice={voice_id})")
    audio_manifest = generate_all_audio(
        scenes=scenes,
        voice_id=voice_id,
        work_dir=work_dir,
        ref_audio=ref_audio,
        ref_text=ref_text,
    )
    audio_durations = [float(a["audio_duration"]) for a in audio_manifest]

    # 2. Match every visual clip strictly to its scene's exact audio length
    print("[main] Phase 2: Matching animated scenes strictly to exact audio durations")
    raw_clips: list[Path] = []
    for idx, (scene, a_dur) in enumerate(zip(scenes, audio_durations)):
        # Non-final clips carry crossfade overlap tail so final xfade length == sum(audio_durations)
        clip_len = a_dur + (crossfade if idx < len(scenes) - 1 else 0.0)
        clip_out = work_dir / f"{scene['scene_id']}.mp4"
        _, backend = animate_scene_to_audio(
            scene=scene,
            scene_idx=idx,
            target_duration=clip_len,
            clips_dir=clips_dir,
            images_dir=images_dir,
            out_path=clip_out,
        )
        actual_len = ffprobe_duration(clip_out)
        print(f"[visual] {scene['scene_id']}: target={clip_len:.3f}s, actual={actual_len:.3f}s ({backend})")
        raw_clips.append(clip_out)

    temp_video = work_dir / "temp_video.mp4"
    concat_scenes_with_crossfade(raw_clips, audio_durations, crossfade=crossfade, out_video=temp_video)

    # 3. Mix 0dB voiceover + -20dB BGM + -15dB scene SFX -> mixed_audio.wav
    print("[main] Phase 3: Mixing audio (Voice 0dB, BGM -20dB, SFX -15dB)")
    mixed_wav = work_dir / "mixed_audio.wav"
    _, scene_starts, total_audio_dur = mix_audio_tracks(
        audio_manifest=audio_manifest,
        scenes=scenes,
        mood=mood,
        out_wav=mixed_wav,
        work_dir=work_dir,
    )

    # 4. Generate viral #FFD700 bold ASS subtitles & burn into temp_video -> final_short.mp4
    print("[main] Phase 4: Rendering viral #FFD700 ASS subtitles and final merge")
    ass_path = work_dir / "subtitles.ass"
    build_ass_subtitles(audio_manifest, scene_starts, ass_path, language=language, mixed_audio_path=mixed_wav)

    temp_sub_video = work_dir / "temp_video_sub.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(temp_video),
            "-vf", f"ass='{_escape_ass_path(ass_path)}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p",
            str(temp_sub_video),
        ],
        check=True,
    )

    # Exact final merge command from spec
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(temp_sub_video),
            "-i", str(mixed_wav),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out_path),
        ],
        check=True,
    )

    print(f"[main] Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB, audio={total_audio_dur:.2f}s)")
    ok = verify_sync(out_path, mixed_wav, tolerance=0.1)
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="100% Free Open-Source Audio-First YouTube Shorts Studio")
    parser.add_argument("--scenes", type=Path, default=HERE / "scenes.json")
    parser.add_argument("--voice", default="hi-IN-MadhurNeural", help="ONE fixed edge-tts voice ID")
    parser.add_argument("--language", default="hi", choices=["hi", "mr", "en"])
    parser.add_argument("--mood", default="motivational", choices=["motivational", "emotional", "suspense"])
    parser.add_argument("--output", type=Path, default=HERE / "final_short.mp4")
    parser.add_argument("--crossfade", type=float, default=0.25)
    parser.add_argument("--ref-audio", default=None, help="Optional reference WAV for F5-TTS voice cloning")
    parser.add_argument("--ref-text", default="", help="Transcript of reference WAV for F5-TTS")
    args = parser.parse_args()

    return run_pipeline(
        scenes_path=args.scenes,
        voice_id=args.voice,
        mood=args.mood,
        language=args.language,
        out_path=args.output,
        crossfade=args.crossfade,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
    )


if __name__ == "__main__":
    sys.exit(main())
