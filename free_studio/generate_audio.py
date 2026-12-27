"""Audio-First TTS generator (rany2/edge-tts fixed single voice, optional F5-TTS/Kokoro hooks).

Automatically removes dead air > 0.35s via WyattBlue/auto-editor (when installed) or FFmpeg
silenceremove, and measures exact audio duration strictly via ffprobe.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import edge_tts

ALLOWED_FIXED_VOICES = {
    "hi_male": "hi-IN-MadhurNeural",
    "hi_female": "hi-IN-SwaraNeural",
    "mr_female": "mr-IN-AarohiNeural",
    "mr_male": "mr-IN-ManoharNeural",
    "en_male": "en-IN-PrabhatNeural",
    "en_female": "en-IN-NeerjaExpressiveNeural",
}


def ffprobe_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _trim_silence(raw_path: Path, out_path: Path, max_gap_sec: float = 0.35) -> str:
    """Remove dead air > 0.35s using auto-editor (preferred) or FFmpeg silenceremove."""
    if shutil.which("auto-editor"):
        try:
            subprocess.run(
                [
                    "auto-editor",
                    str(raw_path),
                    "--silent-speed",
                    "99999",
                    "--margin",
                    f"{min(0.12, max_gap_sec / 3):.2f}sec",
                    "--no-open",
                    "-o",
                    str(out_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if out_path.exists() and out_path.stat().st_size > 1000:
                return "auto-editor"
        except Exception:
            pass

    af = (
        "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-48dB:"
        f"stop_periods=-1:stop_silence={max_gap_sec:.2f}:stop_threshold=-48dB"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_path),
            "-af",
            af,
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "160k",
            str(out_path),
        ],
        check=True,
    )
    return "ffmpeg_silenceremove"


def _try_f5_tts(text: str, out_path: Path, ref_audio: str | None = None, ref_text: str = "") -> bool:
    """Optional GPU hook for SWivid/F5-TTS zero-shot voice cloning."""
    if not ref_audio or not Path(ref_audio).exists():
        return False
    try:
        from f5_tts.api import F5TTS  # type: ignore

        model = F5TTS()
        model.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=text, file_wave=str(out_path))
        return out_path.exists() and out_path.stat().st_size > 1000
    except Exception as exc:
        print(f"[audio] F5-TTS unavailable ({exc}); falling back to edge-tts.")
        return False


def _try_kokoro(text: str, out_path: Path, voice: str = "hm_omega") -> bool:
    """Optional local hook for hexgrad/kokoro lightweight TTS."""
    if os.getenv("USE_KOKORO", "false").lower() not in {"true", "1", "yes"}:
        return False
    try:
        import soundfile as sf  # type: ignore
        from kokoro import KPipeline  # type: ignore

        lang_code = "h" if voice.startswith("h") else "a"
        pipe = KPipeline(lang_code=lang_code)
        chunks = [audio for _, _, audio in pipe(text, voice=voice)]
        if chunks:
            import numpy as np

            sf.write(str(out_path), np.concatenate(chunks), 24000)
            return out_path.exists() and out_path.stat().st_size > 1000
    except Exception as exc:
        print(f"[audio] Kokoro unavailable ({exc}); falling back to edge-tts.")
    return False


async def _run_edge_tts(
    text: str,
    voice_id: str,
    out_path: Path,
    rate: str = "+4%",
    pitch: str = "+0Hz",
) -> list[dict[str, Any]]:
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice_id,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary",
    )
    words: list[dict[str, Any]] = []
    with open(out_path, "wb") as f:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype == "WordBoundary":
                start = chunk["offset"] / 10_000_000.0
                dur = chunk["duration"] / 10_000_000.0
                tok = str(chunk.get("text", "")).strip()
                if tok:
                    words.append({"text": tok, "start": round(start, 3), "end": round(start + max(dur, 0.08), 3)})
    return words


def _estimate_word_timings(text: str, duration: float) -> list[dict[str, Any]]:
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []
    weights = [max(1.4, len(w)) + (3.0 if w.endswith(("।", "!", "?", ".")) else 1.5 if w.endswith((",", "—")) else 0.0) for w in words]
    total_w = sum(weights)
    usable = max(0.2, duration - 0.1)
    cur = 0.04
    out: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        out.append({"text": w, "start": round(cur, 3), "end": round(cur + max(span * 0.9, 0.07), 3)})
        cur += span
    return out


def generate_scene_audio(
    scene: dict[str, Any],
    voice_id: str,
    audio_dir: Path,
    rate: str = "+4%",
    pitch: str = "+0Hz",
    ref_audio: str | None = None,
    ref_text: str = "",
    retries: int = 8,
) -> dict[str, Any]:
    """Generate and silence-trim narration for one scene with ONE locked voice_id."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    scene_id = scene["scene_id"]
    text = scene["narration_text"].strip()
    raw_path = audio_dir / f"{scene_id}_raw.mp3"
    final_path = audio_dir / f"{scene_id}.mp3"

    words: list[dict[str, Any]] = []
    tts_engine = "edge-tts"

    # Optional local/GPU hooks (only invoked when explicitly enabled)
    if ref_audio and _try_f5_tts(text, raw_path.with_suffix(".wav"), ref_audio=ref_audio, ref_text=ref_text):
        raw_path = raw_path.with_suffix(".wav")
        tts_engine = "f5-tts"
    elif _try_kokoro(text, raw_path.with_suffix(".wav")):
        raw_path = raw_path.with_suffix(".wav")
        tts_engine = "kokoro"
    else:
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                words = asyncio.run(_run_edge_tts(text, voice_id, raw_path, rate=rate, pitch=pitch))
                if raw_path.exists() and raw_path.stat().st_size > 1000:
                    time.sleep(0.9)  # gentle pacing avoids WebSocket 1006 drops
                    break
                raise RuntimeError("Empty audio file")
            except Exception as exc:
                last_err = exc
                print(f"[audio] {scene_id} attempt {attempt}/{retries} failed ({voice_id}): {exc}")
                time.sleep(min(8.0, 2.0 * attempt))
        else:
            raise RuntimeError(f"Locked voice {voice_id} failed for {scene_id} after {retries} retries: {last_err}")

    raw_dur = ffprobe_duration(raw_path)
    trimmer = _trim_silence(raw_path, final_path, max_gap_sec=0.35)
    exact_dur = ffprobe_duration(final_path)

    # Rescale word timestamps proportionally if silence trimming shortened the clip
    if words and raw_dur > 0 and exact_dur < raw_dur * 0.98:
        ratio = exact_dur / raw_dur
        lead_shift = float(words[0]["start"]) * 0.75
        scaled: list[dict[str, Any]] = []
        for w in words:
            st = max(0.0, (float(w["start"]) - lead_shift) * ratio)
            en = max(st + 0.06, min(exact_dur, (float(w["end"]) - lead_shift) * ratio))
            scaled.append({"text": w["text"], "start": round(st, 3), "end": round(en, 3)})
        words = scaled
    elif not words:
        words = _estimate_word_timings(text, exact_dur)

    if raw_path.exists():
        raw_path.unlink()

    return {
        "scene_id": scene_id,
        "audio_path": str(final_path),
        "audio_duration": round(exact_dur, 4),
        "voice_id": voice_id,
        "tts_engine": tts_engine,
        "trimmer": trimmer,
        "words": words,
    }


def generate_all_audio(
    scenes: list[dict[str, Any]],
    voice_id: str,
    work_dir: Path,
    rate: str = "+4%",
    pitch: str = "+0Hz",
    ref_audio: str | None = None,
    ref_text: str = "",
) -> list[dict[str, Any]]:
    """Phase 1 of Audio-First pipeline: generate ALL scene audio clips BEFORE any visuals."""
    audio_dir = work_dir / "audio"
    manifest: list[dict[str, Any]] = []
    for scene in scenes:
        info = generate_scene_audio(
            scene=scene,
            voice_id=voice_id,
            audio_dir=audio_dir,
            rate=rate,
            pitch=pitch,
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
        print(f"[audio] {info['scene_id']}: {info['audio_duration']:.3f}s ({info['voice_id']}, {info['trimmer']})")
        manifest.append(info)

    (work_dir / "audio_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
