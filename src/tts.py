"""edge-tts voiceover synthesis with WordBoundary timing, retry backoff, and gTTS backup."""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import edge_tts

VOICE_FALLBACKS = {
    "hi-IN-MadhurNeural": ["hi-IN-SwaraNeural"],
    "hi-IN-SwaraNeural": ["hi-IN-MadhurNeural"],
    "mr-IN-AarohiNeural": ["mr-IN-ManoharNeural"],
    "mr-IN-ManoharNeural": ["mr-IN-AarohiNeural"],
    "en-IN-PrabhatNeural": ["en-IN-NeerjaExpressiveNeural", "en-IN-NeerjaNeural"],
    "en-IN-NeerjaExpressiveNeural": ["en-IN-NeerjaNeural", "en-IN-PrabhatNeural"],
}


def get_audio_duration(audio_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        text=True,
    ).strip()
    return max(0.5, float(out))


def _estimate_word_timings(text: str, duration: float) -> list[dict[str, Any]]:
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []
    weights = [max(1, len(w)) for w in words]
    total_w = sum(weights)
    usable = max(0.2, duration - 0.12)
    cur = 0.04
    timings: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        timings.append({"text": w, "start": round(cur, 3), "end": round(cur + span, 3)})
        cur += span
    return timings


async def _synthesize_scene(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    out_path: Path,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Explicitly pass boundary="WordBoundary" for edge-tts >= 7.x
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary",
    )
    words: list[dict[str, Any]] = []
    with open(out_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_file.write(chunk["data"])
            elif ctype == "WordBoundary":
                start = chunk["offset"] / 10_000_000.0
                dur = chunk["duration"] / 10_000_000.0
                token = str(chunk.get("text", "")).strip()
                if token:
                    words.append(
                        {
                            "text": token,
                            "start": round(start, 3),
                            "end": round(start + max(dur, 0.08), 3),
                        }
                    )
    return words


def _synthesize_gtts_fallback(text: str, lang_prefix: str, out_path: Path) -> tuple[float, list[dict[str, Any]]]:
    from gtts import gTTS  # type: ignore

    lang = lang_prefix if lang_prefix in {"hi", "mr", "en"} else "hi"
    print(f"[tts] Using gTTS Indian accent fallback (lang={lang}, tld=co.in)...")
    tts = gTTS(text=text, lang=lang, tld="co.in", slow=False)
    tts.save(str(out_path))
    duration = get_audio_duration(out_path)
    return duration, _estimate_word_timings(text, duration)


def synthesize_voiceover(
    text: str,
    voice: str,
    out_path: Path,
    rate: str = "+6%",
    pitch: str = "+0Hz",
    retries: int = 6,
) -> tuple[float, list[dict[str, Any]]]:
    # Give primary narrator voice generous retries so gender never flips mid-story on 1006 blips
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            words = asyncio.run(_synthesize_scene(text, voice, rate, pitch, out_path))
            if out_path.exists() and out_path.stat().st_size > 1000:
                duration = get_audio_duration(out_path)
                if not words:
                    words = _estimate_word_timings(text, duration)
                time.sleep(1.2)  # gentle pacing keeps edge-tts WebSocket happy across 12-15 scenes
                return duration, words
            raise RuntimeError("Generated audio file was empty.")
        except Exception as exc:
            last_err = exc
            print(f"[tts] Voice={voice} attempt {attempt}/{retries} failed: {exc}")
            time.sleep(min(10.0, 2.5 * attempt))

    # Only rotate to backup voice if primary genuinely failed all retries
    for v in VOICE_FALLBACKS.get(voice, []):
        for attempt in range(1, 3):
            try:
                words = asyncio.run(_synthesize_scene(text, v, rate, pitch, out_path))
                if out_path.exists() and out_path.stat().st_size > 1000:
                    duration = get_audio_duration(out_path)
                    if not words:
                        words = _estimate_word_timings(text, duration)
                    time.sleep(1.2)
                    return duration, words
            except Exception as exc:
                last_err = exc
                print(f"[tts] Fallback voice={v} attempt {attempt}/2 failed: {exc}")
                time.sleep(3.0 * attempt)

    # Last-resort free fallback so a transient Microsoft close never kills a daily run
    try:
        lang_prefix = voice.split("-")[0].lower()
        return _synthesize_gtts_fallback(text, lang_prefix, out_path)
    except Exception as gtts_err:
        raise RuntimeError(f"edge-tts failed ({last_err}) and gTTS fallback failed ({gtts_err})")


def save_timings(timings: list[dict[str, Any]], out_path: Path) -> None:
    out_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
