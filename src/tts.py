"""Studio-quality Indian voiceover synthesis.

Provider priority:
1. Pollinations microsoft/mai-voice-2.1 (hi-IN-Arjun / hi-IN-Kavya / hi-IN-Dhruv) via POLLINATIONS_API_KEY
   — natural long-passage narration, consistent Indian Hindi voice across every scene, zero 1006 drops.
2. edge-tts v7 (WordBoundary timing, generous primary retries so gender never flips mid-story).
3. gTTS (tld="co.in") emergency fallback.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import edge_tts
import requests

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
    """Pause-aware proportional word timings so captions lock tightly to natural speech rhythm."""
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []

    weights: list[float] = []
    for w in words:
        base = max(1.4, float(len(w)))
        # Natural spoken pauses on Hindi/English punctuation
        if w.endswith(("...", "…")):
            base += 3.8
        elif w.endswith(("।", "!", "?", ".")):
            base += 3.2
        elif w.endswith((",", ";", ":", "—")):
            base += 1.9
        weights.append(base)

    total_w = sum(weights)
    lead_in = 0.06
    usable = max(0.25, duration - 0.18)
    cur = lead_in
    timings: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        # Keep highlight tight on the word, leaving tiny pause gap after sentence breaks
        speak_span = span * (0.72 if w.endswith(("।", "!", "?", ".", "...", "…")) else 0.94)
        timings.append({"text": w, "start": round(cur, 3), "end": round(cur + max(speak_span, 0.08), 3)})
        cur += span
    return timings


def _synthesize_pollinations_mai(
    text: str,
    model: str,
    voice: str,
    out_path: Path,
    retries: int = 3,
) -> tuple[float, list[dict[str, Any]]] | None:
    api_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    if not api_key:
        return None

    url = "https://gen.pollinations.ai/v1/audio/speech"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": text.strip(),
        "voice": voice,
        "response_format": "mp3",
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200 and len(resp.content) > 2000:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(resp.content)
                dur = get_audio_duration(out_path)
                print(f"[tts] MAI-Voice ({voice}) generated {dur:.2f}s audio.")
                return dur, _estimate_word_timings(text, dur)
            print(f"[tts] Pollinations MAI HTTP {resp.status_code}: {resp.text[:160]}")
            if resp.status_code in {401, 402, 403}:
                return None
        except Exception as exc:
            print(f"[tts] Pollinations MAI attempt {attempt}/{retries} failed: {exc}")
        time.sleep(2.0 * attempt)
    return None


async def _synthesize_edge_scene(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    out_path: Path,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    language: str = "hi",
    pollinations_model: str = "microsoft/mai-voice-2.1",
    pollinations_voice: str | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    # 1. Preferred studio-grade Indian storyteller voice via Pollinations MAI-Voice-2.1
    if pollinations_voice and os.getenv("TTS_PROVIDER", "auto").strip().lower() in {"auto", "pollinations", "mai"}:
        mai_res = _synthesize_pollinations_mai(text, model=pollinations_model, voice=pollinations_voice, out_path=out_path)
        if mai_res is not None:
            return mai_res

    # 2. Fallback: edge-tts with generous primary retries so gender never flips mid-story
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            words = asyncio.run(_synthesize_edge_scene(text, voice, rate, pitch, out_path))
            if out_path.exists() and out_path.stat().st_size > 1000:
                duration = get_audio_duration(out_path)
                if not words:
                    words = _estimate_word_timings(text, duration)
                time.sleep(1.2)
                return duration, words
            raise RuntimeError("Generated audio file was empty.")
        except Exception as exc:
            last_err = exc
            print(f"[tts] edge-tts {voice} attempt {attempt}/{retries} failed: {exc}")
            time.sleep(min(10.0, 2.5 * attempt))

    for v in VOICE_FALLBACKS.get(voice, []):
        for attempt in range(1, 3):
            try:
                words = asyncio.run(_synthesize_edge_scene(text, v, rate, pitch, out_path))
                if out_path.exists() and out_path.stat().st_size > 1000:
                    duration = get_audio_duration(out_path)
                    if not words:
                        words = _estimate_word_timings(text, duration)
                    time.sleep(1.2)
                    return duration, words
            except Exception as exc:
                last_err = exc
                print(f"[tts] Fallback edge-tts {v} attempt {attempt}/2 failed: {exc}")
                time.sleep(3.0 * attempt)

    # 3. Last-resort Indian-accent gTTS fallback
    try:
        lang_prefix = (language or voice.split("-")[0]).lower()
        return _synthesize_gtts_fallback(text, lang_prefix, out_path)
    except Exception as gtts_err:
        raise RuntimeError(f"All TTS providers failed. edge-tts={last_err}; gTTS={gtts_err}")


def save_timings(timings: list[dict[str, Any]], out_path: Path) -> None:
    out_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
