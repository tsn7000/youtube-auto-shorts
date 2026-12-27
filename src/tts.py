"""Studio-quality Indian voiceover synthesis (Audio-First, strict single-voice lock).

Provider priority (locked for the entire video — NEVER switches voices mid-story):
1. Pollinations microsoft/mai-voice-2.1 (hi-IN-Arjun / hi-IN-Kavya / hi-IN-Dhruv) via POLLINATIONS_API_KEY
   with FFmpeg silence trimming + crisp tempo pacing so videos stay tight under 3 minutes.
2. edge-tts v7 (WordBoundary timing, fixed single voice ID, generous retries).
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


def _tighten_audio(raw_path: Path, out_path: Path, tempo: float = 1.18) -> None:
    """Trim dead leading/trailing/long pauses softly and gently speed up slow narration cleanly."""
    safe_tempo = max(0.85, min(1.5, float(tempo)))
    af = (
        "silenceremove=start_periods=1:start_silence=0.08:start_threshold=-52dB:"
        "stop_periods=-1:stop_silence=0.32:stop_threshold=-52dB,"
        f"atempo={safe_tempo:.3f}"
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


def _estimate_word_timings(text: str, duration: float) -> list[dict[str, Any]]:
    """Pause-aware proportional word timings so captions lock tightly to natural speech rhythm."""
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []

    weights: list[float] = []
    for w in words:
        base = max(1.4, float(len(w)))
        if w.endswith(("...", "…")):
            base += 3.6
        elif w.endswith(("।", "!", "?", ".")):
            base += 3.0
        elif w.endswith((",", ";", ":", "—")):
            base += 1.8
        weights.append(base)

    total_w = sum(weights)
    lead_in = 0.05
    usable = max(0.25, duration - 0.14)
    cur = lead_in
    timings: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        speak_span = span * (0.74 if w.endswith(("।", "!", "?", ".", "...", "…")) else 0.94)
        timings.append({"text": w, "start": round(cur, 3), "end": round(cur + max(speak_span, 0.08), 3)})
        cur += span
    return timings


def _synthesize_pollinations_mai(
    text: str,
    model: str,
    voice: str,
    out_path: Path,
    tempo: float = 1.24,
    retries: int = 4,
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

    raw_tmp = out_path.with_suffix(".raw.mp3")
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200 and len(resp.content) > 2000:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                raw_tmp.write_bytes(resp.content)
                try:
                    _tighten_audio(raw_tmp, out_path, tempo=tempo)
                finally:
                    if raw_tmp.exists():
                        raw_tmp.unlink()
                dur = get_audio_duration(out_path)
                print(f"[tts] MAI-Voice ({voice}, tempo={tempo:.2f}x) -> {dur:.2f}s")
                return dur, _estimate_word_timings(text, dur)
            print(f"[tts] Pollinations MAI HTTP {resp.status_code}: {resp.text[:160]}")
            if resp.status_code in {401, 402, 403}:
                return None
        except Exception as exc:
            print(f"[tts] Pollinations MAI attempt {attempt}/{retries} failed: {exc}")
        time.sleep(2.5 * attempt)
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


def resolve_tts_provider(cfg: dict[str, Any], lang: str) -> tuple[str, str, str]:
    """Pick ONE fixed provider + voice_id BEFORE generating any scene (never switches mid-video)."""
    forced = os.getenv("TTS_PROVIDER", cfg.get("tts", {}).get("provider", "auto")).strip().lower()
    tts_cfg = cfg.get("tts", {})
    mai_model = tts_cfg.get("pollinations_model", "microsoft/mai-voice-2.1")
    mai_voice = os.getenv("MAI_VOICE", "").strip() or tts_cfg.get("pollinations_voices", {}).get(lang, "hi-IN-Arjun")
    edge_voice = os.getenv("TTS_VOICE", "").strip() or cfg.get("voices", {}).get(lang, cfg["channel"]["voice"])

    has_poll_key = bool(os.getenv("POLLINATIONS_API_KEY", "").strip())
    if forced in {"pollinations", "mai"} or (forced == "auto" and has_poll_key):
        return ("pollinations_mai", mai_voice, mai_model)
    return ("edge_tts", edge_voice, "")


def synthesize_voiceover(
    text: str,
    voice: str,
    out_path: Path,
    rate: str = "+6%",
    pitch: str = "+0Hz",
    retries: int = 8,
    language: str = "hi",
    provider: str = "edge_tts",
    pollinations_model: str = "microsoft/mai-voice-2.1",
    pollinations_tempo: float = 1.24,
    strict_single_voice: bool = True,
) -> tuple[float, list[dict[str, Any]]]:
    """Generate audio strictly using the chosen single voice_id."""
    if provider == "pollinations_mai":
        res = _synthesize_pollinations_mai(
            text,
            model=pollinations_model,
            voice=voice,
            out_path=out_path,
            tempo=pollinations_tempo,
            retries=4,
        )
        if res is not None:
            return res
        if strict_single_voice:
            raise RuntimeError(f"MAI-Voice ({voice}) failed; strict_single_voice prevented mid-video voice switch.")

    if provider == "edge_tts" or not strict_single_voice:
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
        if strict_single_voice:
            raise RuntimeError(f"edge-tts ({voice}) failed after {retries} retries (strict_single_voice enabled): {last_err}")

    lang_prefix = (language or voice.split("-")[0]).lower()
    return _synthesize_gtts_fallback(text, lang_prefix, out_path)


def save_timings(timings: list[dict[str, Any]], out_path: Path) -> None:
    out_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
