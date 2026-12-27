"""Studio-quality Audio-First TTS with auto-editor silence trimming and single-voice lock.

Rules enforced:
- Uses ONE single fixed voice_id across the entire narration.
- Never switches voices randomly — switches to the configured female voice ONLY when an
  explicit `[FEMALE]` tag appears in the narration text (and strips the tag before speaking).
- Trims dead silence > 0.35s on EVERY generated clip via `WyattBlue/auto-editor` (when installed)
  or FFmpeg `silenceremove`, then rescales word timestamps and measures exact duration via ffprobe.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import edge_tts
import ffmpeg
import requests

FEMALE_TAG_RE = re.compile(r"\[FEMALE\]", re.IGNORECASE)


def get_audio_duration(audio_path: Path) -> float:
    """Read exact media duration in seconds using kkroening/ffmpeg-python (ffprobe)."""
    probe = ffmpeg.probe(str(audio_path))
    dur = probe.get("format", {}).get("duration")
    if dur is None:
        for s in probe.get("streams", []):
            if s.get("duration") is not None:
                dur = s["duration"]
                break
    return float(dur)


def parse_voice_tag(text: str, default_voice: str, female_voice: str) -> tuple[str, str]:
    """Return (clean_text, voice_id); switches to female_voice ONLY if [FEMALE] tag is present."""
    if FEMALE_TAG_RE.search(text):
        cleaned = re.sub(r"\s{2,}", " ", FEMALE_TAG_RE.sub("", text)).strip()
        return cleaned, female_voice
    return text.strip(), default_voice


def _trim_silence(raw_path: Path, out_path: Path, max_gap_sec: float = 0.35, tempo: float = 1.0) -> str:
    """Trim dead silence > 0.35s via auto-editor (preferred) or FFmpeg silenceremove."""
    safe_tempo = max(0.85, min(1.5, float(tempo)))
    trim_input = raw_path
    used_tool = "ffmpeg_silenceremove"

    if shutil.which("auto-editor"):
        ae_out = out_path.with_suffix(".ae.mp3")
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
                    str(ae_out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if ae_out.exists() and ae_out.stat().st_size > 1000:
                trim_input = ae_out
                used_tool = "auto-editor"
        except Exception as exc:
            print(f"[tts] auto-editor fallback ({exc}); using FFmpeg silenceremove.")

    try:
        if used_tool == "auto-editor" and abs(safe_tempo - 1.0) < 0.01:
            shutil.move(str(trim_input), str(out_path))
            return used_tool

        af_chain = []
        if used_tool != "auto-editor":
            af_chain.append(
                "silenceremove=start_periods=1:start_silence=0.06:start_threshold=-50dB:"
                f"stop_periods=-1:stop_silence={max_gap_sec:.2f}:stop_threshold=-50dB"
            )
        if abs(safe_tempo - 1.0) >= 0.01:
            af_chain.append(f"atempo={safe_tempo:.3f}")

        (
            ffmpeg
            .input(str(trim_input))
            .output(str(out_path), af=",".join(af_chain), acodec="libmp3lame", audio_bitrate="160k")
            .overwrite_output()
            .run(quiet=True)
        )
        return used_tool
    finally:
        if used_tool == "auto-editor" and trim_input.exists() and trim_input != out_path:
            trim_input.unlink()


def _estimate_word_timings(text: str, duration: float) -> list[dict[str, Any]]:
    """Pause-aware proportional word timings used only when WordBoundary/WhisperX are unavailable."""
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
    lead_in = 0.04
    usable = max(0.20, duration - 0.10)
    cur = lead_in
    timings: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        speak_span = span * (0.74 if w.endswith(("।", "!", "?", ".", "...", "…")) else 0.94)
        timings.append({"text": w, "start": round(cur, 3), "end": round(cur + max(speak_span, 0.07), 3)})
        cur += span
    return timings


def _rescale_word_timings(words: list[dict[str, Any]], raw_dur: float, trimmed_dur: float) -> list[dict[str, Any]]:
    """Re-align edge-tts WordBoundary timestamps cleanly after silence trimming."""
    if not words or raw_dur <= 0 or trimmed_dur >= raw_dur * 0.985:
        return words
    lead_shift = float(words[0]["start"]) * 0.80
    span_in = max(0.1, raw_dur - lead_shift)
    ratio = trimmed_dur / span_in
    rescaled: list[dict[str, Any]] = []
    for w in words:
        st = max(0.0, (float(w["start"]) - lead_shift) * ratio)
        en = max(st + 0.06, min(trimmed_dur, (float(w["end"]) - lead_shift) * ratio))
        rescaled.append({"text": w["text"], "start": round(st, 3), "end": round(en, 3)})
    return rescaled


def _synthesize_pollinations_mai(
    text: str,
    model: str,
    voice: str,
    out_path: Path,
    tempo: float = 1.18,
    retries: int = 4,
) -> tuple[float, list[dict[str, Any]]] | None:
    api_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    if not api_key:
        return None

    url = "https://gen.pollinations.ai/v1/audio/speech"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "input": text.strip(), "voice": voice, "response_format": "mp3"}

    raw_tmp = out_path.with_suffix(".raw.mp3")
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200 and len(resp.content) > 2000:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                raw_tmp.write_bytes(resp.content)
                try:
                    tool = _trim_silence(raw_tmp, out_path, max_gap_sec=0.35, tempo=tempo)
                finally:
                    if raw_tmp.exists():
                        raw_tmp.unlink()
                dur = get_audio_duration(out_path)
                print(f"[tts] MAI-Voice ({voice}, {tool}, tempo={tempo:.2f}x) -> {dur:.3f}s")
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
                    words.append({"text": token, "start": round(start, 3), "end": round(start + max(dur, 0.08), 3)})
    return words


def _synthesize_gemini_tts(
    text: str,
    model: str,
    voice: str,
    style: str,
    out_path: Path,
    max_gap_sec: float = 0.65,
    retries: int = 6,
) -> tuple[float, list[dict[str, Any]]] | None:
    """Expressive emotional storytelling TTS via Gemini 3.8 TTS REST API (real socket timeout, zero hanging threads)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    import base64

    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    raw_wav = out_path.with_suffix(".gemini.wav")
    clean_display = re.sub(r"\s{2,}", " ", re.sub(r"<[^>]+>", "", text)).strip()
    alt_model = "gemini-3.8-flash-tts" if model == "gemini-3.8-flash-lite-tts" else "gemini-3.8-flash-lite-tts"

    for attempt in range(1, retries + 1):
        active_model = model if attempt % 2 == 1 else alt_model
        payload = {
            "model": active_model,
            "input": [{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": text.strip(),
                    "annotations": [{
                        "type": "speech_metadata",
                        "style": style,
                    }],
                }],
            }],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": voice}]},
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(10, 40))
            if resp.status_code == 200:
                body = resp.json()
                audio_b64 = None
                for step in body.get("steps", []):
                    if step.get("type") == "model_output":
                        for part in step.get("content", []):
                            if part.get("type") == "audio" and part.get("data"):
                                audio_b64 = part["data"]
                if not audio_b64:
                    oa = body.get("output_audio") or {}
                    audio_b64 = oa.get("data")
                if audio_b64:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_wav.write_bytes(base64.b64decode(audio_b64))
                    try:
                        tool = _trim_silence(raw_wav, out_path, max_gap_sec=max_gap_sec, tempo=1.0)
                    finally:
                        if raw_wav.exists():
                            raw_wav.unlink()
                    dur = get_audio_duration(out_path)
                    print(f"[tts] Gemini-TTS ({active_model}/{voice}, {tool}, gap={max_gap_sec:.2f}s) -> {dur:.3f}s", flush=True)
                    # Gentle pacing to stay within free-tier RPM burst limits
                    time.sleep(5.0)
                    return dur, _estimate_word_timings(clean_display, dur)
                print(f"[tts] Gemini-TTS attempt {attempt}/{retries} ({active_model}) empty audio payload.", flush=True)
            else:
                print(f"[tts] Gemini-TTS attempt {attempt}/{retries} ({active_model}) HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
        except requests.Timeout:
            print(f"[tts] Gemini-TTS attempt {attempt}/{retries} ({active_model}) timed out (40s).", flush=True)
        except Exception as exc:
            print(f"[tts] Gemini-TTS attempt {attempt}/{retries} ({active_model}) failed: {exc}", flush=True)
        time.sleep(min(20.0, 4.0 * attempt))
    return None


def resolve_tts_provider(cfg: dict[str, Any], lang: str) -> tuple[str, str, str, str]:
    """Pick ONE fixed provider + (default_voice, female_voice, model) BEFORE generating scenes.

    Default (`auto` / `edge_tts`) uses `edge-tts` because MAI-Voice-2.1 on Pollinations
    hallucinates extra words and repeats Hindi sentences. `gemini_tts` and `pollinations_mai`
    remain explicitly selectable via `TTS_PROVIDER`.
    """
    forced = os.getenv("TTS_PROVIDER", cfg.get("tts", {}).get("provider", "edge_tts")).strip().lower()
    tts_cfg = cfg.get("tts", {})

    if forced in {"gemini", "gemini_tts"}:
        g_model = os.getenv("GEMINI_TTS_MODEL", "").strip() or tts_cfg.get("gemini_model", "gemini-3.8-flash-tts")
        g_voices = tts_cfg.get("gemini_voices", {})
        g_voice = os.getenv("GEMINI_TTS_VOICE", "").strip() or g_voices.get(lang, "Charon")
        g_female = g_voices.get(f"{lang}_female", g_voices.get("hi_female", "Kore"))
        if os.getenv("GEMINI_API_KEY", "").strip():
            return ("gemini_tts", g_voice, g_female, g_model)
        print("[tts] TTS_PROVIDER=gemini_tts requested but GEMINI_API_KEY missing; falling back to edge_tts.")

    if forced in {"pollinations", "pollinations_mai", "mai"}:
        mai_model = tts_cfg.get("pollinations_model", "microsoft/mai-voice-2.1")
        mai_voices = tts_cfg.get("pollinations_voices", {})
        mai_voice = os.getenv("MAI_VOICE", "").strip() or mai_voices.get(lang, "hi-IN-Arjun")
        mai_female = mai_voices.get(f"{lang}_female", mai_voices.get("hi_female", "hi-IN-Kavya"))
        if os.getenv("POLLINATIONS_API_KEY", "").strip():
            return ("pollinations_mai", mai_voice, mai_female, mai_model)
        print("[tts] TTS_PROVIDER=pollinations_mai requested but POLLINATIONS_API_KEY missing; falling back to edge_tts.")

    edge_voices = cfg.get("voices", {})
    edge_voice = os.getenv("TTS_VOICE", "").strip() or edge_voices.get(lang, cfg["channel"]["voice"])
    edge_female = edge_voices.get(f"{lang}_female", edge_voices.get("hi_female", "hi-IN-SwaraNeural"))
    return ("edge_tts", edge_voice, edge_female, "")


def synthesize_voiceover(
    text: str,
    voice: str,
    out_path: Path,
    rate: str = "+5%",
    pitch: str = "-2Hz",
    retries: int = 8,
    language: str = "hi",
    provider: str = "edge_tts",
    female_voice: str = "hi-IN-SwaraNeural",
    pollinations_model: str = "microsoft/mai-voice-2.1",
    pollinations_tempo: float = 1.0,
    strict_single_voice: bool = True,
    gemini_style: str = "deeply emotional, soft, intimate Hindi storyteller speaking slowly from the heart with real human warmth, subtle sadness, and natural breathing pauses",
    gemini_max_gap_sec: float = 0.65,
) -> tuple[float, list[dict[str, Any]], str]:
    """Generate silence-trimmed audio strictly locked to ONE voice unless [FEMALE] tag is present."""
    clean_text, active_voice = parse_voice_tag(text, default_voice=voice, female_voice=female_voice)

    if provider == "gemini_tts":
        res = _synthesize_gemini_tts(
            clean_text,
            model=pollinations_model or "gemini-3.8-flash-tts",
            voice=active_voice,
            style=gemini_style,
            out_path=out_path,
            max_gap_sec=gemini_max_gap_sec,
            retries=4,
        )
        if res is not None:
            return res[0], res[1], active_voice
        if strict_single_voice:
            raise RuntimeError(f"Gemini-TTS ({active_voice}) failed; strict_single_voice blocked voice switch.")

    # Non-Gemini TTS engines cannot interpret inline <pause>/<sigh> tags, so strip them.
    clean_text = re.sub(r"\s{2,}", " ", re.sub(r"<[^>]+>", "", clean_text)).strip()

    if provider == "pollinations_mai":
        res = _synthesize_pollinations_mai(
            clean_text,
            model=pollinations_model,
            voice=active_voice,
            out_path=out_path,
            tempo=pollinations_tempo,
            retries=4,
        )
        if res is not None:
            return res[0], res[1], active_voice
        if strict_single_voice:
            raise RuntimeError(f"MAI-Voice ({active_voice}) failed; strict_single_voice blocked voice switch.")

    raw_tmp = out_path.with_suffix(".raw.mp3")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            words = asyncio.run(_synthesize_edge_scene(clean_text, active_voice, rate, pitch, raw_tmp))
            if raw_tmp.exists() and raw_tmp.stat().st_size > 1000:
                raw_dur = get_audio_duration(raw_tmp)
                try:
                    tool = _trim_silence(raw_tmp, out_path, max_gap_sec=0.35, tempo=1.0)
                finally:
                    if raw_tmp.exists():
                        raw_tmp.unlink()
                trimmed_dur = get_audio_duration(out_path)
                if words:
                    words = _rescale_word_timings(words, raw_dur, trimmed_dur)
                else:
                    words = _estimate_word_timings(clean_text, trimmed_dur)
                print(f"[tts] edge-tts ({active_voice}, {tool}) -> {trimmed_dur:.3f}s (raw {raw_dur:.3f}s)")
                time.sleep(0.9)
                return trimmed_dur, words, active_voice
            raise RuntimeError("Generated audio file was empty.")
        except Exception as exc:
            last_err = exc
            print(f"[tts] edge-tts {active_voice} attempt {attempt}/{retries} failed: {exc}")
            time.sleep(min(8.0, 2.0 * attempt))

    raise RuntimeError(
        f"edge-tts ({active_voice}) failed after {retries} retries (strict_single_voice prevented random switch): {last_err}"
    )


def save_timings(timings: list[dict[str, Any]], out_path: Path) -> None:
    out_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
