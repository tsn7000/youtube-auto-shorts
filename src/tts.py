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


def _ensure_wav_bytes(raw: bytes, sample_rate: int = 24000) -> bytes:
    """Return valid WAV bytes whether the model output already has a RIFF header or is raw PCM (audio/l16)."""
    if raw[:4] == b"RIFF":
        return raw
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _detect_silence_midpoints(wav_path: Path, noise_db: str = "-36dB", min_dur: float = 0.35) -> list[tuple[float, float]]:
    """Return list of (midpoint_sec, gap_duration_sec) from FFmpeg silencedetect."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(wav_path),
            "-af",
            f"silencedetect=noise={noise_db}:d={min_dur}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", proc.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", proc.stderr)]
    mids: list[tuple[float, float]] = []
    for st, en in zip(starts, ends):
        if en > st:
            mids.append(((st + en) / 2.0, en - st))
    return mids


def _split_episode_audio(
    master_wav: Path,
    clean_texts: list[str],
    out_paths: list[Path],
) -> list[float]:
    """Slice one continuous multi-scene narration WAV into exact per-scene MP3s aligned to silence valleys."""
    total_dur = get_audio_duration(master_wav)
    n = len(clean_texts)
    if n == 1:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(master_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out_paths[0])],
            check=True,
        )
        return [get_audio_duration(out_paths[0])]

    weights = [max(4.0, float(len(t))) for t in clean_texts]
    total_w = sum(weights)
    expected: list[float] = []
    acc = 0.0
    for w in weights[:-1]:
        acc += total_dur * (w / total_w)
        expected.append(acc)

    # Prefer longer pauses near each expected boundary
    mids = _detect_silence_midpoints(master_wav, noise_db="-35dB", min_dur=0.28)
    cuts: list[float] = [0.0]
    prev_cut = 0.0
    for i, exp_t in enumerate(expected):
        window = max(2.8, total_dur / n * 0.45)
        candidates = [
            (m, d)
            for (m, d) in mids
            if (prev_cut + 1.5) < m < (total_dur - 1.5 * (n - 1 - i)) and abs(m - exp_t) <= window
        ]
        if candidates:
            # Score balances pause length and proximity to expected word-count boundary
            best_m = max(candidates, key=lambda md: md[1] * 2.5 - abs(md[0] - exp_t) * 0.35)[0]
        else:
            best_m = max(prev_cut + 1.5, min(total_dur - 1.5 * (n - 1 - i), exp_t))
        cuts.append(best_m)
        prev_cut = best_m
    cuts.append(total_dur)

    durations: list[float] = []
    for i, out_p in enumerate(out_paths):
        st = cuts[i]
        seg_dur = max(1.0, cuts[i + 1] - st)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{st:.4f}",
                "-i",
                str(master_wav),
                "-t",
                f"{seg_dur:.4f}",
                "-af",
                "afade=t=in:st=0:d=0.04",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(out_p),
            ],
            check=True,
        )
        durations.append(get_audio_duration(out_p))
    return durations


def synthesize_episode_gemini_tts(
    scenes: list[dict[str, Any]],
    voice: str,
    model: str,
    default_style: str,
    out_paths: list[Path],
    work_dir: Path,
) -> list[tuple[float, list[dict[str, Any]], str]] | None:
    """Synthesize ALL scenes of an episode in ONE Gemini TTS API call (uses only 1/10 daily Free Tier RPD!)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    import base64

    clean_texts = [re.sub(r"\s{2,}", " ", re.sub(r"<[^>]+>", "", str(s["narration"]))).strip() for s in scenes]
    content_items: list[dict[str, Any]] = []
    for idx, s in enumerate(scenes):
        spoken = str(s.get("tts_text") or s["narration"]).strip()
        if idx < len(scenes) - 1:
            spoken = f"{spoken} ... <short pause> <short pause>"
        content_items.append({
            "type": "text",
            "text": spoken,
            "annotations": [{
                "type": "speech_metadata",
                "style": str(s.get("emotion_style") or default_style),
            }],
        })

    # Try models with independent Free Tier daily pools (10 RPD each -> 40 episodes/day capacity!)
    model_candidates = []
    for m in [
        "gemini-3.8-flash-tts",
        model,
        "gemini-3.8-flash-lite-tts",
        "gemini-3.1-flash-tts-preview",
        "gemini-2.5-flash-preview-tts",
    ]:
        if m and m not in model_candidates:
            model_candidates.append(m)

    master_wav = work_dir / "episode_gemini_master.wav"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    for cand in model_candidates:
        try:
            if cand.startswith("gemini-3.8"):
                # Interactions API (native per-scene speech_metadata + inline vocal tags)
                url = "https://generativelanguage.googleapis.com/v1beta/interactions"
                payload = {
                    "model": cand,
                    "input": [{"type": "user_input", "content": content_items}],
                    "response_format": {"type": "audio"},
                    "generation_config": {"speech_config": [{"voice": voice}]},
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=(10, 120))
                audio_b64 = None
                if resp.status_code == 200:
                    body = resp.json()
                    for step in body.get("steps", []):
                        if step.get("type") == "model_output":
                            for part in step.get("content", []):
                                if part.get("type") == "audio" and part.get("data"):
                                    audio_b64 = part["data"]
                    if not audio_b64:
                        audio_b64 = (body.get("output_audio") or {}).get("data")
                else:
                    print(f"[tts] Batch Gemini-TTS ({cand}) HTTP {resp.status_code}: {resp.text[:180]}", flush=True)
                    continue
            else:
                # Legacy generateContent TTS models (separate fresh Free Tier RPD pool!)
                joined = "\n\n... \n\n".join(clean_texts)
                prompt = (
                    "Read this emotional Hindi story narration slowly from the heart with natural warmth, "
                    "soft sadness, gentle breaths, and a clear 1-second pause at each blank line. "
                    f"Speak ONLY the Hindi lines:\n\n{joined}"
                )
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent"
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
                        },
                    },
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=(10, 120))
                audio_b64 = None
                if resp.status_code == 200:
                    body = resp.json()
                    for cand_item in body.get("candidates", []):
                        for part in cand_item.get("content", {}).get("parts", []):
                            inline = part.get("inlineData") or {}
                            if inline.get("data"):
                                audio_b64 = inline["data"]
                                break
                else:
                    print(f"[tts] Batch Gemini-TTS ({cand}) HTTP {resp.status_code}: {resp.text[:180]}", flush=True)
                    continue

            if not audio_b64:
                print(f"[tts] Batch Gemini-TTS ({cand}) returned empty audio.", flush=True)
                continue

            wav_bytes = _ensure_wav_bytes(base64.b64decode(audio_b64))
            master_wav.parent.mkdir(parents=True, exist_ok=True)
            master_wav.write_bytes(wav_bytes)
            master_dur = get_audio_duration(master_wav)
            print(f"[tts] Batch Gemini-TTS SUCCESS ({cand}/{voice}) -> 1 API call = {master_dur:.2f}s total!", flush=True)

            durations = _split_episode_audio(master_wav, clean_texts, out_paths)
            results: list[tuple[float, list[dict[str, Any]], str]] = []
            for idx, (dur, txt) in enumerate(zip(durations, clean_texts)):
                print(f"[tts]   Scene {idx + 1}/{len(scenes)} sliced -> {dur:.3f}s", flush=True)
                results.append((dur, _estimate_word_timings(txt, dur), voice))
            return results
        except requests.Timeout:
            print(f"[tts] Batch Gemini-TTS ({cand}) timed out (120s).", flush=True)
        except Exception as exc:
            print(f"[tts] Batch Gemini-TTS ({cand}) failed: {exc}", flush=True)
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
