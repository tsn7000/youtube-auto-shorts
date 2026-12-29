"""Emotional multi-character TTS powered by google-genai SDK (gemini-3.8-flash-tts).

Replaces edge-tts and gTTS completely:
- Reads GEMINI_API_KEY from environment variables.
- Auto-detects script language (Marathi vs Hindi) across the episode.
- Assigns a consistent prebuilt voice per character from characters.json across ALL episodes:
    narrator -> Puck
    male_lead -> Fenrir
    female_lead -> Aoede
    serious / deep / villain -> Charon
    friend_1 -> Orus
    friend_2 -> Zephyr
- Adds scene-appropriate emotional `style` annotations in `speech_metadata` plus inline vocal
  cues (<laugh>, <sigh>, <short pause>, <breath>) stripped from displayed subtitles.
- Outputs 24 kHz mono 16-bit PCM WAV per dialogue line.
- Batches lines by unique speaker voice (1 SDK call per speaking character per episode) so
  multi-character episodes stay safely under Gemini Free Tier daily request limits (10 RPD/model),
  with optional per-line mode via GEMINI_TTS_PER_LINE=true.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any

import ffmpeg
from google import genai

ROOT_DIR = Path(__file__).resolve().parent.parent
CHARACTERS_PATH = ROOT_DIR / "characters.json"

SAMPLE_RATE_24K = 24000
INLINE_TAG_RE = re.compile(r"<[^>]+>")
FEMALE_TAG_RE = re.compile(r"\[FEMALE\]", re.IGNORECASE)
EXPLICIT_SPEAKER_RE = re.compile(r"^\s*\[([A-Za-z0-9_]+)\]\s*:?\s*(.+)$", re.DOTALL)

# Common Devanagari cues distinguishing Marathi from Hindi reliably
_MARATHI_WORDS = {
    "आहे", "आहेत", "नाही", "नाहीत", "आणि", "पण", "त्याने", "त्याची", "त्याचा", "त्याचे",
    "तिने", "तिची", "मला", "तुम्ही", "तुला", "माझी", "माझा", "आईने", "होते", "होता",
    "झाले", "झाला", "झाली", "काय", "कसे", "कधी", "आता", "पुढे", "मग", "म्हणून", "म्हणाली",
    "म्हणाला", "पाहिजे", "करायचे", "केले", "केला", "घरात", "मध्ये", "वर", "ह्या", "त्याला",
}
_HINDI_WORDS = {
    "है", "हैं", "था", "थी", "थे", "नहीं", "और", "लेकिन", "पर", "उसने", "उसकी", "उसका",
    "उसके", "उसको", "मुझे", "तुम", "मैं", "माँ", "क्योंकि", "फिर", "गया", "गई", "गए",
    "रहा", "रही", "रहे", "बोला", "बोली", "बोले", "कहा", "कही", "किया", "किये", "क्या",
    "कैसे", "अब", "जब", "तब", "भी", "था", "थी", "होगा", "होगी", "लिए", "साथ",
}

DEFAULT_CHARACTER_VOICES: dict[str, str] = {
    "narrator": "Puck",
    "male_lead": "Fenrir",
    "female_lead": "Aoede",
    "serious": "Charon",
    "friend_1": "Orus",
    "friend_2": "Zephyr",
}


def load_characters_registry() -> dict[str, Any]:
    if CHARACTERS_PATH.exists():
        return json.loads(CHARACTERS_PATH.read_text(encoding="utf-8"))
    return {
        "voices": dict(DEFAULT_CHARACTER_VOICES),
        "characters": {
            "narrator": {"display_name": "Narrator", "role": "narrator", "voice": "Puck", "aliases": []}
        },
    }


def strip_inline_tags(text: str) -> str:
    """Remove inline vocal tags (<sigh>, <laugh>, <short pause>) and [TAG] prefixes for clean captions."""
    cleaned = FEMALE_TAG_RE.sub("", text)
    cleaned = INLINE_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"^\s*\[[A-Za-z0-9_]+\]\s*:?\s*", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def detect_script_language(text: str, hint: str = "hi") -> str:
    """Auto-detect Marathi ('mr') vs Hindi ('hi') from Devanagari script text."""
    if not text or not text.strip():
        return hint or "hi"
    if "ळ" in text or "ॲ" in text:
        return "mr"
    tokens = re.findall(r"[\u0900-\u097F]+", text)
    if not tokens:
        return hint if hint in {"hi", "mr", "en"} else "en"
    mr_score = sum(1 for t in tokens if t in _MARATHI_WORDS)
    hi_score = sum(1 for t in tokens if t in _HINDI_WORDS)
    if mr_score > hi_score:
        return "mr"
    if hi_score > mr_score:
        return "hi"
    return hint if hint in {"hi", "mr"} else "hi"


def _lang_name(lang_code: str) -> str:
    return {"mr": "Marathi", "hi": "Hindi", "en": "Indian English"}.get(lang_code, "Hindi")


def get_audio_duration(audio_path: Path) -> float:
    """Read exact media duration in seconds via ffmpeg-python (ffprobe)."""
    probe = ffmpeg.probe(str(audio_path))
    dur = probe.get("format", {}).get("duration")
    if dur is None:
        for s in probe.get("streams", []):
            if s.get("duration") is not None:
                dur = s["duration"]
                break
    return float(dur)


def _ensure_wav_24k_mono(raw: bytes, sample_rate: int = SAMPLE_RATE_24K) -> bytes:
    """Guarantee a valid 24 kHz mono 16-bit PCM WAV byte payload (handles raw audio/l16 PCM too)."""
    if raw[:4] == b"RIFF":
        return raw
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _write_wav_24k_mono(src_path: Path, out_wav: Path, max_gap_sec: float = 0.55) -> None:
    """Normalize any audio file to crisp 24 kHz mono 16-bit PCM WAV with gentle dead-air trimming."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    af = (
        f"silenceremove=start_periods=1:start_silence=0.06:start_threshold=-52dB:"
        f"stop_periods=-1:stop_silence={max_gap_sec:.2f}:stop_threshold=-52dB"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-af",
            af,
            "-ar",
            str(SAMPLE_RATE_24K),
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(out_wav),
        ],
        check=True,
    )


def _estimate_word_timings(text: str, duration: float) -> list[dict[str, Any]]:
    """Pause-aware proportional word timings for caption highlighting."""
    words = [w for w in strip_inline_tags(text).split() if w.strip()]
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
    lead_in = 0.03
    usable = max(0.20, duration - 0.08)
    cur = lead_in
    timings: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        speak_span = span * (0.74 if w.endswith(("।", "!", "?", ".", "...", "…")) else 0.94)
        timings.append({"text": w, "start": round(cur, 3), "end": round(cur + max(speak_span, 0.07), 3)})
        cur += span
    return timings


def resolve_character_voice(speaker_key: str, cfg: dict[str, Any], registry: dict[str, Any]) -> tuple[str, str]:
    """Return (canonical_character_key, prebuilt_voice_id) strictly consistent across all episodes."""
    role_voices = {
        **DEFAULT_CHARACTER_VOICES,
        **(registry.get("voices") or {}),
        **(cfg.get("tts", {}).get("character_voices") or {}),
    }
    chars = registry.get("characters") or {}
    key_norm = speaker_key.strip().lower()

    if key_norm in chars:
        ch = chars[key_norm]
        return key_norm, str(ch.get("voice") or role_voices.get(ch.get("role", "narrator"), "Puck"))

    if key_norm in role_voices:
        return key_norm, str(role_voices[key_norm])

    for cid, ch in chars.items():
        aliases = [str(a).lower() for a in (ch.get("aliases") or [])]
        if key_norm in aliases or key_norm == str(ch.get("display_name", "")).lower():
            return cid, str(ch.get("voice") or role_voices.get(ch.get("role", "narrator"), "Puck"))

    if key_norm in {"female", "girl", "woman", "mom", "mother", "heroine"}:
        return "maa", str(role_voices.get("female_lead", "Aoede"))
    if key_norm in {"male", "boy", "hero", "lead"}:
        return "rohan", str(role_voices.get("male_lead", "Fenrir"))
    if key_norm in {"villain", "deep", "boss", "elder", "father", "mentor"}:
        return "older_man", str(role_voices.get("serious", "Charon"))
    if key_norm in {"friend", "friend1", "friend_1"}:
        return "vikram", str(role_voices.get("friend_1", "Orus"))
    if key_norm in {"friend2", "friend_2", "supporting"}:
        return "guard", str(role_voices.get("friend_2", "Zephyr"))

    return "narrator", str(role_voices.get("narrator", "Puck"))


def _match_speaker_in_intro(intro_text: str, registry: dict[str, Any]) -> str | None:
    """Detect which recurring character is speaking right before 'कहा —' / 'बोले —' / 'पूछा —'."""
    low = intro_text.lower()
    # Explicit priority: named speakers / specific roles first
    for cid in ("vikram", "maa", "doctor", "guard", "older_man", "papa", "aarav", "rohan"):
        ch = (registry.get("characters") or {}).get(cid)
        if not ch:
            continue
        for alias in ch.get("aliases") or []:
            if str(alias).lower() in low:
                return cid
    # Pronoun fallback for continuation lines ("वो बोलीं —", "उसने कहा —", "उन्होंने पूछा —")
    if any(p in low for p in ("बोलीं", "कहती", "मम्मी", "माँ")):
        return "maa"
    if any(p in low for p in ("उन्होंने", "बुज़ुर्ग", "साहब")):
        return "older_man"
    if any(p in low for p in ("उसने", "रोहन")):
        return "rohan"
    return None


def _inject_vocal_cues(text: str, is_dialogue: bool = False) -> str:
    """Ensure subtle expressive inline vocal cues without cluttering text that already has cues."""
    if "<" in text and ">" in text:
        return text.strip()
    t = text.strip()
    # Add natural <short pause> after ellipses or mid-sentence em-dashes
    t = re.sub(r"\.\.\.\s*", "... <short pause> ", t)
    low = t.lower()
    if any(k in low for k in ("हँस", "मुस्कुरा", "मज़ाक", "laugh", "smile", "joke", "हसून", "हसला")):
        if not is_dialogue:
            t = f"<short pause> {t}"
    elif any(k in low for k in ("रो", "आँसू", "टूट", "थक", "माफ़", "अकेला", "उदास", "दुख", "दुःख", "रडला", "अश्रू")):
        t = f"{t} <sigh>"
    return re.sub(r"\s{2,}", " ", t).strip()


def infer_emotion_style(text: str, base_style: str, language: str, speaker_key: str) -> str:
    """Select nuanced emotional acting instructions in speech_metadata.style."""
    lang_label = _lang_name(language)
    if base_style and len(base_style.strip()) >= 12 and "storyteller speaking" not in base_style.lower():
        style = base_style.strip()
        if lang_label.lower() not in style.lower():
            return f"{style} (spoken in natural {lang_label})"
        return style

    low = text.lower()
    if any(k in low for k in ("हँस", "मज़ाक", "हाहा", "funny", "laugh", "joke", "हस")):
        mood = "warm, amused, playful and lively with a gentle smile in the voice"
    elif any(k in low for k in ("चुपचाप", "अंधेरे", "डर", "whisper", "खामोशी", "सन्नाटा", "आवाज़ नहीं", "रात्री")):
        mood = "hushed, suspenseful, scary soft whisper with trembling quiet tension"
    elif any(k in low for k in ("अचानक", "कड़की", "झटके", "फट पड़ा", "गिर पड़ीं", "काँप", "दस मिनट")):
        mood = "excited, dramatic, urgent and breathless with sharp emotional stakes"
    elif any(k in low for k in ("रोया", "रो पड़ा", "आँसू", "अकेला", "उदास", "दर्द", "माफ़", "टूट गया", "असफल", "चले गए", "बदकिस्मत", "रडला")):
        mood = "deeply sad, heartbroken, soft and fragile with genuine human grief and gentle pauses"
    elif any(k in low for k in ("मुस्कुरा", "दुआ", "गर्व", "शुक्रिया", "सुकून", "खुशी", "उम्मीद", "बर्थडे", "लड्डू", "प्यार")):
        mood = "tender, heartwarming, hopeful and deeply moved with warm smiling emotion"
    elif any(k in low for k in ("रिस्क", "प्रोफेशनल", "देर से", "दस हज़ार", "ठंडे लहजे")):
        mood = "cold, serious, grounded and quietly stinging"
    else:
        mood = base_style or "deeply emotional, natural storyteller speaking from the heart with real warmth and pauses"

    role_hint = {
        "rohan": "young earnest Indian male voice",
        "aarav": "young earnest Indian male voice",
        "maa": "loving gentle Indian mother voice",
        "vikram": "confident slightly distant young friend voice",
        "doctor": "calm serious empathetic male voice",
        "older_man": "deep wise kind elder male voice",
        "papa": "deep warm paternal male voice",
        "guard": "firm grounded male voice",
    }.get(speaker_key, "expressive cinematic narrator voice")

    return f"{role_hint}, natural {lang_label}, {mood}"


def parse_scene_dialogue(
    scene: dict[str, Any],
    scene_index: int,
    language: str,
    cfg: dict[str, Any],
    registry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Split a scene into ordered dialogue/narration lines with locked character voices & emotional styles."""
    base_style = str(scene.get("emotion_style") or cfg.get("tts", {}).get("gemini_style", ""))

    # 1. Explicit structured dialogue array if present on future episodes
    if isinstance(scene.get("dialogue"), list) and scene["dialogue"]:
        lines: list[dict[str, Any]] = []
        for l_idx, entry in enumerate(scene["dialogue"]):
            raw_txt = str(entry.get("text") or entry.get("line") or "").strip()
            if not raw_txt:
                continue
            sp_raw = str(entry.get("speaker") or entry.get("character") or "narrator")
            sp_key, voice_id = resolve_character_voice(sp_raw, cfg, registry)
            display_txt = strip_inline_tags(raw_txt)
            tts_txt = _inject_vocal_cues(raw_txt, is_dialogue=(sp_key != "narrator"))
            style = infer_emotion_style(display_txt, str(entry.get("style") or base_style), language, sp_key)
            lines.append({
                "scene_index": scene_index,
                "line_index": l_idx,
                "speaker": sp_key,
                "voice": voice_id,
                "display_text": display_txt,
                "tts_text": tts_txt,
                "style": style,
            })
        if lines:
            return lines

    # 2. Explicit [SPEAKER]: prefix or [FEMALE] tag
    raw_narration = str(scene.get("narration") or "").strip()
    raw_tts = str(scene.get("tts_text") or raw_narration).strip()

    if FEMALE_TAG_RE.search(raw_narration) or FEMALE_TAG_RE.search(raw_tts):
        sp_key, voice_id = resolve_character_voice("female_lead", cfg, registry)
        disp = strip_inline_tags(raw_narration)
        return [{
            "scene_index": scene_index,
            "line_index": 0,
            "speaker": sp_key,
            "voice": voice_id,
            "display_text": disp,
            "tts_text": _inject_vocal_cues(raw_tts, is_dialogue=True),
            "style": infer_emotion_style(disp, base_style, language, sp_key),
        }]

    m_exp = EXPLICIT_SPEAKER_RE.match(raw_narration)
    if m_exp:
        sp_key, voice_id = resolve_character_voice(m_exp.group(1), cfg, registry)
        disp = strip_inline_tags(m_exp.group(2))
        tts_body = strip_inline_tags(raw_tts) if "<" not in raw_tts else EXPLICIT_SPEAKER_RE.sub(r"\2", raw_tts).strip()
        return [{
            "scene_index": scene_index,
            "line_index": 0,
            "speaker": sp_key,
            "voice": voice_id,
            "display_text": disp,
            "tts_text": _inject_vocal_cues(tts_body, is_dialogue=(sp_key != "narrator")),
            "style": infer_emotion_style(disp, base_style, language, sp_key),
        }]

    # 3. Auto-detect embedded attributed character dialogue inside existing untouched Hindi/Marathi scenes
    #    Matches patterns like: "...ने कहा — <dialogue>।" or "...बोले — <dialogue>!"
    attrib_re = re.compile(
        r"^(.*?(?:कहा|बोले|बोली|बोलीं|बोला|पूछा|म्हणाला|म्हणाली|म्हणाले)\s*(?:—|–|:))\s*(.+)$",
        re.DOTALL,
    )
    m_attr = attrib_re.match(raw_narration)
    if m_attr:
        intro_part = m_attr.group(1).strip()
        rest_part = m_attr.group(2).strip()
        detected_sp = _match_speaker_in_intro(intro_part, registry)
        if detected_sp and len(rest_part) >= 6:
            # Split trailing narration sentence only if rest clearly contains multiple sentences after dialogue
            sent_parts = re.split(r"(?<=[।?!])\s+", rest_part, maxsplit=1)
            spoken_quote = sent_parts[0].strip()
            outro_part = sent_parts[1].strip() if len(sent_parts) > 1 and any(
                w in sent_parts[1] for w in ("और फ़ोन", "और फोन", "लेकिन किसी", "उधर से", "पर रोहन", "पर माँ", "और फिर")
            ) else ""
            if not outro_part:
                spoken_quote = rest_part

            lines = []
            # Clean trailing dash/colon off intro for smooth speech
            intro_clean = re.sub(r"\s*[—–:]\s*$", "", intro_part).strip()
            narr_k, narr_v = resolve_character_voice("narrator", cfg, registry)
            sp_k, sp_v = resolve_character_voice(detected_sp, cfg, registry)

            lines.append({
                "scene_index": scene_index,
                "line_index": 0,
                "speaker": narr_k,
                "voice": narr_v,
                "display_text": strip_inline_tags(intro_clean),
                "tts_text": _inject_vocal_cues(intro_clean, is_dialogue=False),
                "style": infer_emotion_style(intro_clean, base_style, language, narr_k),
            })
            lines.append({
                "scene_index": scene_index,
                "line_index": 1,
                "speaker": sp_k,
                "voice": sp_v,
                "display_text": strip_inline_tags(spoken_quote),
                "tts_text": _inject_vocal_cues(spoken_quote, is_dialogue=True),
                "style": infer_emotion_style(spoken_quote, "", language, sp_k),
            })
            if outro_part:
                lines.append({
                    "scene_index": scene_index,
                    "line_index": 2,
                    "speaker": narr_k,
                    "voice": narr_v,
                    "display_text": strip_inline_tags(outro_part),
                    "tts_text": _inject_vocal_cues(outro_part, is_dialogue=False),
                    "style": infer_emotion_style(outro_part, base_style, language, narr_k),
                })
            return lines

    # 4. Default: Narrator line (Puck)
    narr_k, narr_v = resolve_character_voice("narrator", cfg, registry)
    disp = strip_inline_tags(raw_narration)
    return [{
        "scene_index": scene_index,
        "line_index": 0,
        "speaker": narr_k,
        "voice": narr_v,
        "display_text": disp,
        "tts_text": _inject_vocal_cues(raw_tts, is_dialogue=False),
        "style": infer_emotion_style(disp, base_style, language, narr_k),
    }]


def _call_with_timeout(fn, timeout_sec: float):
    """Run SDK call inside a daemon thread so a hung HTTP socket never blocks Python exit."""
    result_box: dict[str, Any] = {}
    err_box: dict[str, BaseException] = {}

    def _runner():
        try:
            result_box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            err_box["exc"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout_sec)
    if t.is_alive():
        raise TimeoutError(f"Gemini TTS call timed out after {timeout_sec:.0f}s")
    if "exc" in err_box:
        raise err_box["exc"]
    return result_box.get("value")


def _detect_silence_midpoints(wav_path: Path, noise_db: str = "-35dB", min_dur: float = 0.25) -> list[tuple[float, float]]:
    proc = subprocess.run(
        ["ffmpeg", "-i", str(wav_path), "-af", f"silencedetect=noise={noise_db}:d={min_dur}", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", proc.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", proc.stderr)]
    return [((st + en) / 2.0, en - st) for st, en in zip(starts, ends) if en > st]


def _slice_wav_24k_by_texts(master_wav: Path, clean_texts: list[str], out_wavs: list[Path]) -> list[float]:
    """Slice a single-voice multi-line 24 kHz WAV into individual 24 kHz line WAVs snapped to silence valleys."""
    total_dur = get_audio_duration(master_wav)
    n = len(clean_texts)
    if n == 1:
        _write_wav_24k_mono(master_wav, out_wavs[0])
        return [get_audio_duration(out_wavs[0])]

    weights = [max(4.0, float(len(t))) for t in clean_texts]
    total_w = sum(weights)
    expected: list[float] = []
    acc = 0.0
    for w in weights[:-1]:
        acc += total_dur * (w / total_w)
        expected.append(acc)

    mids = _detect_silence_midpoints(master_wav, noise_db="-34dB", min_dur=0.22)
    cuts = [0.0]
    prev_cut = 0.0
    for i, exp_t in enumerate(expected):
        window = max(2.2, total_dur / n * 0.45)
        candidates = [
            (m, d)
            for (m, d) in mids
            if (prev_cut + 0.7) < m < (total_dur - 0.7 * (n - 1 - i)) and abs(m - exp_t) <= window
        ]
        if candidates:
            best_m = max(candidates, key=lambda md: md[1] * 2.5 - abs(md[0] - exp_t) * 0.35)[0]
        else:
            best_m = max(prev_cut + 0.7, min(total_dur - 0.7 * (n - 1 - i), exp_t))
        cuts.append(best_m)
        prev_cut = best_m
    cuts.append(total_dur)

    durs: list[float] = []
    for i, out_w in enumerate(out_wavs):
        st = cuts[i]
        seg_dur = max(0.5, cuts[i + 1] - st)
        out_w.parent.mkdir(parents=True, exist_ok=True)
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
                "afade=t=in:st=0:d=0.03",
                "-ar",
                str(SAMPLE_RATE_24K),
                "-ac",
                "1",
                "-sample_fmt",
                "s16",
                str(out_w),
            ],
            check=True,
        )
        durs.append(get_audio_duration(out_w))
    return durs


def _synthesize_group_via_sdk(
    client: genai.Client,
    lines: list[dict[str, Any]],
    voice: str,
    model_candidates: list[str],
    out_wav: Path,
    timeout_sec: float = 110.0,
) -> tuple[bytes, str]:
    """Call google-genai SDK (gemini-3.8-flash-tts primary) with automatic model rotation on 429."""
    content_items: list[dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        spoken = ln["tts_text"].strip()
        if idx < len(lines) - 1:
            spoken = f"{spoken} ... <short pause> <short pause>"
        content_items.append({
            "type": "text",
            "text": spoken,
            "annotations": [{
                "type": "speech_metadata",
                "style": ln["style"],
            }],
        })

    last_err: Exception | None = None
    for cand in model_candidates:
        try:
            if cand.startswith("gemini-3.8"):
                def _run_interaction():
                    return client.interactions.create(
                        model=cand,
                        input=[{"type": "user_input", "content": content_items}],
                        response_format={"type": "audio"},
                        generation_config={"speech_config": [{"voice": voice}]},
                    )

                interaction = _call_with_timeout(_run_interaction, timeout_sec=timeout_sec)
                raw_data = getattr(getattr(interaction, "output_audio", None), "data", None)
                if raw_data:
                    raw_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
                    return _ensure_wav_24k_mono(raw_bytes), cand
                raise RuntimeError(f"Empty audio from {cand}")
            else:
                # Fallback legacy generateContent via google-genai SDK for separate preview quota pool
                joined = "\n\n... \n\n".join(ln["display_text"] for ln in lines)
                style_hint = lines[0]["style"]
                prompt = (
                    f"Speak with this emotional delivery: {style_hint}. "
                    "Add natural pauses between blank lines. Speak ONLY these lines:\n\n"
                    f"{joined}"
                )

                def _run_legacy():
                    return client.models.generate_content(
                        model=cand,
                        contents=prompt,
                        config={
                            "response_modalities": ["AUDIO"],
                            "speech_config": {
                                "voice_config": {"prebuilt_voice_config": {"voice_name": voice}}
                            },
                        },
                    )

                resp = _call_with_timeout(_run_legacy, timeout_sec=timeout_sec)
                for c in (getattr(resp, "candidates", None) or []):
                    content = getattr(c, "content", None)
                    for part in (getattr(content, "parts", None) or []):
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            data = inline.data
                            raw_bytes = base64.b64decode(data) if isinstance(data, str) else bytes(data)
                            return _ensure_wav_24k_mono(raw_bytes), cand
                raise RuntimeError(f"Empty audio from {cand}")
        except Exception as exc:
            last_err = exc
            msg = str(exc)
            print(f"[tts] Gemini SDK ({cand}/{voice}) skipped: {msg[:180]}", flush=True)
            if "429" not in msg and "quota" not in msg.lower():
                time.sleep(2.5)
    raise RuntimeError(
        f"All Gemini TTS models failed for voice={voice} ({out_wav.name}). "
        f"Verify GEMINI_API_KEY and quota. Last error: {last_err}"
    )


def synthesize_episode_dialogue(
    scenes: list[dict[str, Any]],
    cfg: dict[str, Any],
    work_dir: Path,
    language_hint: str = "hi",
) -> dict[str, Any]:
    """Synthesize every scene's dialogue lines as 24 kHz mono WAVs using locked character voices.

    Groups lines by voice ID (1 SDK call per unique voice in the episode) to stay within
    Free Tier daily limits while giving every character their own distinct emotional voice.
    Set GEMINI_TTS_PER_LINE=true (or tts.per_line_mode=true) to call the SDK once per line.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. edge-tts and gTTS have been removed; set GEMINI_API_KEY for gemini-3.8-flash-tts."
        )

    registry = load_characters_registry()
    tts_cfg = cfg.get("tts", {})
    primary_model = os.getenv("GEMINI_TTS_MODEL", "").strip() or str(tts_cfg.get("gemini_model", "gemini-3.8-flash-tts"))
    fallbacks = list(tts_cfg.get("gemini_fallback_models") or [
        "gemini-3.8-flash-lite-tts",
        "gemini-3.1-flash-tts-preview",
        "gemini-2.5-flash-preview-tts",
    ])
    model_candidates: list[str] = []
    for m in [primary_model, *fallbacks]:
        if m and m not in model_candidates:
            model_candidates.append(m)

    max_gap_sec = float(tts_cfg.get("gemini_max_gap_sec", 0.55))
    per_line_mode = (
        os.getenv("GEMINI_TTS_PER_LINE", "").strip().lower() in {"true", "1", "yes"}
        or bool(tts_cfg.get("per_line_mode", False))
    )

    all_text = " ".join(str(s.get("narration", "")) for s in scenes)
    detected_lang = detect_script_language(all_text, hint=language_hint)
    print(f"[tts] Detected language: {detected_lang} ({_lang_name(detected_lang)}) | Model: {primary_model}", flush=True)

    # 1. Parse all scenes into structured dialogue lines
    scene_lines: list[list[dict[str, Any]]] = []
    flat_lines: list[dict[str, Any]] = []
    for s_idx, scene in enumerate(scenes):
        parsed = parse_scene_dialogue(scene, s_idx, detected_lang, cfg, registry)
        for ln in parsed:
            wav_path = work_dir / f"scene_{s_idx:02d}_line_{ln['line_index']:02d}_{ln['speaker']}.wav"
            ln["wav_path"] = wav_path
            flat_lines.append(ln)
        scene_lines.append(parsed)

    unique_voices = sorted({ln["voice"] for ln in flat_lines})
    print(
        f"[tts] Dialogue plan: {len(flat_lines)} lines across {len(scenes)} scenes | Voices: "
        + ", ".join(f"{ln['speaker']}={ln['voice']}" for ln in {x["speaker"]: x for x in flat_lines}.values()),
        flush=True,
    )

    # 2. Initialize google-genai SDK client (v1beta required for Gemini 3.8 TTS interactions)
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 110_000})

    models_used: set[str] = set()
    if per_line_mode:
        for ln in flat_lines:
            tmp_raw = ln["wav_path"].with_suffix(".raw.wav")
            wav_bytes, used_m = _synthesize_group_via_sdk(
                client, [ln], ln["voice"], model_candidates, ln["wav_path"], timeout_sec=60.0
            )
            models_used.add(used_m)
            tmp_raw.write_bytes(wav_bytes)
            try:
                _write_wav_24k_mono(tmp_raw, ln["wav_path"], max_gap_sec=max_gap_sec)
            finally:
                if tmp_raw.exists():
                    tmp_raw.unlink()
            ln["duration"] = get_audio_duration(ln["wav_path"])
            ln["words"] = _estimate_word_timings(ln["display_text"], ln["duration"])
            print(f"[tts] Line ({used_m}/{ln['speaker']}={ln['voice']}) -> {ln['duration']:.3f}s", flush=True)
            time.sleep(2.5)
    else:
        # Group by voice ID so every character keeps 100% consistent voice in 1 SDK call per character
        groups: dict[str, list[dict[str, Any]]] = {}
        for ln in flat_lines:
            groups.setdefault(ln["voice"], []).append(ln)

        for voice_id, g_lines in groups.items():
            group_master = work_dir / f"voice_group_{voice_id}.wav"
            wav_bytes, used_m = _synthesize_group_via_sdk(
                client, g_lines, voice_id, model_candidates, group_master, timeout_sec=120.0
            )
            models_used.add(used_m)
            group_master.write_bytes(wav_bytes)
            out_wavs = [ln["wav_path"] for ln in g_lines]
            clean_texts = [ln["display_text"] for ln in g_lines]
            durs = _slice_wav_24k_mono_group(group_master, clean_texts, out_wavs, max_gap_sec)
            for ln, d in zip(g_lines, durs):
                ln["duration"] = d
                ln["words"] = _estimate_word_timings(ln["display_text"], d)
            print(
                f"[tts] Voice group {voice_id} ({used_m}): {len(g_lines)} lines -> total {sum(durs):.2f}s (24 kHz WAV)",
                flush=True,
            )
            if len(groups) > 1 and voice_id != unique_voices[-1]:
                time.sleep(3.0)

    return {
        "language": detected_lang,
        "provider": "gemini_tts",
        "models_used": sorted(models_used),
        "scene_lines": scene_lines,
        "flat_lines": flat_lines,
        "used_voices": unique_voices,
    }


def _slice_wav_24k_mono_group(
    master_wav: Path,
    clean_texts: list[str],
    out_wavs: list[Path],
    max_gap_sec: float = 0.55,
) -> list[float]:
    if len(clean_texts) == 1:
        _write_wav_24k_mono(master_wav, out_wavs[0], max_gap_sec=max_gap_sec)
        return [get_audio_duration(out_wavs[0])]
    return _slice_wav_24k_by_texts(master_wav, clean_texts, out_wavs)


def save_timings(timings: list[dict[str, Any]], out_path: Path) -> None:
    out_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
