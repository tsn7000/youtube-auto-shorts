"""Generate viral 9:16 ASS subtitles with optional m-bain/whisperX word-level alignment.

Formatting:
- Max 2–4 bold words per line, lower-third centered.
- Active spoken word highlighted in YELLOW (#FFD700 -> ASS BGR &H0000D7FF&) with pop-in scale.
- Crisp black stroke/outline and shadow for maximum mobile legibility.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

TAG_RE = re.compile(r"\[(?:FEMALE|[A-Za-z0-9_]+)\]\s*:?|<[^>]+>", re.IGNORECASE)


def _fmt_ass_time(seconds: float) -> str:
    s = max(0.0, seconds)
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = int(s % 60)
    cs = int(round((s - int(s)) * 100))
    if cs >= 100:
        secs += 1
        cs = 0
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    cleaned = TAG_RE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def align_words_whisperx(audio_path: Path, language: str = "hi") -> list[dict[str, Any]] | None:
    """Optional millisecond-accurate word alignment via m-bain/whisperX (enable with USE_WHISPERX=true)."""
    if os.getenv("USE_WHISPERX", "false").strip().lower() not in {"true", "1", "yes"}:
        return None
    if not audio_path.exists():
        return None
    try:
        import torch  # type: ignore
        import whisperx  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model_name = os.getenv("WHISPERX_MODEL", "small")
        print(f"[subs] Aligning word timestamps with WhisperX ({model_name} on {device})...")
        audio = whisperx.load_audio(str(audio_path))
        model = whisperx.load_model(model_name, device=device, compute_type=compute_type, language=language)
        result = model.transcribe(audio, batch_size=8 if device == "cuda" else 4, language=language)
        align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
        aligned = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)

        words: list[dict[str, Any]] = []
        for seg in aligned.get("segments", []):
            for w in seg.get("words", []):
                tok = str(w.get("word", "")).strip()
                if tok and w.get("start") is not None and w.get("end") is not None:
                    words.append({"text": tok, "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)})
        if words:
            print(f"[subs] WhisperX aligned {len(words)} words.")
            return words
    except Exception as exc:
        print(f"[subs] WhisperX unavailable ({exc}); using TTS word timings.")
    return None


def _chunk_words(words: list[dict[str, Any]], max_words: int = 3, max_chars: int = 22) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for w in words:
        t = _ass_escape(str(w["text"]))
        if not t:
            continue
        add_len = len(t) + (1 if cur else 0)
        if cur and (len(cur) >= max_words or cur_len + add_len > max_chars):
            chunks.append(cur)
            cur = [w]
            cur_len = len(t)
        else:
            cur.append(w)
            cur_len += add_len
        if t.endswith(("।", "!", "?", ".", ",", "—")):
            chunks.append(cur)
            cur = []
            cur_len = 0
    if cur:
        chunks.append(cur)
    return chunks


def generate_ass_subtitles(
    word_events: list[dict[str, Any]],
    out_path: Path,
    language: str = "hi",
    width: int = 1080,
    height: int = 1920,
    part_badge: str | None = None,
    master_audio_path: Path | None = None,
) -> Path:
    """Write a bold 9:16 ASS subtitle file (max 2–4 words/line, #FFD700 active highlight)."""
    aligned_words = align_words_whisperx(master_audio_path, language=language) if master_audio_path else None
    active_events = aligned_words if aligned_words else word_events

    is_vertical = height >= width
    scale = (height / 1920.0) if is_vertical else (height / 1080.0)
    font_name = "Noto Sans Devanagari" if language in {"hi", "mr"} else "Noto Sans"
    font_size = max(32, int(round((88 if language in {"hi", "mr"} else 92) * scale)))
    outline = max(3, int(round(10 * scale)))
    shadow = max(1, int(round(4 * scale)))
    margin_lr = max(36, int(round(72 * scale)))
    margin_v = max(70, int(round((440 if is_vertical else 110) * scale)))
    badge_font = max(18, int(round(42 * scale)))
    badge_outline = max(6, int(round(16 * scale)))
    badge_mlr = max(28, int(round(64 * scale)))
    badge_mv = max(36, int(round((130 if is_vertical else 48) * scale)))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_name},{font_size},&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1
Style: Badge,Noto Sans,{badge_font},&H00000000,&H00000000,&H0000D7FF,&H0000D7FF,-1,0,0,0,100,100,2,0,3,{badge_outline},0,7,{badge_mlr},{badge_mlr},{badge_mv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = [header]

    if part_badge:
        badge_text = _ass_escape(part_badge.upper())
        lines.append(
            f"Dialogue: 2,0:00:00.05,0:00:03.60,Badge,,0,0,0,,{{\\fad(120,350)}}  {badge_text}  \n"
        )

    chunks = _chunk_words(active_events, max_words=3, max_chars=22)
    for c_idx, chunk in enumerate(chunks):
        if not chunk:
            continue
        next_chunk_start = float(chunks[c_idx + 1][0]["start"]) if c_idx + 1 < len(chunks) and chunks[c_idx + 1] else None
        for active_idx, active_word in enumerate(chunk):
            start_t = float(active_word["start"])
            if active_idx + 1 < len(chunk):
                end_t = max(start_t + 0.06, float(chunk[active_idx + 1]["start"]))
            else:
                end_t = max(start_t + 0.10, float(active_word["end"]) + 0.06)
                if next_chunk_start is not None:
                    end_t = min(end_t, max(start_t + 0.04, next_chunk_start - 0.01))

            styled_parts: list[str] = []
            for j, w in enumerate(chunk):
                clean = _ass_escape(str(w["text"]))
                if j == active_idx:
                    styled_parts.append(
                        f"{{\\c&H0000D7FF&\\fscx116\\fscy116\\t(0,95,\\fscx100\\fscy100)}}{clean}{{\\rCaption}}"
                    )
                else:
                    styled_parts.append(clean)

            text_line = " ".join(styled_parts)
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(start_t)},{_fmt_ass_time(end_t)},Caption,,0,0,0,,{text_line}\n"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path
