"""Viral 1080x1920 ASS subtitle generator with optional WhisperX / faster-whisper hook.

Formatting rules:
- Max 2–4 bold words per line, lower-third centered.
- Active spoken word highlighted in YELLOW (#FFD700 -> ASS BGR &H0000D7FF&) with pop-in scale.
- Crisp black outline & subtle shadow for readability over any 3D/anime scene.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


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


def _esc(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _try_whisper_words(audio_path: Path, language: str = "hi") -> list[dict[str, Any]] | None:
    """Optional word-level timestamp alignment via faster-whisper / m-bain/whisperX."""
    if os.getenv("USE_WHISPERX", "false").lower() not in {"true", "1", "yes"}:
        return None
    try:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel("small", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(audio_path), language=language, word_timestamps=True)
        out: list[dict[str, Any]] = []
        for seg in segments:
            for w in seg.words or []:
                out.append({"text": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)})
        return out or None
    except Exception as exc:
        print(f"[subs] WhisperX/faster-whisper skipped ({exc}); using TTS word timestamps.")
        return None


def _chunk_words(words: list[dict[str, Any]], max_words: int = 3) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for w in words:
        tok = str(w["text"]).strip()
        if not tok:
            continue
        cur.append(w)
        if len(cur) >= max_words or tok.endswith(("।", "!", "?", ".", ",")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def build_ass_subtitles(
    audio_manifest: list[dict[str, Any]],
    scene_starts: list[float],
    out_ass: Path,
    language: str = "hi",
    mixed_audio_path: Path | None = None,
) -> Path:
    all_words: list[dict[str, Any]] = []

    whisper_words = _try_whisper_words(mixed_audio_path, language=language) if mixed_audio_path else None
    if whisper_words:
        all_words = whisper_words
    else:
        for info, start_t in zip(audio_manifest, scene_starts):
            for w in info.get("words", []):
                all_words.append(
                    {
                        "text": w["text"],
                        "start": round(start_t + float(w["start"]), 3),
                        "end": round(start_t + float(w["end"]), 3),
                    }
                )

    font_name = "Noto Sans Devanagari" if language in {"hi", "mr"} else "Noto Sans"
    font_size = 88 if language in {"hi", "mr"} else 92

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_name},{font_size},&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,10,4,2,72,72,430,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    chunks = _chunk_words(all_words, max_words=3)
    for ci, chunk in enumerate(chunks):
        next_start = float(chunks[ci + 1][0]["start"]) if ci + 1 < len(chunks) and chunks[ci + 1] else None
        for ai, active in enumerate(chunk):
            st = float(active["start"])
            if ai + 1 < len(chunk):
                en = max(st + 0.06, float(chunk[ai + 1]["start"]))
            else:
                en = max(st + 0.10, float(active["end"]) + 0.06)
                if next_start is not None:
                    en = min(en, max(st + 0.04, next_start - 0.01))
            parts: list[str] = []
            for j, w in enumerate(chunk):
                clean = _esc(str(w["text"]))
                if j == ai:
                    parts.append(f"{{\\c&H0000D7FF&\\fscx116\\fscy116\\t(0,95,\\fscx100\\fscy100)}}{clean}{{\\rCaption}}")
                else:
                    parts.append(clean)
            lines.append(f"Dialogue: 1,{_fmt_ass_time(st)},{_fmt_ass_time(en)},Caption,,0,0,0,,{' '.join(parts)}\n")

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass
