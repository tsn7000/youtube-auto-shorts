"""Generate Hormozi-style viral ASS subtitles with Devanagari/Latin support."""
from __future__ import annotations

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


def _ass_escape(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _chunk_words(words: list[dict[str, Any]], max_words: int = 3, max_chars: int = 20) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for w in words:
        t = str(w["text"]).strip()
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
        # Break chunks naturally on punctuation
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
) -> Path:
    """Write an ASS subtitle file formatted for FFmpeg libass + HarfBuzz shaping."""
    font_name = "Noto Sans Devanagari" if language in {"hi", "mr"} else "Noto Sans"
    font_size = 88 if language in {"hi", "mr"} else 92

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_name},{font_size},&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,10,4,2,72,72,440,1
Style: Badge,Noto Sans,42,&H00000000,&H00000000,&H0000D7FF,&H0000D7FF,-1,0,0,0,100,100,2,0,3,16,0,7,64,64,130,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = [header]

    if part_badge:
        badge_text = _ass_escape(part_badge.upper())
        lines.append(
            f"Dialogue: 2,0:00:00.05,0:00:03.60,Badge,,0,0,0,,{{\\fad(120,350)}}  {badge_text}  \n"
        )

    chunks = _chunk_words(word_events, max_words=3, max_chars=22)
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
                    # Exact #FFD700 yellow (ASS BGR: &H0000D7FF&) + subtle pop-in scale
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
