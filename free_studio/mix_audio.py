"""FFmpeg audio mixer implementing strict studio mixing levels:

- Primary Voiceover: 0 dB (loudnorm, 100% clarity)
- Background Music (BGM): -20 dB (0.10 linear = 10% volume, gently ducked)
- Sound Effects (SFX): -15 dB to -20 dB (0.16 linear) at exact scene timestamps
Output: 44.1 kHz stereo WAV strictly matched to total narration duration.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from generate_sfx_hook import resolve_bgm, resolve_sfx


def mix_audio_tracks(
    audio_manifest: list[dict[str, Any]],
    scenes: list[dict[str, Any]],
    mood: str,
    out_wav: Path,
    work_dir: Path,
    bgm_db_linear: float = 0.10,   # -20 dB
    sfx_db_linear: float = 0.17,   # ~ -15.4 dB
) -> tuple[Path, list[float], float]:
    """Mix all narration clips, BGM (-20dB), and scene SFX (-15dB) into mixed_audio.wav."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    scene_starts: list[float] = []
    cursor = 0.0
    for info in audio_manifest:
        scene_starts.append(cursor)
        cursor += float(info["audio_duration"])
    total_dur = cursor

    inputs: list[str] = []
    filters: list[str] = []
    vo_labels: list[str] = []
    idx = 0

    for i, (info, start_t) in enumerate(zip(audio_manifest, scene_starts)):
        inputs.extend(["-i", info["audio_path"]])
        delay_ms = max(0, int(round(start_t * 1000)))
        lbl = f"[vo{i}]"
        filters.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=1.0{lbl}")
        vo_labels.append(lbl)
        idx += 1

    # Primary voiceover normalized to 0 dB target clarity (44.1 kHz stereo)
    filters.append(
        f"{''.join(vo_labels)}amix=inputs={len(vo_labels)}:duration=longest:dropout_transition=0:normalize=0,"
        f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},"
        "loudnorm=I=-14:TP=-1.5:LRA=11,"
        "aformat=sample_rates=44100:channel_layouts=stereo[vo_norm]"
    )
    mix_inputs = ["[vo_norm]"]

    bgm_path = resolve_bgm(mood, work_dir)
    if bgm_path:
        inputs.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        bgm_idx = idx
        idx += 1
        fade_out_start = max(0.0, total_dur - 1.2)
        filters.append(
            f"[{bgm_idx}:a]atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS,"
            f"volume={bgm_db_linear:.3f},"
            f"afade=t=in:st=0:d=0.5,afade=t=out:st={fade_out_start:.4f}:d=1.2[bgm_raw]"
        )
        filters.append("[vo_norm]asplit=2[vo_main][vo_sc]")
        filters.append("[bgm_raw][vo_sc]sidechaincompress=threshold=0.03:ratio=4:attack=40:release=360[bgm_duck]")
        mix_inputs = ["[vo_main]", "[bgm_duck]"]

    for i, (scene, start_t) in enumerate(zip(scenes, scene_starts)):
        sfx_tag = str(scene.get("sfx_tag", "none"))
        sfx_path = resolve_sfx(sfx_tag, work_dir)
        if not sfx_path:
            continue
        inputs.extend(["-i", str(sfx_path)])
        s_idx = idx
        idx += 1
        delay_ms = max(0, int(round(start_t * 1000)))
        vol = sfx_db_linear * (0.72 if sfx_tag == "rain" else 1.0)
        lbl = f"[sfx{i}]"
        filters.append(f"[{s_idx}:a]adelay={delay_ms}|{delay_ms},volume={vol:.3f}{lbl}")
        mix_inputs.append(lbl)

    filters.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95[aout]"
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[aout]",
            "-t", f"{total_dur:.4f}",
            "-ar", "44100",
            "-ac", "2",
            str(out_wav),
        ],
        check=True,
    )
    return out_wav, scene_starts, total_dur
