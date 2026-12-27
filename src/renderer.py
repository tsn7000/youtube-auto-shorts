"""High-retention cinematic Short renderer using dynamic multi-cut camera choreography + FFmpeg."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import BGM_DIR, SFX_DIR


def _ease_in_out(p: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, p)))


def _ease_out_quart(p: float) -> float:
    t = max(0.0, min(1.0, p))
    return 1.0 - (1.0 - t) ** 4


def _build_vignette(width: int, height: int, strength: float = 0.42) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = x * x * 1.15 + y * y * 0.92
    mask = 1.0 - np.clip((r2 - 0.34) / 1.24, 0.0, 1.0) * strength
    return mask[:, :, None]


def _prepare_particles(seed: int, count: int = 34) -> list[dict[str, float]]:
    """Two-layer 3D parallax particles: distant fine sparks + foreground soft bokeh."""
    rng = np.random.default_rng(seed)
    particles: list[dict[str, float]] = []
    for i in range(count):
        is_foreground = i >= count - 8
        particles.append(
            {
                "x0": float(rng.uniform(0.0, 1.0)),
                "y0": float(rng.uniform(0.0, 1.0)),
                "vx": float(rng.uniform(-0.06, 0.06) if is_foreground else rng.uniform(-0.025, 0.025)),
                "vy": float(rng.uniform(-0.14, -0.06) if is_foreground else rng.uniform(-0.075, -0.025)),
                "radius": float(rng.uniform(8.0, 15.0) if is_foreground else rng.uniform(2.0, 5.2)),
                "alpha": float(rng.uniform(0.07, 0.14) if is_foreground else rng.uniform(0.20, 0.46)),
                "phase": float(rng.uniform(0.0, 2 * math.pi)),
                "warm": 1.0 if rng.random() > 0.25 else 0.0,
            }
        )
    return particles


def _plan_shots(duration: float, motion: str) -> list[tuple[float, float, str]]:
    """Automatically turn long scenes (>4.8s) into punchy multi-cut cinematic camera shots."""
    if duration <= 4.8:
        return [(0.0, duration, motion)]

    # Keep every visual cut crisp (~3.2–4.8s) like pro viral YouTube Shorts editing
    if duration <= 9.2:
        mid = duration * 0.50
        return [
            (0.0, mid, motion),
            (mid, duration, "closeup_push" if motion != "zoom_in_fast" else "pan_closeup_right"),
        ]

    t1 = duration * 0.34
    t2 = duration * 0.68
    return [
        (0.0, t1, motion),
        (t1, t2, "closeup_push"),
        (t2, duration, "dramatic_pullback"),
    ]


def _camera_box(
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    shot_type: str,
    p: float,
    t_sec: float,
    shot_t: float,
    shake_intro: bool,
) -> tuple[float, float, float, float]:
    """Compute floating-point crop box with speed-ramps and organic cinema-rig breathing."""
    # Organic handheld breathing drift (eliminates robotic linear slides)
    drift_x = math.sin(t_sec * 1.15) * 0.0045 + math.sin(t_sec * 2.3) * 0.0018
    drift_y = math.cos(t_sec * 0.92) * 0.0040 + math.cos(t_sec * 1.9) * 0.0015

    if shot_type == "zoom_in_fast":
        scale = 1.02 + 0.22 * _ease_out_quart(p)
        cx_off, cy_off = 0.0, -0.025 * p
    elif shot_type == "zoom_in_slow":
        scale = 1.02 + 0.14 * _ease_in_out(p)
        cx_off, cy_off = 0.0, -0.015 * p
    elif shot_type == "zoom_out":
        scale = 1.24 - 0.21 * _ease_in_out(p)
        cx_off, cy_off = 0.0, -0.02 * (1.0 - p)
    elif shot_type == "pan_left":
        scale = 1.18
        cx_off = 0.06 - 0.12 * _ease_in_out(p)
        cy_off = -0.01
    elif shot_type == "pan_right":
        scale = 1.18
        cx_off = -0.06 + 0.12 * _ease_in_out(p)
        cy_off = -0.01
    elif shot_type == "closeup_push":
        # Tight expressive face/upper-body cut (creates real multi-camera edit feel!)
        scale = 1.26 + 0.14 * _ease_out_quart(p)
        cx_off = 0.012 * math.sin(p * math.pi)
        cy_off = -0.065 - 0.02 * p
    elif shot_type == "pan_closeup_right":
        scale = 1.30
        cx_off = -0.055 + 0.11 * _ease_in_out(p)
        cy_off = -0.06
    elif shot_type == "dramatic_pullback":
        scale = 1.34 - 0.28 * _ease_in_out(p)
        cx_off = 0.02 * (1.0 - p)
        cy_off = -0.05 * (1.0 - p)
    else:  # diag_zoom
        scale = 1.06 + 0.18 * _ease_in_out(p)
        cx_off = -0.04 + 0.08 * p
        cy_off = 0.025 - 0.06 * p

    cx_off += drift_x
    cy_off += drift_y

    # Punchy micro camera shake on hook / shot impacts
    if shake_intro and t_sec < 0.38:
        decay = (1.0 - t_sec / 0.38) ** 2
        cx_off += math.sin(t_sec * 62.0) * 0.011 * decay
        cy_off += math.cos(t_sec * 77.0) * 0.008 * decay
    elif shot_t < 0.20:
        decay = (1.0 - shot_t / 0.20) ** 2
        cx_off += math.sin(shot_t * 54.0) * 0.004 * decay

    target_ratio = out_w / out_h
    box_h = min(src_h, src_h / scale)
    box_w = box_h * target_ratio
    if box_w > src_w:
        box_w = src_w / scale
        box_h = box_w / target_ratio

    cx = src_w * (0.5 + cx_off)
    cy = src_h * (0.5 + cy_off)
    left = max(0.0, min(src_w - box_w, cx - box_w / 2.0))
    top = max(0.0, min(src_h - box_h, cy - box_h / 2.0))
    return (left, top, left + box_w, top + box_h)


def render_scene_clip(
    image_path: Path,
    duration: float,
    out_path: Path,
    motion: str,
    sfx: str,
    scene_index: int,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crf: int = 20,
    preset: str = "veryfast",
    enable_particles: bool = True,
    enable_vignette: bool = True,
) -> Path:
    """Stream multi-cut cinematic motion frames with parallax bokeh & lighting breath to FFmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Larger oversample (1.4x) keeps tight close-up cuts tack-sharp!
    oversample_w, oversample_h = int(width * 1.4), int(height * 1.4)
    base_img = Image.open(image_path).convert("RGB").resize(
        (oversample_w, oversample_h), Image.Resampling.LANCZOS
    )

    n_frames = max(int(round(duration * fps)), fps // 2)
    vignette = _build_vignette(width, height, strength=0.38) if enable_vignette else None
    particles = _prepare_particles(seed=42 + scene_index * 17) if enable_particles else []
    shake_intro = sfx == "boom" or scene_index == 0
    shots = _plan_shots(duration, motion)

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f_idx in range(n_frames):
            t_sec = f_idx / fps
            # Pick active camera shot inside this scene
            active_shot = shots[-1]
            for s in shots:
                if s[0] <= t_sec <= s[1]:
                    active_shot = s
                    break
            s_start, s_end, s_type = active_shot
            shot_t = max(0.0, t_sec - s_start)
            shot_p = shot_t / max(s_end - s_start, 0.01)

            box = _camera_box(
                oversample_w, oversample_h, width, height, s_type, shot_p, t_sec, shot_t, shake_intro
            )
            frame = base_img.transform(
                (width, height),
                Image.Transform.EXTENT,
                box,
                resample=Image.Resampling.BILINEAR,
            )

            # Two-layer parallax glowing dust / bokeh orbs
            if particles:
                p_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                draw = ImageDraw.Draw(p_layer)
                for pt in particles:
                    px = ((pt["x0"] + pt["vx"] * t_sec + 0.014 * math.sin(t_sec * 1.4 + pt["phase"])) % 1.0) * width
                    py = ((pt["y0"] + pt["vy"] * t_sec) % 1.0) * height
                    twinkle = 0.62 + 0.38 * math.sin(t_sec * 3.1 + pt["phase"])
                    r = pt["radius"]
                    alpha = int(255 * pt["alpha"] * twinkle)
                    color = (255, 228, 175, alpha) if pt["warm"] > 0.5 else (180, 225, 255, alpha)
                    draw.ellipse((px - r, py - r, px + r, py + r), fill=color)
                frame = Image.alpha_composite(frame.convert("RGBA"), p_layer).convert("RGB")

            arr = np.asarray(frame, dtype=np.float32)

            # Subtle living cinematic light-breath pulse (makes scenes feel alive!)
            light_breath = 1.0 + 0.032 * math.sin(t_sec * 2.1 + scene_index)
            arr *= light_breath

            if vignette is not None:
                arr *= vignette

            # Snappy flash hit on scene start AND subtle punch flash on internal camera cuts
            if t_sec < 0.14:
                flash_amt = (1.0 - t_sec / 0.14) ** 2 * (0.30 if shake_intro else 0.14)
                arr = arr * (1.0 - flash_amt) + 255.0 * flash_amt
            elif shot_t < 0.10 and s_start > 0.0:
                flash_amt = (1.0 - shot_t / 0.10) ** 2 * 0.12
                arr = arr * (1.0 - flash_amt) + 255.0 * flash_amt

            proc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg scene encoding failed with exit code {ret}")

    return out_path


def _concat_with_xfade(
    clips: list[Path],
    clip_durations: list[float],
    out_video: Path,
    crossfade: float = 0.25,
    crf: int = 20,
    preset: str = "veryfast",
) -> None:
    if len(clips) == 1:
        out_video.write_bytes(clips[0].read_bytes())
        return

    inputs: list[str] = []
    for c in clips:
        inputs.extend(["-i", str(c)])

    filters: list[str] = []
    prev_label = "[0:v]"
    offset = 0.0
    transitions = ("fade", "smoothleft", "fadeblack", "smoothright", "circleopen")
    for i in range(1, len(clips)):
        d_prev = clip_durations[i - 1]
        xf = min(crossfade, d_prev * 0.28, clip_durations[i] * 0.28)
        offset += d_prev - xf
        out_label = f"[v{i}]" if i < len(clips) - 1 else "[vout]"
        transition = transitions[(i - 1) % len(transitions)]
        filters.append(
            f"{prev_label}[{i}:v]xfade=transition={transition}:duration={xf:.3f}:offset={offset:.3f}{out_label}"
        )
        prev_label = out_label

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        *inputs,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[vout]",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        str(out_video),
    ]
    subprocess.run(cmd, check=True)


def _escape_ass_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def assemble_final_short(
    scene_clips: list[Path],
    clip_durations: list[float],
    voice_files: list[Path],
    scene_start_times: list[float],
    scene_sfx: list[str],
    mood: str,
    ass_path: Path,
    out_video: Path,
    thumbnail_source: Path,
    thumbnail_out: Path,
    cfg: dict[str, Any],
    work_dir: Path,
) -> Path:
    """Concatenate scenes, mix ducked BGM + synced SFX + voiceover, and burn ASS captions."""
    v_cfg = cfg["video"]
    crossfade = float(v_cfg.get("crossfade_seconds", 0.25))
    crf = int(v_cfg.get("crf", 20))
    preset = str(v_cfg.get("preset", "veryfast"))
    bgm_vol = float(v_cfg.get("bgm_volume", 0.14))
    sfx_vol = float(v_cfg.get("sfx_volume", 0.42))

    merged_video = work_dir / "merged_silent.mp4"
    _concat_with_xfade(scene_clips, clip_durations, merged_video, crossfade=crossfade, crf=crf, preset=preset)

    total_dur = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(merged_video),
            ],
            text=True,
        ).strip()
    )

    audio_inputs: list[str] = []
    filter_parts: list[str] = []
    voice_labels: list[str] = []
    input_idx = 0

    for idx, (vf, start_t) in enumerate(zip(voice_files, scene_start_times)):
        audio_inputs.extend(["-i", str(vf)])
        delay_ms = max(0, int(round(start_t * 1000)))
        lbl = f"[vo{idx}]"
        filter_parts.append(f"[{input_idx}:a]adelay={delay_ms}|{delay_ms},volume=1.0{lbl}")
        voice_labels.append(lbl)
        input_idx += 1

    vo_mix_expr = "".join(voice_labels)
    filter_parts.append(
        f"{vo_mix_expr}amix=inputs={len(voice_labels)}:duration=longest:dropout_transition=0:normalize=0,"
        f"apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f},"
        f"loudnorm=I=-14:TP=-1.5:LRA=11,"
        f"aformat=sample_rates=44100:channel_layouts=stereo[vo_norm]"
    )

    mix_labels = ["[vo_norm]"]

    bgm_file = BGM_DIR / f"{mood}.mp3"
    if not bgm_file.exists():
        bgm_file = BGM_DIR / "motivational.mp3"
    if bgm_file.exists():
        audio_inputs.extend(["-stream_loop", "-1", "-i", str(bgm_file)])
        bgm_idx = input_idx
        input_idx += 1
        fade_out_start = max(0.0, total_dur - 1.4)
        filter_parts.append(
            f"[{bgm_idx}:a]atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
            f"volume={bgm_vol:.3f},"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.3f}:d=1.4[bgm_raw]"
        )
        filter_parts.append("[vo_norm]asplit=2[vo_main][vo_sc]")
        filter_parts.append(
            "[bgm_raw][vo_sc]sidechaincompress=threshold=0.03:ratio=5:attack=40:release=380[bgm_duck]"
        )
        mix_labels = ["[vo_main]", "[bgm_duck]"]

    for idx, (sfx_name, start_t) in enumerate(zip(scene_sfx, scene_start_times)):
        if not sfx_name or sfx_name == "none":
            continue
        sfx_path = SFX_DIR / f"{sfx_name}.mp3"
        if not sfx_path.exists():
            continue
        audio_inputs.extend(["-i", str(sfx_path)])
        s_idx = input_idx
        input_idx += 1
        offset_sec = max(0.0, start_t - (0.12 if sfx_name == "whoosh" else 0.0))
        delay_ms = int(round(offset_sec * 1000))
        vol = sfx_vol * (1.15 if sfx_name == "boom" else 0.85)
        lbl = f"[sfx{idx}]"
        filter_parts.append(f"[{s_idx}:a]adelay={delay_ms}|{delay_ms},volume={vol:.3f}{lbl}")
        mix_labels.append(lbl)

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[aout]"
    )

    mixed_audio = work_dir / "final_audio.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            *audio_inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout]",
            "-t",
            f"{total_dur:.3f}",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(mixed_audio),
        ],
        check=True,
    )

    ass_escaped = _escape_ass_path(ass_path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(merged_video),
            "-i",
            str(mixed_audio),
            "-vf",
            f"ass='{ass_escaped}'",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_video),
        ],
        check=True,
    )

    thumb = Image.open(thumbnail_source).convert("RGB").resize((1080, 1920), Image.Resampling.LANCZOS)
    thumb.save(thumbnail_out, "JPEG", quality=92)
    return out_video
