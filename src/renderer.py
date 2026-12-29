"""High-retention cinematic Short renderer with rain/dust FX, multi-cut parallax, and keyword SFX."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import BGM_DIR, SFX_DIR

RAIN_KEYWORDS = ("heavy rain", "monsoon rain", "monsoon storm", "monsoon street", "rain street", "rainfall", "बारिश", "आँधी")
NOTIFY_KEYWORDS = ("email", "message", "notification", "phone", "ईमेल", "मैसेज", "फोन")
THUNDER_KEYWORDS = ("thunder", "lightning", "spark", "बिजली", "कड़की")


def detect_scene_keywords(narration: str, prompt: str) -> set[str]:
    blob = f"{narration} {prompt}".lower()
    tags: set[str] = set()
    if any(k in blob for k in RAIN_KEYWORDS):
        tags.add("rain")
    if any(k in blob for k in NOTIFY_KEYWORDS):
        tags.add("notification")
    if any(k in blob for k in THUNDER_KEYWORDS):
        tags.add("thunder")
    return tags


def _ease_in_out(p: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, p)))


def _ease_out_quart(p: float) -> float:
    t = max(0.0, min(1.0, p))
    return 1.0 - (1.0 - t) ** 4


def _build_vignette(width: int, height: int, strength: float = 0.40) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = x * x * 1.15 + y * y * 0.92
    mask = 1.0 - np.clip((r2 - 0.34) / 1.24, 0.0, 1.0) * strength
    return mask[:, :, None]


def _prepare_particles(seed: int, count: int = 34) -> list[dict[str, float]]:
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


def _prepare_raindrops(seed: int, count: int = 75) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed + 500)
    drops: list[dict[str, float]] = []
    for _ in range(count):
        drops.append(
            {
                "x0": float(rng.uniform(0.0, 1.0)),
                "y0": float(rng.uniform(0.0, 1.0)),
                "speed": float(rng.uniform(1.15, 2.25)),
                "length": float(rng.uniform(36.0, 88.0)),
                "alpha": float(rng.uniform(0.16, 0.42)),
            }
        )
    return drops


def _plan_shots(duration: float, motion: str) -> list[tuple[float, float, str]]:
    """Split long scenes (>4.8s) into punchy ~3.2–4.8s multi-cut cinematic shots."""
    if duration <= 4.8:
        return [(0.0, duration, motion)]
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
    elif shot_type == "tilt_up_reveal":
        scale = 1.24 - 0.08 * _ease_in_out(p)
        cx_off = -0.015 + 0.03 * _ease_in_out(p)
        cy_off = 0.085 - 0.145 * _ease_in_out(p)
    elif shot_type == "tilt_down_focus":
        scale = 1.14 + 0.18 * _ease_in_out(p)
        cx_off = 0.015 * math.sin(p * math.pi)
        cy_off = -0.075 + 0.065 * _ease_in_out(p)
    else:
        scale = 1.06 + 0.18 * _ease_in_out(p)
        cx_off = -0.04 + 0.08 * p
        cy_off = 0.025 - 0.06 * p

    cx_off += drift_x
    cy_off += drift_y

    if shake_intro and t_sec < 0.40:
        decay = (1.0 - t_sec / 0.40) ** 2
        cx_off += math.sin(t_sec * 64.0) * 0.012 * decay
        cy_off += math.cos(t_sec * 79.0) * 0.009 * decay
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
    keywords: set[str] | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crf: int = 20,
    preset: str = "veryfast",
    enable_particles: bool = True,
    enable_vignette: bool = True,
) -> Path:
    """Stream multi-cut cinematic frames with parallax bokeh, animated rain, and light pulse."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kw = keywords or set()
    has_rain = "rain" in kw
    has_thunder = "thunder" in kw

    oversample_w, oversample_h = int(width * 1.4), int(height * 1.4)
    base_img = Image.open(image_path).convert("RGB").resize(
        (oversample_w, oversample_h), Image.Resampling.LANCZOS
    )

    n_frames = max(int(round(duration * fps)), fps // 2)
    vignette = _build_vignette(width, height, strength=0.38) if enable_vignette else None
    particles = _prepare_particles(seed=42 + scene_index * 17) if enable_particles else []
    raindrops = _prepare_raindrops(seed=99 + scene_index * 11) if has_rain else []
    shake_intro = sfx == "boom" or has_thunder or scene_index == 0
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

            # Cinematic blur-to-sharp focus-pull entrance (fades out over first 0.55s)
            if t_sec < 0.55:
                blur_r = (1.0 - t_sec / 0.55) ** 2 * 7.5
                if blur_r >= 0.4:
                    frame = frame.filter(ImageFilter.GaussianBlur(radius=blur_r))

            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Animated diagonal monsoon rain streaks when rain keywords match
            if raindrops:
                for dr in raindrops:
                    rx = ((dr["x0"] - t_sec * 0.24 * dr["speed"]) % 1.0) * width
                    ry = ((dr["y0"] + t_sec * dr["speed"]) % 1.0) * height
                    ln = dr["length"]
                    alpha = int(255 * dr["alpha"])
                    draw.line((rx, ry, rx - ln * 0.24, ry + ln), fill=(210, 232, 255, alpha), width=2)

            # Two-layer parallax dust / glowing bokeh orbs
            if particles:
                for pt in particles:
                    px = ((pt["x0"] + pt["vx"] * t_sec + 0.014 * math.sin(t_sec * 1.4 + pt["phase"])) % 1.0) * width
                    py = ((pt["y0"] + pt["vy"] * t_sec) % 1.0) * height
                    twinkle = 0.62 + 0.38 * math.sin(t_sec * 3.1 + pt["phase"])
                    r = pt["radius"]
                    alpha = int(255 * pt["alpha"] * twinkle * (0.55 if has_rain else 1.0))
                    color = (255, 228, 175, alpha) if pt["warm"] > 0.5 else (180, 225, 255, alpha)
                    draw.ellipse((px - r, py - r, px + r, py + r), fill=color)

            frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
            arr = np.asarray(frame, dtype=np.float32)

            # Subtle moody cool grade during rain scenes
            if has_rain:
                arr[:, :, 0] *= 0.90
                arr[:, :, 2] *= 1.08

            # Living ambient light-breath pulse
            arr *= 1.0 + 0.032 * math.sin(t_sec * 2.1 + scene_index)

            if vignette is not None:
                arr *= vignette

            # Snappy flash hit on scene start / lightning / internal camera cut
            if t_sec < 0.16 and (shake_intro or has_thunder):
                flash_amt = (1.0 - t_sec / 0.16) ** 2 * (0.42 if has_thunder else 0.28)
                arr = arr * (1.0 - flash_amt) + 255.0 * flash_amt
            elif t_sec < 0.12:
                flash_amt = (1.0 - t_sec / 0.12) ** 2 * 0.14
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


_MULTI_ANGLE_MOVES = (
    "zoom_in_slow",
    "closeup_push",
    "pan_right",
    "tilt_up_reveal",
    "dramatic_pullback",
    "pan_left",
    "tilt_down_focus",
    "zoom_in_fast",
)


def render_multi_angle_scene_clip(
    image_paths: list[Path],
    duration: float,
    out_path: Path,
    motion: str,
    sfx: str,
    scene_index: int,
    keywords: set[str] | None = None,
    width: int = 720,
    height: int = 1280,
    fps: int = 24,
    crf: int = 20,
    preset: str = "veryfast",
    enable_particles: bool = True,
    enable_vignette: bool = True,
    dissolve_seconds: float = 0.22,
) -> Path:
    """Render one scene from multiple distinct camera-angle photos with smooth cross-dissolve cuts and dynamic zoom/pan/tilt."""
    valid_paths = [p for p in image_paths if p and p.exists()]
    if len(valid_paths) <= 1:
        return render_scene_clip(
            image_path=valid_paths[0],
            duration=duration,
            out_path=out_path,
            motion=motion,
            sfx=sfx,
            scene_index=scene_index,
            keywords=keywords,
            width=width,
            height=height,
            fps=fps,
            crf=crf,
            preset=preset,
            enable_particles=enable_particles,
            enable_vignette=enable_vignette,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kw = keywords or set()
    has_rain = "rain" in kw
    has_thunder = "thunder" in kw

    oversample_w, oversample_h = int(width * 1.4), int(height * 1.4)
    base_imgs = [
        Image.open(p).convert("RGB").resize((oversample_w, oversample_h), Image.Resampling.LANCZOS)
        for p in valid_paths
    ]
    n_shots = len(base_imgs)
    shot_len = duration / n_shots
    shot_moves = [
        motion if i == 0 else _MULTI_ANGLE_MOVES[(scene_index + i * 2) % len(_MULTI_ANGLE_MOVES)]
        for i in range(n_shots)
    ]

    n_frames = max(int(round(duration * fps)), fps // 2)
    vignette = _build_vignette(width, height, strength=0.38) if enable_vignette else None
    particles = _prepare_particles(seed=42 + scene_index * 17) if enable_particles else []
    raindrops = _prepare_raindrops(seed=99 + scene_index * 11) if has_rain else []
    shake_intro = sfx == "boom" or has_thunder or scene_index == 0
    fade_half = min(dissolve_seconds, shot_len * 0.22)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    def _sample_shot(s_idx: int, t_sec: float, shot_t: float) -> Image.Image:
        p = max(0.0, min(1.0, shot_t / max(shot_len, 0.01)))
        box = _camera_box(
            oversample_w, oversample_h, width, height,
            shot_moves[s_idx], p, t_sec, shot_t, shake_intro and s_idx == 0,
        )
        return base_imgs[s_idx].transform(
            (width, height), Image.Transform.EXTENT, box, resample=Image.Resampling.BILINEAR
        )

    try:
        for f_idx in range(n_frames):
            t_sec = f_idx / fps
            cur_idx = min(n_shots - 1, int(t_sec / max(shot_len, 0.01)))
            shot_t = max(0.0, t_sec - cur_idx * shot_len)
            frame = _sample_shot(cur_idx, t_sec, shot_t)

            if cur_idx < n_shots - 1 and fade_half > 0.02:
                time_left = (cur_idx + 1) * shot_len - t_sec
                if 0.0 <= time_left < fade_half:
                    alpha = 1.0 - (time_left / fade_half)
                    nxt_frame = _sample_shot(cur_idx + 1, t_sec, 0.0)
                    frame = Image.blend(frame, nxt_frame, _ease_in_out(max(0.0, min(1.0, alpha))))

            if t_sec < 0.45:
                blur_r = (1.0 - t_sec / 0.45) ** 2 * 6.5
                if blur_r >= 0.4:
                    frame = frame.filter(ImageFilter.GaussianBlur(radius=blur_r))

            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            if raindrops:
                for dr in raindrops:
                    rx = ((dr["x0"] - t_sec * 0.24 * dr["speed"]) % 1.0) * width
                    ry = ((dr["y0"] + t_sec * dr["speed"]) % 1.0) * height
                    ln = dr["length"]
                    draw.line((rx, ry, rx - ln * 0.24, ry + ln), fill=(210, 232, 255, int(255 * dr["alpha"])), width=2)

            if particles:
                for pt in particles:
                    px = ((pt["x0"] + pt["vx"] * t_sec + 0.014 * math.sin(t_sec * 1.4 + pt["phase"])) % 1.0) * width
                    py = ((pt["y0"] + pt["vy"] * t_sec) % 1.0) * height
                    twinkle = 0.62 + 0.38 * math.sin(t_sec * 3.1 + pt["phase"])
                    r = pt["radius"]
                    alpha = int(255 * pt["alpha"] * twinkle * (0.55 if has_rain else 1.0))
                    color = (255, 228, 175, alpha) if pt["warm"] > 0.5 else (180, 225, 255, alpha)
                    draw.ellipse((px - r, py - r, px + r, py + r), fill=color)

            frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
            arr = np.asarray(frame, dtype=np.float32)

            if has_rain:
                arr[:, :, 0] *= 0.90
                arr[:, :, 2] *= 1.08

            arr *= 1.0 + 0.032 * math.sin(t_sec * 2.1 + scene_index)
            if vignette is not None:
                arr *= vignette

            if t_sec < 0.14 and (shake_intro or has_thunder):
                flash_amt = (1.0 - t_sec / 0.14) ** 2 * (0.38 if has_thunder else 0.22)
                arr = arr * (1.0 - flash_amt) + 255.0 * flash_amt

            proc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg multi-angle scene encoding failed with exit code {ret}")

    return out_path


def probe_duration(media_path: Path) -> float:
    """Read exact duration in seconds using kkroening/ffmpeg-python (ffprobe)."""
    import ffmpeg

    probe = ffmpeg.probe(str(media_path))
    dur = probe.get("format", {}).get("duration")
    if dur is None:
        for stream in probe.get("streams", []):
            if stream.get("duration") is not None:
                dur = stream["duration"]
                break
    return float(dur)


def prepare_external_clip(
    src_clip: Path,
    duration: float,
    out_path: Path,
    width: int = 720,
    height: int = 1280,
    fps: int = 24,
    crf: int = 20,
    preset: str = "veryfast",
) -> Path:
    """Normalize an external moving clip (muted -an) to exact duration via smooth setpts + subtle speaker zoom/crop cuts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_dur = max(0.5, probe_duration(src_clip))
    target_dur = max(0.25, float(duration))
    speed_ratio = target_dur / src_dur

    base_fit = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )

    if 0.55 <= speed_ratio <= 1.85:
        # Smooth setpts speed adjustment for exact duration match (no harsh cuts)
        vf = f"{base_fit},setpts={speed_ratio:.6f}*PTS,fps={fps},format=yuv420p"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src_clip),
            "-t", f"{target_dur:.4f}",
            "-an",
            "-vf", vf,
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-r", str(fps), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        return out_path

    # Longer dialogue line: build clean muted base + subtle zoom/crop cuts on active speaker
    cut_len = max(3.5, min(5.0, src_dur))
    n_cuts = max(2, int(math.ceil(target_dur / cut_len)))
    per_cut = target_dur / n_cuts
    seg_paths: list[Path] = []
    # Alternate natural wide vs subtle active-speaker close-up framing
    framings = [
        base_fit,
        f"scale={int(width * 1.12)}:{int(height * 1.12)}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:(iw-{width})/2:(ih-{height})*0.28",
        f"scale={int(width * 1.07)}:{int(height * 1.07)}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:(iw-{width})/2:(ih-{height})*0.35",
    ]
    try:
        for i in range(n_cuts):
            seg = out_path.with_suffix(f".seg{i}.mp4")
            seg_ratio = max(0.55, min(1.85, per_cut / src_dur))
            vf = f"{framings[i % len(framings)]},setpts={seg_ratio:.6f}*PTS,fps={fps},format=yuv420p"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-stream_loop", "-1",
                    "-i", str(src_clip),
                    "-t", f"{per_cut:.4f}",
                    "-an",
                    "-vf", vf,
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                    "-r", str(fps), "-pix_fmt", "yuv420p",
                    str(seg),
                ],
                check=True,
            )
            seg_paths.append(seg)
        list_file = out_path.with_suffix(".concat.txt")
        list_file.write_text("".join(f"file '{p.resolve()}'\n" for p in seg_paths), encoding="utf-8")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(list_file),
                    "-t", f"{target_dur:.4f}",
                    "-an",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                    "-r", str(fps), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_path),
                ],
                check=True,
            )
        finally:
            if list_file.exists():
                list_file.unlink()
    finally:
        for seg in seg_paths:
            if seg.exists():
                seg.unlink()
    return out_path


def concat_dialogue_wavs(
    wav_files: list[Path],
    pauses_after: list[float],
    out_wav: Path,
    sample_rate: int = 48000,
) -> tuple[list[float], float]:
    """Concatenate 24 kHz dialogue WAVs with natural 0.2-0.35s pauses, resampled to 48 kHz stereo."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    start_times: list[float] = []
    inputs: list[str] = []
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    cursor = 0.0
    in_idx = 0

    for i, (wf, pause_s) in enumerate(zip(wav_files, pauses_after)):
        dur = probe_duration(wf)
        start_times.append(cursor)
        inputs.extend(["-i", str(wf)])
        filter_parts.append(f"[{in_idx}:a]aresample={sample_rate},aformat=sample_rates={sample_rate}:channel_layouts=stereo[d{i}]")
        concat_labels.append(f"[d{i}]")
        in_idx += 1
        cursor += dur
        if pause_s > 0.01:
            filter_parts.append(
                f"anullsrc=r={sample_rate}:cl=stereo:d={pause_s:.4f}[p{i}]"
            )
            concat_labels.append(f"[p{i}]")
            cursor += pause_s

    filter_parts.append(
        f"{''.join(concat_labels)}concat=n={len(concat_labels)}:v=0:a=1[dlg_raw]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[dlg_raw]",
            "-ar", str(sample_rate), "-ac", "2",
            str(out_wav),
        ],
        check=True,
    )
    return start_times, probe_duration(out_wav)


def verify_av_sync(video_path: Path, audio_path: Path, tolerance: float = 0.1) -> tuple[bool, float, float, float]:
    """Verify abs(final_video_duration - final_audio_duration) <= tolerance using ffprobe."""
    v_dur = probe_duration(video_path)
    a_dur = probe_duration(audio_path)
    diff = abs(v_dur - a_dur)
    passed = diff <= tolerance
    print("\n=== AUDIO-VIDEO SYNC CHECK (ffprobe) ===")
    print(f"final_video_duration : {v_dur:.4f}s")
    print(f"final_audio_duration : {a_dur:.4f}s")
    print(f"difference           : {diff:.4f}s (limit <= {tolerance:.2f}s)")
    print(f"STATUS               : {'PASS' if passed else 'FAIL'}")
    return passed, v_dur, a_dur, diff


def _concat_with_xfade(
    clips: list[Path],
    audio_durations: list[float],
    out_video: Path,
    crossfade: float = 0.0,
    fps: int = 24,
    crf: int = 20,
    preset: str = "veryfast",
) -> None:
    """Stitch muted video clips strictly matching audio durations (straight concat when crossfade<=0, xfade otherwise)."""
    import ffmpeg

    if len(clips) == 1:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(clips[0]), "-an",
                "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-r", str(fps), "-pix_fmt", "yuv420p",
                str(out_video),
            ],
            check=True,
        )
        return

    if crossfade <= 0.01:
        list_file = out_video.with_suffix(".concat.txt")
        list_file.write_text("".join(f"file '{c.resolve()}'\n" for c in clips), encoding="utf-8")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(list_file),
                    "-an",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                    "-r", str(fps), "-pix_fmt", "yuv420p",
                    str(out_video),
                ],
                check=True,
            )
        finally:
            if list_file.exists():
                list_file.unlink()
        return

    streams = [ffmpeg.input(str(c)).video for c in clips]
    transitions = ("fade", "smoothleft", "fadeblack", "smoothright", "circleopen")
    cur = streams[0]
    offset = 0.0
    for i in range(1, len(streams)):
        offset += float(audio_durations[i - 1])
        transition = transitions[(i - 1) % len(transitions)]
        xf = min(crossfade, max(0.05, float(audio_durations[i - 1]) * 0.28), max(0.05, float(audio_durations[i]) * 0.28))
        cur = ffmpeg.filter([cur, streams[i]], "xfade", transition=transition, duration=xf, offset=offset)

    (
        ffmpeg
        .output(cur, str(out_video), vcodec="libx264", preset=preset, crf=crf, r=fps, pix_fmt="yuv420p")
        .overwrite_output()
        .run(quiet=True)
    )


def _escape_ass_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def mix_master_audio(
    voice_files: list[Path],
    scene_start_times: list[float],
    audio_durations: list[float],
    scene_sfx: list[str],
    scene_keywords: list[set[str]],
    mood: str,
    mixed_audio_out: Path,
    cfg: dict[str, Any],
    total_duration_override: float | None = None,
) -> Path:
    """Resample dialogue to 48 kHz stereo, normalize loudnorm=I=-16:TP=-1.5:LRA=11, and mix soft BGM (0.14)."""
    v_cfg = cfg["video"]
    sr = int(v_cfg.get("audio_sample_rate", 48000))
    bgm_vol = float(v_cfg.get("bgm_volume", 0.14))
    sfx_vol = float(v_cfg.get("sfx_volume", 0.12))
    loudnorm_cfg = str(v_cfg.get("loudnorm", "I=-16:TP=-1.5:LRA=11"))
    total_dur = float(total_duration_override if total_duration_override is not None else sum(audio_durations))

    audio_inputs: list[str] = []
    filter_parts: list[str] = []
    voice_labels: list[str] = []
    input_idx = 0

    for idx, (vf, start_t) in enumerate(zip(voice_files, scene_start_times)):
        audio_inputs.extend(["-i", str(vf)])
        delay_ms = max(0, int(round(start_t * 1000)))
        lbl = f"[vo{idx}]"
        filter_parts.append(f"[{input_idx}:a]aresample={sr},adelay={delay_ms}|{delay_ms},volume=1.0{lbl}")
        voice_labels.append(lbl)
        input_idx += 1

    # Primary dialogue track: clean warmth + loudnorm=I=-16:TP=-1.5:LRA=11, 48 kHz stereo
    filter_parts.append(
        f"{''.join(voice_labels)}amix=inputs={len(voice_labels)}:duration=longest:dropout_transition=0:normalize=0,"
        f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},"
        f"highpass=f=75,equalizer=f=180:width_type=o:width=1.2:g=2.5,"
        f"equalizer=f=3200:width_type=o:width=1.5:g=1.8,"
        f"loudnorm={loudnorm_cfg},"
        f"aformat=sample_rates={sr}:channel_layouts=stereo[vo_norm]"
    )
    mix_labels = ["[vo_norm]"]

    bgm_file = BGM_DIR / f"{mood}.mp3"
    if not bgm_file.exists():
        bgm_file = BGM_DIR / "motivational.mp3"
    if bgm_file.exists():
        audio_inputs.extend(["-stream_loop", "-1", "-i", str(bgm_file)])
        bgm_idx = input_idx
        input_idx += 1
        fade_in_d = min(1.0, total_dur * 0.1)
        fade_out_d = min(1.8, total_dur * 0.15)
        fade_out_start = max(0.0, total_dur - fade_out_d)
        filter_parts.append(
            f"[{bgm_idx}:a]aresample={sr},atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates={sr}:channel_layouts=stereo,"
            f"volume={bgm_vol:.3f},"
            f"afade=t=in:st=0:d={fade_in_d:.2f},afade=t=out:st={fade_out_start:.4f}:d={fade_out_d:.2f}[bgm_raw]"
        )
        mix_labels.append("[bgm_raw]")

    sfx_events: list[tuple[str, float, float]] = []
    for sfx_name, start_t, kw, sc_dur in zip(scene_sfx, scene_start_times, scene_keywords, audio_durations):
        if sfx_name and sfx_name != "none":
            sfx_events.append((sfx_name, max(0.0, start_t - (0.08 if sfx_name == "whoosh" else 0.0)), sfx_vol))
        if "rain" in kw:
            sfx_events.append(("rain", start_t, sfx_vol * 0.65))
        if "notification" in kw:
            sfx_events.append(("notification", start_t + min(1.0, sc_dur * 0.25), sfx_vol * 0.85))

    for idx, (sfx_name, offset_sec, vol) in enumerate(sfx_events):
        sfx_path = SFX_DIR / f"{sfx_name}.mp3"
        if not sfx_path.exists():
            continue
        audio_inputs.extend(["-i", str(sfx_path)])
        s_idx = input_idx
        input_idx += 1
        delay_ms = int(round(offset_sec * 1000))
        lbl = f"[sfx{idx}]"
        filter_parts.append(
            f"[{s_idx}:a]aresample={sr},aformat=sample_rates={sr}:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume={vol:.3f}{lbl}"
        )
        mix_labels.append(lbl)

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[aout]"
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            *audio_inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[aout]",
            "-t", f"{total_dur:.4f}",
            "-ar", str(sr),
            "-ac", "2",
            str(mixed_audio_out),
        ],
        check=True,
    )
    return mixed_audio_out


def assemble_final_short(
    scene_clips: list[Path],
    audio_durations: list[float],
    mixed_audio: Path,
    ass_path: Path,
    out_video: Path,
    thumbnail_source: Path,
    thumbnail_out: Path,
    cfg: dict[str, Any],
    work_dir: Path,
) -> Path:
    """Concatenate muted clips, burn #FFD700 ASS subtitles, export 720x1280/1280x720 24fps H.264 yuv420p AAC 192k +faststart."""
    import ffmpeg

    v_cfg = cfg["video"]
    width = int(v_cfg.get("width", 720))
    height = int(v_cfg.get("height", 1280))
    fps = int(v_cfg.get("fps", 24))
    crossfade = float(v_cfg.get("crossfade_seconds", 0.0))
    crf = int(v_cfg.get("crf", 20))
    preset = str(v_cfg.get("preset", "veryfast"))

    merged_video = work_dir / "merged_silent.mp4"
    _concat_with_xfade(scene_clips, audio_durations, merged_video, crossfade=crossfade, fps=fps, crf=crf, preset=preset)

    in_v = ffmpeg.input(str(merged_video))
    in_a = ffmpeg.input(str(mixed_audio))
    ass_v = in_v.video.filter("ass", str(ass_path.resolve()))
    (
        ffmpeg
        .output(
            ass_v,
            in_a.audio,
            str(out_video),
            vcodec="libx264",
            preset=preset,
            crf=crf,
            r=fps,
            pix_fmt="yuv420p",
            acodec="aac",
            audio_bitrate="192k",
            ar=int(v_cfg.get("audio_sample_rate", 48000)),
            ac=2,
            shortest=None,
            movflags="+faststart",
        )
        .overwrite_output()
        .run(quiet=True)
    )

    thumb = Image.open(thumbnail_source).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    thumb.save(thumbnail_out, "JPEG", quality=92)
    return out_video
