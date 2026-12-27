"""Visual animation hook & no-GPU cinematic fallback renderer.

Priority per scene:
1. If a GPU-generated clip exists at `clips/<scene_id>.mp4` (produced via colab_gpu_studio.ipynb
   using Wan2.1, LTX-Video, CogVideo, MuseTalk, LivePortrait, or AniPortrait), trim/loop it
   to match the scene's EXACT audio duration.
2. Otherwise (no GPU / CPU mode), render dynamic multi-cut parallax zoom/pan + subtle camera
   shake + animated rain/dust bokeh overlays + smooth crossfades (never plain static slideshows).
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from generate_audio import ffprobe_duration

WIDTH = 1080
HEIGHT = 1920
FPS = 30


def _fit_or_loop_clip(src_clip: Path, target_duration: float, out_path: Path) -> Path:
    """Trim or loop a GPU-generated animated clip so its duration strictly equals target_duration."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_dur = ffprobe_duration(src_clip)
    vf = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1,format=yuv420p"
    )
    if src_dur + 0.02 >= target_duration:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src_clip),
            "-t", f"{target_duration:.4f}",
            "-vf", vf,
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            str(out_path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1",
            "-i", str(src_clip),
            "-t", f"{target_duration:.4f}",
            "-vf", vf,
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            str(out_path),
        ]
    subprocess.run(cmd, check=True)
    return out_path


def _build_cinematic_backdrop(scene_idx: int, has_rain: bool) -> Image.Image:
    """Create a rich layered 3D-graded atmospheric backdrop when no input image is provided."""
    palettes = [
        ((12, 18, 42), (48, 38, 86), (255, 176, 86)),
        ((10, 28, 46), (28, 76, 110), (255, 212, 118)),
        ((16, 22, 36), (36, 52, 78), (132, 198, 255)),
        ((28, 16, 36), (92, 42, 72), (255, 192, 130)),
        ((24, 22, 18), (94, 68, 38), (255, 224, 150)),
    ]
    top_c, mid_c, glow_c = palettes[scene_idx % len(palettes)]
    if has_rain:
        top_c, mid_c, glow_c = ((8, 14, 28), (22, 44, 72), (120, 196, 255))

    y = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, WIDTH, dtype=np.float32)[None, :]
    arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    upper = np.clip(y * 1.4, 0.0, 1.0)
    for c in range(3):
        arr[:, :, c] = top_c[c] * (1.0 - upper) + mid_c[c] * upper

    gx = 0.5 + 0.16 * math.sin(scene_idx * 1.5)
    gy = 0.36 + 0.08 * math.cos(scene_idx * 1.2)
    glow = np.exp(-(((x - gx) ** 2) * 1.4 + ((y - gy) ** 2) * 2.2) * 4.8)
    for c in range(3):
        arr[:, :, c] += glow_c[c] * glow * 0.65

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    bokeh = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(bokeh)
    rng = np.random.default_rng(70 + scene_idx * 19)
    for _ in range(20):
        cx = int(rng.uniform(0.05, 0.95) * WIDTH)
        cy = int(rng.uniform(0.08, 0.88) * HEIGHT)
        r = int(rng.uniform(28, 118))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*glow_c, int(rng.uniform(18, 48))))
    img = Image.alpha_composite(img, bokeh.filter(ImageFilter.GaussianBlur(radius=22)))

    # Silhouette horizon + distant warm city lights for depth
    city = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(city)
    horizon_y = int(HEIGHT * 0.72)
    cdraw.rectangle((0, horizon_y, WIDTH, HEIGHT), fill=(8, 10, 18, 220))
    bx = -20
    while bx < WIDTH + 20:
        bw = int(rng.integers(58, 132))
        bh = int(rng.integers(90, 310))
        cdraw.rectangle((bx, horizon_y - bh, bx + bw, horizon_y + 10), fill=(12, 16, 26, 240))
        for wy in range(horizon_y - bh + 20, horizon_y - 18, 34):
            for wx in range(bx + 12, bx + bw - 14, 24):
                if rng.random() > 0.66:
                    cdraw.rectangle((wx, wy, wx + 8, wy + 12), fill=(255, 222, 148, 120))
        bx += bw + int(rng.integers(-6, 18))
    return Image.alpha_composite(img, city.filter(ImageFilter.GaussianBlur(radius=2))).convert("RGB")


def _render_parallax_fallback(
    image_path: Path | None,
    duration: float,
    out_path: Path,
    scene: dict[str, Any],
    scene_idx: int,
) -> Path:
    """No-GPU fallback: multi-cut parallax zoom/pan, camera shake, rain/dust overlays."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = f"{scene.get('narration_text', '')} {scene.get('visual_prompt', '')} {scene.get('sfx_tag', '')}".lower()
    has_rain = any(k in blob for k in ("rain", "monsoon", "storm", "बारिश", "आँधी"))
    anim_type = str(scene.get("animation_type", "broll")).lower()
    shake = anim_type == "action" or scene.get("sfx_tag") == "boom" or scene_idx == 0

    src_img = (
        Image.open(image_path).convert("RGB")
        if image_path and image_path.exists()
        else _build_cinematic_backdrop(scene_idx, has_rain=has_rain)
    )
    os_w, os_h = int(WIDTH * 1.38), int(HEIGHT * 1.38)
    base = src_img.resize((os_w, os_h), Image.Resampling.LANCZOS)

    y = np.linspace(-1.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)[None, :]
    vignette = (1.0 - np.clip((x * x * 1.1 + y * y * 0.9 - 0.34) / 1.24, 0.0, 1.0) * 0.38)[:, :, None]

    rng = np.random.default_rng(13 + scene_idx * 31)
    dust = [
        (float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.12, -0.03)), float(rng.uniform(2.5, 11.0)), float(rng.uniform(0.08, 0.38)), float(rng.uniform(0, 6.28)))
        for _ in range(30)
    ]
    rain = [
        (float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), float(rng.uniform(1.2, 2.3)), float(rng.uniform(36, 86)), float(rng.uniform(0.18, 0.42)))
        for _ in range(70 if has_rain else 0)
    ]

    n_frames = max(1, int(round(duration * FPS)))
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for i in range(n_frames):
            t = i / FPS
            p = i / max(n_frames - 1, 1)
            # Multi-cut feel: snap slightly tighter halfway through longer scenes
            in_closeup = duration > 4.2 and p >= 0.52
            sp = (p - 0.52) / 0.48 if in_closeup else p / (0.52 if duration > 4.2 else 1.0)
            ease = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, sp)))

            if anim_type == "talking":
                scale = (1.24 + 0.10 * ease) if in_closeup else (1.06 + 0.14 * ease)
                cx_off = math.sin(t * 1.1) * 0.008
                cy_off = -0.055 if in_closeup else -0.02
            elif anim_type == "action":
                scale = 1.12 + 0.18 * ease if not in_closeup else 1.32 - 0.22 * ease
                cx_off = (-0.05 + 0.10 * ease) * (1 if scene_idx % 2 == 0 else -1)
                cy_off = -0.02
            else:
                scale = 1.04 + 0.14 * ease if not in_closeup else 1.24 - 0.14 * ease
                cx_off = math.sin(t * 0.9) * 0.015
                cy_off = -0.015 * ease

            if shake and t < 0.35:
                decay = (1.0 - t / 0.35) ** 2
                cx_off += math.sin(t * 62.0) * 0.011 * decay
                cy_off += math.cos(t * 78.0) * 0.008 * decay

            box_h = min(os_h, os_h / scale)
            box_w = box_h * (WIDTH / HEIGHT)
            cx, cy = os_w * (0.5 + cx_off), os_h * (0.5 + cy_off)
            left = max(0.0, min(os_w - box_w, cx - box_w / 2))
            top = max(0.0, min(os_h - box_h, cy - box_h / 2))

            frame = base.transform((WIDTH, HEIGHT), Image.Transform.EXTENT, (left, top, left + box_w, top + box_h), resample=Image.Resampling.BILINEAR)
            ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)

            for rx0, ry0, spd, ln, alp in rain:
                rx = ((rx0 - t * 0.24 * spd) % 1.0) * WIDTH
                ry = ((ry0 + t * spd) % 1.0) * HEIGHT
                draw.line((rx, ry, rx - ln * 0.24, ry + ln), fill=(210, 232, 255, int(255 * alp)), width=2)

            for dx0, dy0, vx, vy, r, alp, ph in dust:
                px = ((dx0 + vx * t + 0.012 * math.sin(t * 1.4 + ph)) % 1.0) * WIDTH
                py = ((dy0 + vy * t) % 1.0) * HEIGHT
                tw = 0.65 + 0.35 * math.sin(t * 3.0 + ph)
                draw.ellipse((px - r, py - r, px + r, py + r), fill=(255, 228, 175, int(255 * alp * tw)))

            arr = np.asarray(Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB"), dtype=np.float32)
            arr *= (1.0 + 0.03 * math.sin(t * 2.1 + scene_idx)) * vignette
            if t < 0.12:
                fl = (1.0 - t / 0.12) ** 2 * (0.28 if shake else 0.12)
                arr = arr * (1.0 - fl) + 255.0 * fl
            proc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Fallback rendering failed for {out_path}")
    return out_path


def animate_scene_to_audio(
    scene: dict[str, Any],
    scene_idx: int,
    target_duration: float,
    clips_dir: Path,
    images_dir: Path,
    out_path: Path,
) -> tuple[Path, str]:
    """Match a GPU clip (Wan2.1/LTX-Video/MuseTalk/LivePortrait/AniPortrait) OR render no-GPU fallback."""
    scene_id = scene["scene_id"]
    gpu_clip = clips_dir / f"{scene_id}.mp4"
    if gpu_clip.exists() and gpu_clip.stat().st_size > 10_000:
        _fit_or_loop_clip(gpu_clip, target_duration, out_path)
        return out_path, "gpu_clip"

    img_candidate = None
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = images_dir / f"{scene_id}{ext}"
        if p.exists() and p.stat().st_size > 5000:
            img_candidate = p
            break

    _render_parallax_fallback(img_candidate, target_duration, out_path, scene, scene_idx)
    return out_path, "parallax_image" if img_candidate else "parallax_backdrop"


def concat_scenes_with_crossfade(
    clip_paths: list[Path],
    audio_durations: list[float],
    crossfade: float,
    out_video: Path,
) -> Path:
    """Stitch clips using smooth xfade so total visual length strictly equals sum(audio_durations)."""
    if len(clip_paths) == 1:
        out_video.write_bytes(clip_paths[0].read_bytes())
        return out_video

    inputs: list[str] = []
    for p in clip_paths:
        inputs.extend(["-i", str(p)])

    filters: list[str] = []
    prev = "[0:v]"
    offset = 0.0
    transitions = ("fade", "smoothleft", "fadeblack", "smoothright")
    for i in range(1, len(clip_paths)):
        offset += audio_durations[i - 1]
        out_lbl = f"[v{i}]" if i < len(clip_paths) - 1 else "[vout]"
        tr = transitions[(i - 1) % len(transitions)]
        filters.append(f"{prev}[{i}:v]xfade=transition={tr}:duration={crossfade:.3f}:offset={offset:.4f}{out_lbl}")
        prev = out_lbl

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p",
            str(out_video),
        ],
        check=True,
    )
    return out_video
