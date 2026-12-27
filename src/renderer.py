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
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crf: int = 20,
    preset: str = "veryfast",
) -> Path:
    """Normalize an external moving clip (e.g., Google Flow / Colab) to 9:16 exact duration (muted)."""
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            str(src_clip),
            "-t",
            f"{duration:.4f}",
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
    )
    return out_path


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
    crossfade: float = 0.25,
    crf: int = 20,
    preset: str = "veryfast",
) -> None:
    """Stitch clips via ffmpeg-python xfade so total duration strictly equals sum(audio_durations)."""
    import ffmpeg

    if len(clips) == 1:
        out_video.write_bytes(clips[0].read_bytes())
        return

    streams = [ffmpeg.input(str(c)).video for c in clips]
    transitions = ("fade", "smoothleft", "fadeblack", "smoothright", "circleopen")
    cur = streams[0]
    offset = 0.0
    for i in range(1, len(streams)):
        # Single source of truth: exact preceding audio duration
        offset += float(audio_durations[i - 1])
        transition = transitions[(i - 1) % len(transitions)]
        xf = min(crossfade, max(0.05, float(audio_durations[i - 1]) * 0.28), max(0.05, float(audio_durations[i]) * 0.28))
        cur = ffmpeg.filter([cur, streams[i]], "xfade", transition=transition, duration=xf, offset=offset)

    (
        ffmpeg
        .output(cur, str(out_video), vcodec="libx264", preset=preset, crf=crf, pix_fmt="yuv420p")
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
) -> Path:
    """Mix Voice (0dB), BGM (-20dB sidechain-ducked), and keyword SFX (-15dB) into mixed_audio.wav."""
    v_cfg = cfg["video"]
    bgm_vol = float(v_cfg.get("bgm_volume", 0.10))   # -20 dB
    sfx_vol = float(v_cfg.get("sfx_volume", 0.18))   # ~ -15 dB
    total_dur = float(sum(audio_durations))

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

    # Primary Voiceover: broadcast warmth EQ + gentle compression + 0 dB normalized clear speech, 44.1 kHz stereo
    filter_parts.append(
        f"{''.join(voice_labels)}amix=inputs={len(voice_labels)}:duration=longest:dropout_transition=0:normalize=0,"
        f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},"
        f"highpass=f=75,equalizer=f=180:width_type=o:width=1.2:g=3.0,"
        f"equalizer=f=3200:width_type=o:width=1.5:g=2.0,"
        f"acompressor=threshold=-20dB:ratio=2.5:attack=15:release=140:makeup=2dB,"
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
            f"[{bgm_idx}:a]atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS,"
            f"volume={bgm_vol:.3f},"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.4f}:d=1.4[bgm_raw]"
        )
        filter_parts.append("[vo_norm]asplit=2[vo_main][vo_sc]")
        filter_parts.append(
            "[bgm_raw][vo_sc]sidechaincompress=threshold=0.03:ratio=4:attack=40:release=360[bgm_duck]"
        )
        mix_labels = ["[vo_main]", "[bgm_duck]"]

    sfx_events: list[tuple[str, float, float]] = []
    for sfx_name, start_t, kw, sc_dur in zip(scene_sfx, scene_start_times, scene_keywords, audio_durations):
        if sfx_name and sfx_name != "none":
            sfx_events.append((sfx_name, max(0.0, start_t - (0.12 if sfx_name == "whoosh" else 0.0)), sfx_vol))
        if "rain" in kw:
            sfx_events.append(("rain", start_t, sfx_vol * 0.72))
        if "notification" in kw:
            sfx_events.append(("notification", start_t + min(1.0, sc_dur * 0.25), sfx_vol * 0.95))

    for idx, (sfx_name, offset_sec, vol) in enumerate(sfx_events):
        sfx_path = SFX_DIR / f"{sfx_name}.mp3"
        if not sfx_path.exists():
            continue
        audio_inputs.extend(["-i", str(sfx_path)])
        s_idx = input_idx
        input_idx += 1
        delay_ms = int(round(offset_sec * 1000))
        lbl = f"[sfx{idx}]"
        filter_parts.append(f"[{s_idx}:a]adelay={delay_ms}|{delay_ms},volume={vol:.3f}{lbl}")
        mix_labels.append(lbl)

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[aout]"
    )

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
            f"{total_dur:.4f}",
            "-ar",
            "44100",
            "-ac",
            "2",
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
    """Concatenate scenes via ffmpeg-python, burn #FFD700 ASS subtitles, and merge mixed_audio.wav."""
    import ffmpeg

    v_cfg = cfg["video"]
    crossfade = float(v_cfg.get("crossfade_seconds", 0.25))
    crf = int(v_cfg.get("crf", 20))
    preset = str(v_cfg.get("preset", "veryfast"))

    merged_video = work_dir / "merged_silent.mp4"
    _concat_with_xfade(scene_clips, audio_durations, merged_video, crossfade=crossfade, crf=crf, preset=preset)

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
            pix_fmt="yuv420p",
            acodec="aac",
            audio_bitrate="192k",
            shortest=None,
            movflags="+faststart",
        )
        .overwrite_output()
        .run(quiet=True)
    )

    thumb = Image.open(thumbnail_source).convert("RGB").resize((1080, 1920), Image.Resampling.LANCZOS)
    thumb.save(thumbnail_out, "JPEG", quality=92)
    return out_video
