#!/usr/bin/env python3
"""
Standalone 15-second 2D painterly song-reel generator (series/song_reels/).

STRICT ISOLATION:
- Zero imports from src/ or horror_video_gen.py.
- Reads/writes ONLY series/song_reels/.

PIPELINE:
1. Picks the next nostalgic Indian mood sequentially from themes.json via state_song_reels.json.
2. Generates a vertical 2D Indian anime painterly illustration (midnight blue vs warm amber,
   NO text/captions/watermarks) using GEMINI_API_KEY -> Cloudflare Workers AI -> Pollinations ->
   Agnes Image (agnes-image-2.5-flash).
3. Optionally enhances with Agnes AI Image-to-Video (agnes-video-2.5-flash, 3:4 cropped to 9:16)
   if AGNES_API_KEY is available and succeeds; fails over fast to our smooth 3-beat painterly
   animation engine when busy/unavailable.
4. Renders an exact 15.0s 1080x1920 @ 24fps 3-beat moving reel (NO baked text/captions):
   - 0-5s:  slow zoom-in on main scene / character silhouette
   - 5-10s: smooth vertical tilt-up / drift toward glowing window, light, or sky
   - 10-15s: gentle warm glow hold + smooth 1s fade-out
   Plus matching animated atmosphere particles (rain streaks, fog, golden fireflies, petals).
5. Adds ONLY a very soft ambient rain bed synthesized via FFmpeg (1s fade-in, 1.5s fade-out,
   NO copyrighted music) so any Hindi/Marathi song attaches cleanly on Shorts / Reels.
6. Saves MP4 + keyframe PNG under series/song_reels/outputs/ and updates state_song_reels.json.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
SERIES_DIR = Path(__file__).resolve().parent
THEMES_FILE = SERIES_DIR / "themes.json"
STATE_FILE = SERIES_DIR / "state_song_reels.json"
OUTPUTS_DIR = SERIES_DIR / "outputs"

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024  # Exact 3:4 (multiples of 32) avoids Agnes 9:16 rotation defect
TOTAL_DUR = 15.0

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
if AGNES_BASE.endswith("/v1"):
    AGNES_BASE = AGNES_BASE[:-3]
AGNES_IMAGE_MODEL = os.environ.get("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip()
AGNES_VIDEO_MODEL = os.environ.get("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash").strip()


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src = img.convert("RGB")
    sw, sh = src.size
    scale = max(target_w / sw, target_h / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - target_w) // 2)
    top = max(0, (nh - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h))


def _call_with_timeout(fn, timeout_sec: float):
    result: dict[str, Any] = {}
    error: dict[str, BaseException] = {}

    def _runner():
        try:
            result["value"] = fn()
        except BaseException as exc:
            error["exc"] = exc

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    th.join(timeout=timeout_sec)
    if th.is_alive():
        raise TimeoutError(f"Operation timed out after {timeout_sec:.0f}s")
    if "exc" in error:
        raise error["exc"]
    return result["value"]


# ---------------------------------------------------------------------------
# 1. Painterly 2D Indian anime illustration generation (NO text/watermarks)
# ---------------------------------------------------------------------------
def _try_gemini_image(prompt: str, out_path: Path) -> bool:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return False
    try:
        from google import genai
        client = genai.Client(api_key=api_key, http_options={"timeout": 60_000})
    except Exception as exc:
        print(f"[image] Gemini client unavailable: {str(exc)[:140]}", flush=True)
        return False

    try:
        resp = _call_with_timeout(
            lambda: client.models.generate_images(
                model="imagen-3.0-generate-002",
                prompt=prompt,
                config={"number_of_images": 1, "aspect_ratio": "3:4"},
            ),
            timeout_sec=60.0,
        )
        imgs = getattr(resp, "generated_images", None) or []
        if imgs and getattr(imgs[0], "image", None) and getattr(imgs[0].image, "image_bytes", None):
            _fit_cover(Image.open(io.BytesIO(imgs[0].image.image_bytes)), REF_W, REF_H).save(out_path, "PNG")
            print(f"[image] Generated via Gemini Imagen 3 -> {out_path.name}", flush=True)
            return True
    except Exception as exc:
        print(f"[image] Gemini imagen-3.0-generate-002 skipped: {str(exc)[:180]}", flush=True)

    try:
        resp = _call_with_timeout(
            lambda: client.models.generate_content(
                model="gemini-2.5-flash-image",
                contents=prompt,
                config={"response_modalities": ["IMAGE"]},
            ),
            timeout_sec=60.0,
        )
        for cand in getattr(resp, "candidates", None) or []:
            for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = base64.b64decode(inline.data) if isinstance(inline.data, str) else bytes(inline.data)
                    _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                    print(f"[image] Generated via Gemini 2.5 Flash Image -> {out_path.name}", flush=True)
                    return True
    except Exception as exc:
        print(f"[image] Gemini gemini-2.5-flash-image skipped: {str(exc)[:180]}", flush=True)
    return False


def _try_cloudflare_image(prompt: str, out_path: Path) -> bool:
    acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tok = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not (acct and tok):
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            json={"prompt": prompt, "steps": 6},
            timeout=(15, 60),
        )
        if resp.status_code == 200:
            data = resp.json()
            b64 = (data.get("result") or {}).get("image")
            if b64:
                _fit_cover(Image.open(io.BytesIO(base64.b64decode(b64))), REF_W, REF_H).save(out_path, "PNG")
                print(f"[image] Generated via Cloudflare Flux -> {out_path.name}", flush=True)
                return True
        print(f"[image] Cloudflare HTTP {resp.status_code}: {resp.text[:180]}", flush=True)
    except Exception as exc:
        print(f"[image] Cloudflare error: {str(exc)[:160]}", flush=True)
    return False


def _try_pollinations_image(prompt: str, out_path: Path, seed: int) -> bool:
    key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    q = urllib.parse.quote(prompt[:900], safe="")
    headers = {"User-Agent": "song-reels-bot/1.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    urls = [
        f"https://gen.pollinations.ai/image/{q}?width={REF_W}&height={REF_H}&model=flux&seed={seed}&nologo=true",
        f"https://image.pollinations.ai/prompt/{q}?width={REF_W}&height={REF_H}&seed={seed}&nologo=true",
    ]
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=(15, 60))
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/") and len(resp.content) > 15_000:
                _fit_cover(Image.open(io.BytesIO(resp.content)), REF_W, REF_H).save(out_path, "PNG")
                print(f"[image] Generated via Pollinations -> {out_path.name}", flush=True)
                return True
            print(f"[image] Pollinations HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
        except Exception as exc:
            print(f"[image] Pollinations error: {str(exc)[:140]}", flush=True)
    return False


def _try_agnes_image(prompt: str, out_path: Path) -> str | None:
    key = os.environ.get("AGNES_API_KEY", "").strip()
    if not key:
        return None
    url = f"{AGNES_BASE}/v1/images/generations"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": AGNES_IMAGE_MODEL, "prompt": prompt, "size": f"{REF_W}x{REF_H}", "n": 1},
            timeout=(20, 120),
        )
        if resp.status_code == 200:
            items = resp.json().get("data") or []
            if items:
                img_url = str(items[0].get("url") or "").strip()
                b64 = str(items[0].get("b64_json") or "").strip()
                if img_url.startswith(("http://", "https://")):
                    dl = requests.get(img_url, timeout=(20, 90))
                    if dl.status_code == 200 and len(dl.content) > 12_000:
                        _fit_cover(Image.open(io.BytesIO(dl.content)), REF_W, REF_H).save(out_path, "PNG")
                        print(f"[image] Generated via Agnes Image ({AGNES_IMAGE_MODEL}) -> {out_path.name}", flush=True)
                        return img_url
                elif b64:
                    _fit_cover(Image.open(io.BytesIO(base64.b64decode(b64))), REF_W, REF_H).save(out_path, "PNG")
                    print(f"[image] Generated via Agnes Image b64 -> {out_path.name}", flush=True)
                    return ""
        print(f"[image] Agnes Image HTTP {resp.status_code}: {resp.text[:220]}", flush=True)
    except Exception as exc:
        print(f"[image] Agnes Image error: {str(exc)[:180]}", flush=True)
    return None


def generate_painterly_image(theme: dict[str, Any], style_tag: str, out_path: Path, seed: int) -> Path:
    prompt = f"{theme['scene_prompt'].rstrip('. ')}. {style_tag}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _try_gemini_image(prompt, out_path):
        return out_path
    if _try_cloudflare_image(prompt, out_path):
        return out_path
    if _try_pollinations_image(prompt, out_path, seed):
        return out_path
    if _try_agnes_image(prompt, out_path) is not None:
        return out_path
    raise RuntimeError(
        "All image providers failed (Gemini / Cloudflare / Pollinations / Agnes). "
        "Check API secrets in workflow env."
    )


# ---------------------------------------------------------------------------
# 2. Optional Agnes AI Image-to-Video enhancement (fast failover if busy)
# ---------------------------------------------------------------------------
def try_agnes_i2v(image_path: Path, motion_prompt: str, out_mp4: Path) -> bool:
    key = os.environ.get("AGNES_API_KEY", "").strip()
    if not key:
        print("[agnes-i2v] AGNES_API_KEY unset; using 3-beat painterly 2D animation.", flush=True)
        return False

    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": AGNES_VIDEO_MODEL,
        "mode": "keyframe",
        "prompt": motion_prompt,
        "first_frame": f"data:image/png;base64,{b64}",
        "seconds": 5,
        "n": 1,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        resp = requests.post(f"{AGNES_BASE}/v1/videos", headers=headers, json=payload, timeout=(20, 60))
        print(f"[agnes-i2v] POST /v1/videos -> HTTP {resp.status_code} | {resp.text[:240]}", flush=True)
        if resp.status_code not in (200, 201, 202):
            return False
        body = resp.json()
        vid = str(body.get("id") or body.get("video_id") or (body.get("data") or {}).get("id") or "").strip()
        if not vid:
            return False

        deadline = time.time() + 240.0
        while time.time() < deadline:
            time.sleep(8)
            for poll_url in (
                f"{AGNES_BASE}/agnesapi?video_id={urllib.parse.quote(vid)}",
                f"{AGNES_BASE}/agnesapi?video_id={urllib.parse.quote(vid)}&model_name={urllib.parse.quote(AGNES_VIDEO_MODEL)}",
                f"{AGNES_BASE}/v1/videos/{urllib.parse.quote(vid)}",
            ):
                pr = requests.get(poll_url, headers=headers, timeout=(15, 45))
                if pr.status_code != 200:
                    continue
                pdata = pr.json()
                status = str(pdata.get("status") or (pdata.get("data") or {}).get("status") or "").lower()
                if status in ("completed", "succeeded", "success", "done"):
                    d = pdata.get("data") or pdata
                    video_url = str(d.get("video_url") or d.get("url") or pdata.get("video_url") or "").strip()
                    if video_url.startswith(("http://", "https://")):
                        vdl = requests.get(video_url, timeout=(20, 120))
                        if vdl.status_code == 200 and len(vdl.content) > 25_000:
                            out_mp4.write_bytes(vdl.content)
                            print(f"[agnes-i2v] SUCCESS -> {out_mp4.name} ({len(vdl.content)/1024:.0f} KB)", flush=True)
                            return True
                    return False
                if status in ("failed", "error", "cancelled", "canceled"):
                    print(f"[agnes-i2v] Video job failed: {str(pdata)[:220]}", flush=True)
                    return False
                break
        print("[agnes-i2v] Poll timed out; falling back cleanly to 3-beat painterly 2D animation.", flush=True)
    except Exception as exc:
        print(f"[agnes-i2v] Error ({str(exc)[:180]}); falling back cleanly to 3-beat painterly 2D animation.", flush=True)
    return False


# ---------------------------------------------------------------------------
# 3. Seamless Atmosphere Particle Layers (Rain / Fog / Fireflies / Petals)
# ---------------------------------------------------------------------------
def _make_rain_layer(out_png: Path, count: int, seed: int, alpha: int, thick: int) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _ in range(count):
        x = rng.randint(0, OUT_W - 1)
        y = rng.randint(0, OUT_H - 1)
        length = rng.randint(42, 128)
        dx = -int(length * 0.16)
        dy = length
        col = (210, 228, 255, rng.randint(max(18, alpha // 2), alpha))
        draw.line([(x, y), (x + dx, y + dy)], fill=col, width=thick)
        if y + dy > OUT_H:
            draw.line([(x, y - OUT_H), (x + dx, y + dy - OUT_H)], fill=col, width=thick)
    img.save(out_png, "PNG")
    return out_png


def _make_fog_layer(out_png: Path, seed: int) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _ in range(16):
        rx = rng.randint(int(OUT_W * 0.18), int(OUT_W * 0.36))
        ry = rng.randint(int(OUT_H * 0.05), int(OUT_H * 0.12))
        cx = rng.randint(-rx // 2, OUT_W + rx // 2)
        cy = rng.randint(int(OUT_H * 0.62), int(OUT_H * 0.96))
        a = rng.randint(16, 36)
        tint = (195, 212, 232, a) if rng.random() > 0.28 else (238, 178, 108, min(28, a))
        for shift in (0, -OUT_W, OUT_W):
            draw.ellipse((cx + shift - rx, cy - ry, cx + shift + rx, cy + ry), fill=tint)
    img = img.filter(ImageFilter.GaussianBlur(radius=48))
    img.save(out_png, "PNG")
    return out_png


def _make_fireflies_layer(out_png: Path, count: int, seed: int, max_r: int = 9) -> Path:
    rng = random.Random(seed)
    glow = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    core = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cd = ImageDraw.Draw(core)
    for _ in range(count):
        x = rng.randint(40, OUT_W - 40)
        y = rng.randint(80, OUT_H - 80)
        r = rng.randint(max(4, max_r // 2), max_r)
        ga = rng.randint(75, 165)
        for sy in (0, -OUT_H, OUT_H):
            gd.ellipse((x - r * 3, y + sy - r * 3, x + r * 3, y + sy + r * 3), fill=(255, 198, 86, ga // 2))
            cd.ellipse((x - r, y + sy - r, x + r, y + sy + r), fill=(255, 240, 175, min(245, ga + 70)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=16))
    combined = Image.alpha_composite(glow, core)
    combined.save(out_png, "PNG")
    return out_png


def _make_petals_layer(out_png: Path, count: int, seed: int) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    palette = [
        (255, 242, 224, 175),  # warm jasmine white
        (255, 206, 148, 160),  # marigold gold-peach
        (248, 198, 208, 145),  # soft blush rose
    ]
    for _ in range(count):
        x = rng.randint(0, OUT_W - 1)
        y = rng.randint(0, OUT_H - 1)
        rx = rng.randint(6, 14)
        ry = rng.randint(3, 8)
        col = rng.choice(palette)
        for sy in (0, -OUT_H, OUT_H):
            draw.ellipse((x - rx, y + sy - ry, x + rx, y + sy + ry), fill=col)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    img.save(out_png, "PNG")
    return out_png


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def _render_ambient_rain_wav(out_wav: Path, dur: float = TOTAL_DUR) -> Path:
    """Soft synthesized ambient rain bed (NO copyrighted music) with 1s fade-in and 1.5s fade-out."""
    fade_out_st = max(0.0, dur - 1.5)
    fc = (
        f"anoisesrc=color=pink:amplitude=0.09:duration={dur:.3f}:sample_rate=48000,"
        "highpass=f=240,lowpass=f=2900,volume=0.38[p1];"
        f"anoisesrc=color=brown:amplitude=0.07:duration={dur:.3f}:sample_rate=48000,"
        "lowpass=f=480,volume=0.22[p2];"
        "[p1][p2]amix=inputs=2:duration=first:normalize=0,"
        "pan=stereo|c0=c0|c1=0.96*c0,"
        f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.3f}:d=1.5[aout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-filter_complex", fc,
            "-map", "[aout]",
            "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
            str(out_wav),
        ],
        check=True,
    )
    return out_wav


# ---------------------------------------------------------------------------
# 4. Smooth 3-Beat 15-Second Painterly Animation (0-5 / 5-10 / 10-15s)
# ---------------------------------------------------------------------------
def _render_3beat_base_video(image_path: Path, base_mp4: Path, seed: int) -> Path:
    """
    Smooth 3-beat camera choreography (exact 15.00s, zero captions, zero jitter):
    - 0-5s:   slow zoom-in on the main scene / character silhouette
    - 5-10s:  smooth vertical tilt-up / drift toward glowing window, light, or sky
    - 10-15s: gentle glow hold + warm breathing light + smooth 1s fade-out
    Uses overscaled float crop expressions + 0.50s xfade dissolves for silky 24fps motion.
    """
    work = base_mp4.parent
    beat_d = 5.34  # 3 * 5.34 - 2 * 0.51 = 15.00s exactly
    xf = 0.51
    frames_b = int(round(beat_d * OUT_FPS))

    # Beat 1 (0-5s): slow silky zoom-in (1.00x -> 1.13x) focused slightly low on main subject
    b1 = work / "_beat1.mp4"
    # Pre-upscale to 2x canvas to eliminate zoompan rounding jitter completely
    up_w, up_h = OUT_W * 2, OUT_H * 2
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(image_path),
            "-vf", (
                f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
                f"zoompan=z='1.0+0.13*(on/{frames_b})':x='iw/2-(iw/zoom/2)':"
                f"y='(ih*0.58)-(ih/zoom*0.58)':d={frames_b}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},"
                "setsar=1,format=yuv420p"
            ),
            "-frames:v", str(frames_b),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(b1),
        ],
        check=True,
    )

    # Beat 2 (5-10s): smooth vertical tilt-up / gentle horizontal drift toward glowing window/sky
    b2 = work / "_beat2.mp4"
    pw, ph = int(OUT_W * 1.24), int(OUT_H * 1.24)
    pan_dir = 1.0 if seed % 2 == 0 else -1.0
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{beat_d:.3f}", "-i", str(image_path),
            "-vf", (
                f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
                f"crop={OUT_W}:{OUT_H}:"
                f"x='(iw-{OUT_W})/2 + {pan_dir}*sin(t*0.58)*42':"
                f"y='(ih-{OUT_H})*(0.88 - 0.78*(0.5-0.5*cos(PI*t/{beat_d:.3f})))',"
                "format=yuv420p"
            ),
            "-frames:v", str(frames_b),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(b2),
        ],
        check=True,
    )

    # Beat 3 (10-15s): gentle warm glow hold on upper sky/light + slight breathing drift + 1s fade-out
    b3 = work / "_beat3.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{beat_d:.3f}", "-i", str(image_path),
            "-vf", (
                f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
                f"crop={OUT_W}:{OUT_H}:"
                f"x='(iw-{OUT_W})/2 - {pan_dir}*sin(t*0.42)*26':"
                f"y='(ih-{OUT_H})*(0.14 + 0.10*sin(t*0.55))',"
                "eq=brightness='0.045+0.03*sin(t*1.25)':contrast=1.05:saturation=1.10:eval=frame,"
                "colorbalance=rs=0.04:gs=0.015:bs=-0.03,"
                "format=yuv420p"
            ),
            "-frames:v", str(frames_b),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(b3),
        ],
        check=True,
    )

    # Cross-dissolve Beat 1 -> Beat 2 -> Beat 3 cleanly into exact 15.0s
    off1 = beat_d - xf
    off2 = 2 * (beat_d - xf)
    fade_st = TOTAL_DUR - 1.0
    fc = (
        f"[0:v][1:v]xfade=transition=fade:duration={xf:.3f}:offset={off1:.3f}[m1];"
        f"[m1][2:v]xfade=transition=fade:duration={xf:.3f}:offset={off2:.3f},"
        f"trim=0:{TOTAL_DUR:.3f},setpts=PTS-STARTPTS,"
        f"fade=t=out:st={fade_st:.3f}:d=1.0,"
        "vignette=PI/5.2,format=yuv420p[vout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(b1), "-i", str(b2), "-i", str(b3),
            "-filter_complex", fc,
            "-map", "[vout]",
            "-frames:v", str(int(round(TOTAL_DUR * OUT_FPS))),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            str(base_mp4),
        ],
        check=True,
    )
    return base_mp4


def _fit_agnes_clip_to_15s(agnes_mp4: Path, base_mp4: Path) -> Path:
    """Crop/scale 3:4 Agnes moving clip to 9:16 1080x1920 and fit smoothly to 15.0s with 1s fade-out."""
    raw_d = max(0.5, _probe_duration(agnes_mp4))
    pp = base_mp4.with_name("_agnes_pp.mp4")
    # Smooth ping-pong cycle so a 5s Agnes clip glides effortlessly across 15s without jump cuts
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(agnes_mp4), "-an",
            "-filter_complex",
            f"[0:v]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
            f"fps={OUT_FPS},split=2[f][r];[r]reverse[rev];[f][rev]concat=n=2:v=1:a=0[vout]",
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(pp),
        ],
        check=True,
    )
    fade_st = TOTAL_DUR - 1.0
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1", "-i", str(pp),
            "-vf", (
                f"trim=0:{TOTAL_DUR:.3f},setpts=PTS-STARTPTS,"
                "eq=brightness='0.02*sin(t*1.1)':contrast=1.04:saturation=1.08:eval=frame,"
                f"fade=t=out:st={fade_st:.3f}:d=1.0,vignette=PI/5.2,format=yuv420p"
            ),
            "-frames:v", str(int(round(TOTAL_DUR * OUT_FPS))),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            str(base_mp4),
        ],
        check=True,
    )
    print(f"[agnes-i2v] Fitted {raw_d:.2f}s clip smoothly to {TOTAL_DUR:.1f}s ping-pong base.", flush=True)
    return base_mp4


def composite_particles_and_audio(
    base_mp4: Path,
    rain_wav: Path,
    particles_mode: str,
    seed: int,
    final_mp4: Path,
) -> Path:
    fx_dir = base_mp4.parent / "_fx"
    fx_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[str] = ["-i", str(base_mp4)]
    layers: list[tuple[str, str]] = []  # (path, kind)

    if "rain" in particles_mode:
        rbg = _make_rain_layer(fx_dir / "rain_bg.png", 140, seed + 1, 58, 1)
        rfg = _make_rain_layer(fx_dir / "rain_fg.png", 95, seed + 2, 108, 2)
        layers.append((str(rbg), "rain_bg"))
        layers.append((str(rfg), "rain_fg"))
    if "fog" in particles_mode:
        fog = _make_fog_layer(fx_dir / "fog.png", seed + 3)
        layers.append((str(fog), "fog"))
    if "fireflies" in particles_mode:
        ff1 = _make_fireflies_layer(fx_dir / "ff1.png", 16, seed + 4, 8)
        ff2 = _make_fireflies_layer(fx_dir / "ff2.png", 12, seed + 5, 6)
        layers.append((str(ff1), "ff1"))
        layers.append((str(ff2), "ff2"))
    if "petals" in particles_mode:
        pet = _make_petals_layer(fx_dir / "petals.png", 20, seed + 6)
        layers.append((str(pet), "petals"))

    fc_parts: list[str] = []
    cur = "[0:v]"
    step = 0
    for idx, (lpath, kind) in enumerate(layers, start=1):
        inputs.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{TOTAL_DUR:.3f}", "-i", lpath])
        if kind == "rain_bg":
            fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
            fc_parts.append(f"{cur}[a{idx}]overlay=x='0':y='mod(t*560,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='0':y='mod(t*560,{OUT_H})-{OUT_H}':format=auto[t{step}]")
        elif kind == "rain_fg":
            fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
            fc_parts.append(f"{cur}[a{idx}]overlay=x='0':y='mod(t*1120,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='0':y='mod(t*1120,{OUT_H})-{OUT_H}':format=auto[t{step}]")
        elif kind == "fog":
            fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
            fc_parts.append(f"{cur}[a{idx}]overlay=x='mod(t*42,{OUT_W})':y='0':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='mod(t*42,{OUT_W})-{OUT_W}':y='0':format=auto[t{step}]")
        elif kind == "ff1":
            fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
            fc_parts.append(f"{cur}[a{idx}]overlay=x='sin(t*0.9)*28':y='{OUT_H}-mod(t*58,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='sin(t*0.9)*28':y='-mod(t*58,{OUT_H})':format=auto[t{step}]")
        elif kind == "ff2":
            fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
            fc_parts.append(f"{cur}[a{idx}]overlay=x='cos(t*0.75)*34':y='{OUT_H}-mod(t*42,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='cos(t*0.75)*34':y='-mod(t*42,{OUT_H})':format=auto[t{step}]")
        elif kind == "petals":
            fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
            fc_parts.append(f"{cur}[a{idx}]overlay=x='sin(t*1.2)*38':y='mod(t*95,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='sin(t*1.2)*38':y='mod(t*95,{OUT_H})-{OUT_H}':format=auto[t{step}]")
        cur = f"[t{step}]"
        step += 1

    # Soft fade-out on top of particles too so the entire reel ends cleanly in black at 15.0s
    fade_st = TOTAL_DUR - 1.0
    fc_parts.append(f"{cur}fade=t=out:st={fade_st:.3f}:d=1.0,format=yuv420p[vfinal]")

    audio_idx = len(layers) + 1
    inputs.extend(["-i", str(rain_wav)])

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        *inputs,
        "-filter_complex", ";".join(fc_parts),
        "-map", "[vfinal]", "-map", f"{audio_idx}:a:0",
        "-t", f"{TOTAL_DUR:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True)

    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(final_mp4)],
            text=True,
        )
    )
    vs = next(s for s in probe["streams"] if s["codec_type"] == "video")
    aus = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    vdur = float(vs.get("duration", probe["format"]["duration"]))
    adur = float(aus.get("duration", probe["format"]["duration"]))
    diff = abs(vdur - adur)
    print(
        f"[verify] {final_mp4.name}: {vs['width']}x{vs['height']} @ {vs['r_frame_rate']} | "
        f"video={vdur:.3f}s audio={adur:.3f}s diff={diff:.4f}s | "
        f"size={final_mp4.stat().st_size / (1024 * 1024):.2f} MB",
        flush=True,
    )
    if diff > 0.15:
        raise RuntimeError(f"A/V sync check FAILED: diff={diff:.4f}s")
    return final_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated 15s 2D painterly song-reel generator")
    parser.add_argument("--theme", type=str, default="", help="Optional theme ID override")
    parser.add_argument("--input-image", type=str, default="", help="Optional existing PNG/JPG to animate")
    parser.add_argument("--no-agnes", action="store_true", help="Skip Agnes I2V enhancement and render 3-beat painterly motion directly")
    parser.add_argument("--no-state", action="store_true", help="Do not update state_song_reels.json")
    args = parser.parse_args()

    themes_cfg = load_json(THEMES_FILE)
    if not themes_cfg or not themes_cfg.get("themes"):
        raise FileNotFoundError(f"Missing or empty themes file: {THEMES_FILE}")
    themes: list[dict[str, Any]] = themes_cfg["themes"]
    style_tag = str(themes_cfg.get("style_tag") or "").strip()

    state = load_json(STATE_FILE, {"next_index": 0, "total_runs": 0, "last_theme_id": "", "history": []})
    if args.theme.strip():
        chosen_idx = next((i for i, t in enumerate(themes) if t["id"] == args.theme.strip()), -1)
        if chosen_idx < 0:
            raise ValueError(f"Theme ID not found: {args.theme}")
    else:
        chosen_idx = int(state.get("next_index", 0)) % len(themes)

    theme = themes[chosen_idx]
    date_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    seed = 9000 + int(state.get("total_runs", 0)) * 37 + chosen_idx * 13

    work_dir = OUTPUTS_DIR / "_tmp" / f"{theme['id']}_{date_tag}"
    work_dir.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    kf_png = OUTPUTS_DIR / f"{theme['id']}_{date_tag}.png"
    final_mp4 = OUTPUTS_DIR / f"{theme['id']}_{date_tag}.mp4"

    print(f"[song-reel] Theme {chosen_idx + 1}/{len(themes)}: {theme['title']} (id={theme['id']}, particles={theme['particles']})", flush=True)

    if args.input_image.strip():
        src_img = Path(args.input_image.strip())
        _fit_cover(Image.open(src_img), REF_W, REF_H).save(kf_png, "PNG")
        print(f"[image] Loaded custom input image -> {kf_png.name}", flush=True)
    else:
        generate_painterly_image(theme, style_tag, kf_png, seed)

    base_mp4 = work_dir / "base_15s.mp4"
    agnes_mp4 = work_dir / "agnes_raw.mp4"
    used_backend = "painterly_3beat_2d"
    if not args.no_agnes and os.environ.get("AGNES_API_KEY", "").strip():
        if try_agnes_i2v(kf_png, theme["motion_prompt"], agnes_mp4):
            _fit_agnes_clip_to_15s(agnes_mp4, base_mp4)
            used_backend = "agnes_i2v_plus_particles"
    if used_backend == "painterly_3beat_2d":
        _render_3beat_base_video(kf_png, base_mp4, seed)

    rain_wav = work_dir / "ambient_rain.wav"
    _render_ambient_rain_wav(rain_wav, TOTAL_DUR)

    composite_particles_and_audio(base_mp4, rain_wav, theme["particles"], seed, final_mp4)
    print(f"[song-reel] DONE! backend={used_backend} -> {final_mp4}", flush=True)

    # Remove temporary scratch dir inside outputs/ so artifact stays clean & compact
    import shutil
    shutil.rmtree(OUTPUTS_DIR / "_tmp", ignore_errors=True)

    if not args.no_state:
        next_idx = (chosen_idx + 1) % len(themes)
        history = list(state.get("history") or [])
        history.append({
            "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "theme_id": theme["id"],
            "title": theme["title"],
            "backend": used_backend,
            "file": final_mp4.name,
        })
        state["next_index"] = next_idx
        state["total_runs"] = int(state.get("total_runs", 0)) + 1
        state["last_theme_id"] = theme["id"]
        state["history"] = history[-30:]
        save_json(STATE_FILE, state)
        print(f"[state] Updated {STATE_FILE.name} -> next_index={next_idx} (total_runs={state['total_runs']})", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
