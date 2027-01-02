#!/usr/bin/env python3
"""
Standalone 30-second emotional "Wait Love / One-Sided Love" flat-2D anime reel generator.
STRICT ISOLATION: Zero imports or file access outside series/wait_love_reel/.
- 6 beats x 5.0s = EXACT 30.0s, 1080x1920@24fps, ZERO baked text/subtitles.
- Generates 2 locked flat-2D anime character references FIRST (boy.png, girl.png),
  then generates all 6 song-beat keyframes via agnes-image-2.5-flash i2i refs.
- Tries real AI I2V (Agnes -> HF_TOKEN..HF_TOKEN_5) first when enabled, with smooth
  2-layer parallax rain/dust/petals/fireflies + angle-matched camera choreography fallback.
- Synthesizes a subtle copyright-free ambient rain + soft emotional minor-pad bed
  so any Hindi/Marathi emotional song matches cleanly in Instagram Reels / YouTube Shorts.
"""
from __future__ import annotations

import argparse
import base64
import io
import math
import os
import random
import shutil
import struct
import subprocess
import threading
import time
import urllib.parse
import wave
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFilter

SERIES_DIR = Path(__file__).resolve().parent
REFS_DIR = SERIES_DIR / "assets" / "references"
OUT_DIR = SERIES_DIR / "outputs"

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024
BEAT_SEC = 5.0
XFADE_SEC = 0.45

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
if AGNES_BASE.endswith("/v1"):
    AGNES_BASE = AGNES_BASE[:-3]
AGNES_IMAGE_MODEL = os.environ.get("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip()
AGNES_VIDEO_MODEL = os.environ.get("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash").strip()

STYLE_PREFIX = (
    "flat 2D hand-drawn cel-shaded Indian anime screencap, crisp bold dark ink outlines, "
    "expressive anime eyes, Studio Ghibli and classic anime watercolor background, "
    "flat color blocks, zero 3D shading"
)
NEGATIVE_PROMPT = (
    "3d, 3d render, pixar, disney, cgi, blender, unreal engine, octane render, "
    "glossy plastic skin, photorealistic, realistic photo, semi-realistic, "
    "changed outfits, mismatched faces, duplicate character, extra fingers, text, watermark, captions, logo"
)

CHARACTERS = {
    "boy": (
        "21-year-old gentle Indian young man, muted olive-brown open denim overshirt worn over a plain "
        "charcoal crew-neck t-shirt, dark slate jeans, simple sneakers, neat slightly messy dark black hair, "
        "soft soulful dark anime eyes, quiet wistful expression"
    ),
    "girl": (
        "20-year-old Indian young woman, soft muted lavender cotton kurta with a delicate flowing cream "
        "dupatta draped over her shoulder, cream salwar, flat sandals, long wavy open dark black hair, "
        "tiny bindi, gentle warm smile, bright kind anime eyes"
    ),
}

REF_POSES = {
    "boy": (
        "Solo three-quarter standing portrait facing slightly forward with quiet gentle wistful eyes, "
        "olive-brown open denim overshirt over charcoal tee clearly visible, soft sunlit Indian street café background, "
        "NO other people, NO text"
    ),
    "girl": (
        "Solo three-quarter standing portrait facing slightly forward with warm gentle innocent smile, "
        "soft lavender cotton kurta and cream dupatta clearly visible, sunlit pastel courtyard background, "
        "NO other people, NO text"
    ),
}

# 6 x 5.0s beats designed to match any slow emotional Hindi/Marathi one-sided love ballad
BEATS: list[dict[str, Any]] = [
    {
        "id": "b1_first_sight",
        "title": "First Sight (Intro)",
        "chars": ["boy", "girl"],
        "palette": "warm_golden",
        "fx": "warm_dust",
        "cam": "wide_push",
        "prompt": (
            "Wide warm golden-hour Indian roadside tea-café anime frame. In the foreground side, the boy "
            "freezes gently holding a small glass of chai, eyes wide with quiet wonder looking across the sunlit café "
            "at the girl near the arched window laughing softly with sunlight warming her wavy hair and cream dupatta. "
            "Strictly draw 1 boy and 1 girl only."
        ),
        "motion": (
            "Soft golden dust motes drifting across sunbeams; girl smiling gently tucking wavy hair behind ear, "
            "boy blinking slowly in quiet amazement; subtle slow diagonal camera push-in."
        ),
    },
    {
        "id": "b2_silent_watch",
        "title": "Silent Admirer (Verse 1)",
        "chars": ["boy", "girl"],
        "palette": "warm_golden",
        "fx": "petals",
        "cam": "ots_drift",
        "prompt": (
            "Over-the-shoulder vertical anime frame past the boy's olive-brown overshirt shoulder at a wooden "
            "café table with steaming chai, watching the girl walk softly down a sunlit flower-lined Indian lane "
            "away from him, glowing amber evening light catching her lavender kurta and cream dupatta. "
            "Strictly draw 1 boy and 1 girl only."
        ),
        "motion": (
            "Steaming chai curls drifting gently upward, pink blossom petals floating past, "
            "girl walking softly ahead with swaying dupatta, slow lateral camera drift."
        ),
    },
    {
        "id": "b3_long_wait",
        "title": "The Long Wait (Verse 2)",
        "chars": ["boy"],
        "palette": "stormy_teal",
        "fx": "dust",
        "cam": "pullback",
        "prompt": (
            "Dry calm blue-and-peach twilight vertical anime wide shot at a quiet empty college bus stop bench "
            "beneath one glowing warm amber streetlamp and swaying neem trees (NO rain, completely dry road, clear sky). "
            "The lone boy sits patiently checking his wristwatch then gazing down the peaceful empty golden-lit lane "
            "waiting for someone. Solo boy only, NO umbrella, NO rain, NO other people."
        ),
        "motion": (
            "Soft evening breeze gently swaying tree leaves and hair, tiny warm golden specks drifting past lamp, "
            "boy slowly lowering his watch hand and exhaling softly looking down the quiet empty road; slow pullback."
        ),
    },
    {
        "id": "b4_glass_heartbreak",
        "title": "Heartbreak at Sunset (Pre-Chorus)",
        "chars": ["boy", "girl"],
        "palette": "stormy_teal",
        "fx": "petals",
        "cam": "ecu_creep",
        "prompt": (
            "Poignant dry twilight anime close-up shot framed through a clear café wooden window at sunset "
            "(NO rain, completely dry clear glass, NO droplets). Inside soft evening shadow, the boy's soulful eyes "
            "glisten quietly holding back emotion looking outside; softly blurred beyond the window under glowing golden "
            "bazaar lights, the girl smiles walking cheerfully away out of reach. Strictly draw 1 boy and 1 girl only."
        ),
        "motion": (
            "Gentle evening breeze swaying curtains, soft sunset petals drifting outside window, boy blinking once "
            "with trembling quiet heartbreak as his soft smile fades; gentle tight push-in."
        ),
    },
    {
        "id": "b5_letting_go_chorus",
        "title": "Emotional Climax (Chorus)",
        "chars": ["boy"],
        "palette": "bittersweet_night",
        "fx": "fireflies",
        "cam": "tilt_up",
        "prompt": (
            "Breathtaking dry starry-night vertical anime emotional climax shot on a quiet terrace balcony overlooking "
            "warm glowing distant town lights and a clear deep midnight-blue sky filled with soft stars and crescent moon "
            "(NO rain, completely dry, NO clouds). The boy rests both hands lightly on the balcony railing, looking softly "
            "upward toward the stars with a fragile bittersweet accepting smile and moist eyes as warm golden fireflies rise around him. "
            "Solo boy only, NO other people."
        ),
        "motion": (
            "Warm golden fireflies drifting gently upward under clear starry sky, soft breeze swaying his hair and "
            "overshirt slightly, boy tilting head softly upward blinking with peaceful bittersweet smile; slow tilt-up."
        ),
    },
    {
        "id": "b6_empty_bench_outro",
        "title": "Endless Wait (Outro)",
        "chars": ["boy"],
        "palette": "bittersweet_night",
        "fx": "fireflies",
        "cam": "fade_out_pull",
        "prompt": (
            "Poetic quiet clear-night vertical anime wide frame looking down a peaceful dry lantern-lit campus lane "
            "under glowing stars (NO rain, completely dry pavement, NO umbrella). In the foreground rests an empty wooden "
            "bench with a cooling glass of chai; farther down the serene golden-lit path, the boy's lone silhouette walks "
            "calmly away into soft twilight mist with tiny glowing fireflies drifting near the trees. Solo boy silhouette only."
        ),
        "motion": (
            "Gentle golden fireflies floating softly around glowing lantern, lone silhouette walking calmly deeper "
            "into peaceful starlit distance, slow quiet pull-back fading peacefully."
        ),
    },
]

YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def load_agnes_keys() -> list[str]:
    keys: list[str] = []
    for name in ("AGNES_API_KEY", "AGNES_API_KEY_2", "AGNES_API_KEY_3"):
        val = os.environ.get(name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def load_hf_tokens() -> list[str]:
    tokens: list[str] = []
    for name in ("HF_TOKEN", "HF_TOKEN_2", "HF_TOKEN_3", "HF_TOKEN_4", "HF_TOKEN_5"):
        val = os.environ.get(name, "").strip()
        if val and val not in tokens:
            tokens.append(val)
    return tokens


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src = img.convert("RGB")
    sw, sh = src.size
    scale = max(target_w / sw, target_h / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - target_w) // 2)
    top = max(0, (nh - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h))


def _png_to_data_uri(path: Path, max_side: int = 1024) -> str:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _call_with_timeout(fn, timeout_sec: float):
    res: dict[str, Any] = {}
    err: dict[str, BaseException] = {}

    def _run():
        try:
            res["val"] = fn()
        except BaseException as exc:
            err["exc"] = exc

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=timeout_sec)
    if th.is_alive():
        raise TimeoutError(f"Timed out after {timeout_sec:.0f}s")
    if "exc" in err:
        raise err["exc"]
    return res["val"]


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


# ---------------------------------------------------------------------------
# 1. Image Generation (Agnes 2.5 Flash primary, locked i2i refs)
# ---------------------------------------------------------------------------
def generate_image_agnes(prompt: str, out_path: Path, keys: list[str], ref_images: list[Path] | None = None) -> bool:
    if not keys:
        return False
    url = f"{AGNES_BASE}/v1/images/generations"
    full_prompt = f"{STYLE_PREFIX}. {prompt} No text, no watermark. Avoid: {NEGATIVE_PROMPT}."
    uris = [_png_to_data_uri(p) for p in (ref_images or [])[:2] if p.exists()]
    payloads: list[dict[str, Any]] = []
    if uris:
        payloads.append({
            "model": AGNES_IMAGE_MODEL,
            "prompt": full_prompt,
            "size": "1K",
            "ratio": "3:4",
            "extra_body": {"image": uris, "response_format": "url"},
        })
    payloads.append({
        "model": AGNES_IMAGE_MODEL,
        "prompt": full_prompt,
        "size": f"{REF_W}x{REF_H}",
        "n": 1,
    })

    for payload in payloads:
        tag = f"i2i:{len(uris)}ref" if "extra_body" in payload else "t2i"
        for idx, key in enumerate(keys):
            try:
                r = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=(20, 140),
                )
                if r.status_code == 200:
                    items = r.json().get("data") or []
                    if items:
                        img_url = str(items[0].get("url") or "").strip()
                        b64 = str(items[0].get("b64_json") or "").strip()
                        raw = b""
                        if img_url.startswith(("http://", "https://")):
                            dl = requests.get(img_url, timeout=(20, 90))
                            if dl.status_code == 200:
                                raw = dl.content
                        elif b64:
                            raw = base64.b64decode(b64)
                        if len(raw) > 12_000:
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                            print(f"[image] Agnes ({tag}, key#{idx+1}) -> {out_path.name}", flush=True)
                            return True
                print(f"[image] Agnes ({tag}) key#{idx+1} HTTP {r.status_code}: {r.text[:180]}", flush=True)
            except Exception as exc:
                print(f"[image] Agnes ({tag}) key#{idx+1} error: {str(exc)[:160]}", flush=True)
    return False


def generate_image_fallback(prompt: str, out_path: Path, seed: int) -> None:
    acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tok = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    full_prompt = f"{STYLE_PREFIX}. {prompt} No text, no watermark."
    if acct and tok:
        try:
            r = requests.post(
                f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/black-forest-labs/flux-1-schnell",
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                json={"prompt": full_prompt, "negative_prompt": NEGATIVE_PROMPT, "steps": 6},
                timeout=(15, 60),
            )
            if r.status_code == 200:
                b64 = (r.json().get("result") or {}).get("image")
                if b64:
                    _fit_cover(Image.open(io.BytesIO(base64.b64decode(b64))), REF_W, REF_H).save(out_path, "PNG")
                    print(f"[image] Cloudflare -> {out_path.name}", flush=True)
                    return
        except Exception as exc:
            print(f"[image] Cloudflare error: {str(exc)[:140]}", flush=True)

    q = urllib.parse.quote(full_prompt[:900], safe="")
    neg = urllib.parse.quote(NEGATIVE_PROMPT, safe="")
    headers = {"User-Agent": "wait-love-reel/1.0"}
    pkey = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    if pkey:
        headers["Authorization"] = f"Bearer {pkey}"
    r = requests.get(
        f"https://image.pollinations.ai/prompt/{q}?width={REF_W}&height={REF_H}&model=flux-anime&guidance=8.5&negative_prompt={neg}&seed={seed}&nologo=true",
        headers=headers,
        timeout=(15, 60),
    )
    if r.status_code == 200 and len(r.content) > 15_000:
        _fit_cover(Image.open(io.BytesIO(r.content)), REF_W, REF_H).save(out_path, "PNG")
        print(f"[image] Pollinations -> {out_path.name}", flush=True)
        return
    raise RuntimeError(f"All image providers failed for {out_path.name}")


# ---------------------------------------------------------------------------
# 2. Optional Real AI Video (HF ZeroGPU ltx-video-distilled, Agnes I2V)
# ---------------------------------------------------------------------------
_EXHAUSTED_HF: set[int] = set()


def _try_hf_i2v(image_path: Path, motion_prompt: str, out_mp4: Path, hf_tokens: list[str]) -> str | None:
    if not hf_tokens:
        return None
    active = [i for i in range(len(hf_tokens)) if i not in _EXHAUSTED_HF]
    if not active:
        return None
    from gradio_client import Client, handle_file

    prompt = (
        "Keep exact faces, hairstyles, and clothing strictly identical to the starting anime frame. "
        f"{motion_prompt}"
    )
    neg = "static picture, 3d render, pixar, cgi, blurry, distorted face, text, watermark, changed clothes"
    for idx in active:
        tok = hf_tokens[idx]
        try:
            print(f"[HF#{idx+1}] Trying Lightricks/ltx-video-distilled (4.0s)...", flush=True)
            client = Client("Lightricks/ltx-video-distilled", token=tok)
            res = _call_with_timeout(
                lambda: client.predict(
                    prompt=prompt,
                    negative_prompt=neg,
                    input_image_filepath=handle_file(str(image_path)),
                    input_video_filepath=None,
                    height_ui=704,
                    width_ui=512,
                    mode="image-to-video",
                    duration_ui=4.0,
                    ui_frames_to_use=9,
                    seed_ui=42,
                    randomize_seed=True,
                    ui_guidance_scale=1.0,
                    improve_texture_flag=True,
                    api_name="/image_to_video",
                ),
                timeout_sec=240.0,
            )
            vid = res[0] if isinstance(res, (list, tuple)) else res
            if isinstance(vid, dict):
                vid = vid.get("video") or vid.get("path") or vid.get("url")
            if not vid:
                raise RuntimeError(f"Empty HF result: {str(res)[:160]}")
            if str(vid).startswith(("http://", "https://")):
                r = requests.get(str(vid), timeout=(20, 90))
                r.raise_for_status()
                out_mp4.write_bytes(r.content)
            else:
                shutil.copy2(str(vid), out_mp4)
            if out_mp4.exists() and out_mp4.stat().st_size > 25_000:
                print(f"[HF#{idx+1}] SUCCESS -> {out_mp4.name} ({out_mp4.stat().st_size//1024} KB)", flush=True)
                return "hf_ltx_video_distilled"
        except Exception as exc:
            msg = str(exc)
            print(f"[HF#{idx+1}] skipped: {msg[:180]}", flush=True)
            if "quota" in msg.lower() or "exceeded your free" in msg.lower():
                _EXHAUSTED_HF.add(idx)
    return None


# ---------------------------------------------------------------------------
# 3. Emotional 2-Layer Parallax FX & Camera Choreography (Exact 5.0s Beats)
# ---------------------------------------------------------------------------
def _make_rain_layer(out_png: Path, seed: int, count: int, width_px: int, alpha_rng: tuple[int, int], len_rng: tuple[int, int]) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(count):
        x = rng.randint(0, OUT_W - 1)
        y = rng.randint(0, OUT_H - 1)
        ln = rng.randint(*len_rng)
        dx = -int(ln * 0.17)
        col = (205, 228, 255, rng.randint(*alpha_rng))
        for sy in (0, -OUT_H, OUT_H):
            d.line([(x, y + sy), (x + dx, y + sy + ln)], fill=col, width=width_px)
    img.save(out_png, "PNG")
    return out_png


def _make_dust_or_fireflies(out_png: Path, seed: int, count: int = 28) -> Path:
    rng = random.Random(seed)
    glow = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    core = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    gd, cd = ImageDraw.Draw(glow), ImageDraw.Draw(core)
    for _ in range(count):
        x = rng.randint(40, OUT_W - 40)
        y = rng.randint(50, OUT_H - 50)
        r = rng.randint(3, 8)
        a = rng.randint(70, 145)
        for sy in (0, -OUT_H, OUT_H):
            gd.ellipse((x - r * 3, y + sy - r * 3, x + r * 3, y + sy + r * 3), fill=(255, 206, 108, a // 2))
            cd.ellipse((x - r, y + sy - r, x + r, y + sy + r), fill=(255, 245, 200, min(230, a + 60)))
    Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=12)), core).save(out_png, "PNG")
    return out_png


def _make_petals(out_png: Path, seed: int, count: int = 24) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cols = [(255, 198, 214, 160), (255, 224, 196, 145), (242, 180, 228, 150)]
    for _ in range(count):
        x, y = rng.randint(0, OUT_W - 1), rng.randint(0, OUT_H - 1)
        rx, ry = rng.randint(6, 13), rng.randint(3, 7)
        c = rng.choice(cols)
        for sy in (0, -OUT_H, OUT_H):
            d.ellipse((x - rx, y + sy - ry, x + rx, y + sy + ry), fill=c)
    img.save(out_png, "PNG")
    return out_png


def _palette_grade(palette: str) -> str:
    if palette == "warm_golden":
        return "eq=brightness='0.015+0.008*sin(t*1.1)':contrast=1.05:saturation=1.08:eval=frame,colorbalance=rs=0.05:gs=0.01:bs=-0.04:rh=0.06:gh=0.02:bh=-0.03,vignette=PI/5.6"
    if palette == "stormy_teal":
        return "eq=brightness=-0.03:contrast=1.08:saturation=0.84,colorbalance=rs=-0.05:gs=0.00:bs=0.08:rm=-0.02:gm=0.01:bm=0.05,vignette=PI/4.2"
    return "eq=brightness='-0.02+0.012*sin(t*0.9)':contrast=1.10:saturation=0.92:eval=frame,colorbalance=rs=-0.04:gs=-0.01:bs=0.07:rh=0.06:gh=0.02:bh=-0.02,vignette=PI/4.0"


def apply_beat_fx(src_path: Path, is_video: bool, beat: dict[str, Any], idx: int, dur: float, out_mp4: Path) -> None:
    frames = max(48, int(round(dur * OUT_FPS)))
    up_w, up_h = OUT_W * 2, OUT_H * 2
    pw, ph = int(OUT_W * 1.22), int(OUT_H * 1.22)
    cam = beat["cam"]
    fx = beat["fx"]
    grade = _palette_grade(beat["palette"])

    zp_d = 1 if is_video else frames
    use_loop = False
    if cam == "wide_push":
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.0+0.13*(0.5-0.5*cos(PI*on/{frames}))':x='iw*0.46-iw/zoom*0.46+on*0.24':y='ih*0.48-ih/zoom*0.48':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )
    elif cam == "ots_drift":
        use_loop = not is_video
        cam_vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})*(0.18+0.64*(0.5-0.5*cos(PI*t/{dur:.3f})))':y='(ih-{OUT_H})*(0.42+0.04*sin(t*1.0))'"
        )
    elif cam == "ecu_creep":
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.02+0.14*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.42-ih/zoom*0.42':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )
    elif cam == "tilt_up":
        use_loop = not is_video
        cam_vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})/2':y='(ih-{OUT_H})*(0.84-0.66*(0.5-0.5*cos(PI*t/{dur:.3f})))'"
        )
    else:  # pullback / fade_out_pull
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.15-0.13*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.48-ih/zoom*0.48':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if is_video:
        raw_d = max(0.5, _probe_duration(src_path))
        stretch = dur / raw_d
        cmd.extend(["-i", str(src_path)])
        cam_vf = f"setpts={stretch:.4f}*PTS,{cam_vf}"
    else:
        if use_loop:
            cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(src_path)])
        else:
            cmd.extend(["-i", str(src_path)])

    tmp_ov: list[Path] = []
    if fx == "rain":
        rbg = out_mp4.with_name(f"{out_mp4.stem}_rbg.png")
        rfg = out_mp4.with_name(f"{out_mp4.stem}_rfg.png")
        _make_rain_layer(rbg, 3100 + idx * 17, 115, 1, (48, 92), (38, 90))
        _make_rain_layer(rfg, 3200 + idx * 29, 70, 3, (80, 145), (80, 160))
        tmp_ov.extend([rbg, rfg])
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(rbg)])
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(rfg)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[rb1][rb2];"
            f"[2:v]format=rgba,split=2[rf1][rf2];"
            f"[bg][rb1]overlay=x='0':y='mod(t*760,{OUT_H})':format=auto[l1];"
            f"[l1][rb2]overlay=x='0':y='mod(t*760,{OUT_H})-{OUT_H}':format=auto[l2];"
            f"[l2][rf1]overlay=x='0':y='mod(t*1300,{OUT_H})':format=auto[l3];"
            f"[l3][rf2]overlay=x='0':y='mod(t*1300,{OUT_H})-{OUT_H}':format=auto,format=yuv420p[vout]"
        )
    elif fx == "rain_fireflies":
        rbg = out_mp4.with_name(f"{out_mp4.stem}_rbg.png")
        ff = out_mp4.with_name(f"{out_mp4.stem}_ff.png")
        _make_rain_layer(rbg, 3300 + idx * 19, 100, 2, (55, 115), (48, 120))
        _make_dust_or_fireflies(ff, 3400 + idx * 31, 22)
        tmp_ov.extend([rbg, ff])
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(rbg)])
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(ff)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[r1][r2];"
            f"[2:v]format=rgba,split=2[f1][f2];"
            f"[bg][r1]overlay=x='0':y='mod(t*1050,{OUT_H})':format=auto[l1];"
            f"[l1][r2]overlay=x='0':y='mod(t*1050,{OUT_H})-{OUT_H}':format=auto[l2];"
            f"[l2][f1]overlay=x='sin(t*0.9)*28':y='{OUT_H}-mod(t*52,{OUT_H})':format=auto[l3];"
            f"[l3][f2]overlay=x='sin(t*0.9)*28':y='-mod(t*52,{OUT_H})':format=auto,format=yuv420p[vout]"
        )
    elif fx == "petals":
        pt = out_mp4.with_name(f"{out_mp4.stem}_pt.png")
        _make_petals(pt, 3500 + idx * 37, 26)
        tmp_ov.append(pt)
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(pt)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[p1][p2];"
            f"[bg][p1]overlay=x='sin(t*1.1)*32':y='mod(t*84,{OUT_H})':format=auto[l1];"
            f"[l1][p2]overlay=x='sin(t*1.1)*32':y='mod(t*84,{OUT_H})-{OUT_H}':format=auto,format=yuv420p[vout]"
        )
    else:  # warm_dust
        ds = out_mp4.with_name(f"{out_mp4.stem}_ds.png")
        _make_dust_or_fireflies(ds, 3600 + idx * 41, 32)
        tmp_ov.append(ds)
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(ds)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[d1][d2];"
            f"[bg][d1]overlay=x='sin(t*0.8)*26':y='{OUT_H}-mod(t*44,{OUT_H})':format=auto[l1];"
            f"[l1][d2]overlay=x='sin(t*0.8)*26':y='-mod(t*44,{OUT_H})':format=auto,format=yuv420p[vout]"
        )

    cmd.extend([
        "-filter_complex", fc,
        "-map", "[vout]",
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)
    for p in tmp_ov:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Copyright-Free Emotional Ambient Bed (Soft Rain + Warm Minor Chord Pad)
# ---------------------------------------------------------------------------
def synthesize_emotional_bed(out_wav: Path, total_sec: float = 30.0) -> Path:
    sr = 48000
    n = int(sr * total_sec)
    # Slow heartbreaking A-minor -> F -> C -> G -> Am -> F progression (5s per beat!)
    chords = [
        (220.00, 261.63, 329.63),  # Am  (0-5s)
        (174.61, 220.00, 261.63),  # F   (5-10s)
        (196.00, 246.94, 293.66),  # G   (10-15s)
        (164.81, 196.00, 246.94),  # Em  (15-20s)
        (174.61, 220.00, 261.63),  # F   (20-25s)
        (220.00, 261.63, 329.63),  # Am  (25-30s)
    ]
    pad_wav = out_wav.with_name("_pad.wav")
    rng = random.Random(42)
    buf = bytearray()
    for i in range(n):
        t = i / sr
        c_idx = min(len(chords) - 1, int(t // 5.0))
        local_t = t - c_idx * 5.0
        # Gentle swell envelope inside each 5s beat
        env = math.sin(math.pi * min(1.0, local_t / 5.0)) ** 0.55
        if t < 1.2:
            env *= t / 1.2
        if t > total_sec - 2.0:
            env *= max(0.0, (total_sec - t) / 2.0)
        f1, f2, f3 = chords[c_idx]
        sig = (
            0.40 * math.sin(2.0 * math.pi * f1 * t)
            + 0.30 * math.sin(2.0 * math.pi * f2 * t)
            + 0.22 * math.sin(2.0 * math.pi * f3 * t)
            + 0.14 * math.sin(2.0 * math.pi * (f1 * 0.5) * t)
        )
        # Soft piano-like chime pluck on beat start (subtle, zero vocal clash, zero rain)
        pluck = math.exp(-local_t * 2.2) * 0.24 * math.sin(2.0 * math.pi * (f3 * 2.0) * t)
        s = max(-0.85, min(0.85, (sig * env * 0.20 + pluck * 0.16)))
        val = int(s * 32767)
        buf.extend(struct.pack("<hh", val, val))
    with wave.open(str(pad_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    # Smooth low-pass on rain/pad for warm velvet movie feel
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(pad_wav),
            "-af", "lowpass=f=1800,aresample=48000,loudnorm=I=-19:TP=-2.0:LRA=9",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    pad_wav.unlink(missing_ok=True)
    return out_wav


def assemble_30s_reel(beat_clips: list[Path], out_mp4: Path) -> Path:
    work = out_mp4.parent / "_tmp_wl"
    work.mkdir(parents=True, exist_ok=True)
    # Cross-dissolve 6 clips -> exact 30.0s (each input padded by XFADE_SEC except last)
    n = len(beat_clips)
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for c in beat_clips:
        cmd.extend(["-i", str(c)])

    bed_wav = work / "emotional_bed.wav"
    synthesize_emotional_bed(bed_wav, total_sec=30.0)
    cmd.extend(["-i", str(bed_wav)])

    vf_parts = []
    for i in range(n):
        vf_parts.append(f"[{i}:v]format=yuv420p,fps={OUT_FPS},setsar=1[v{i}]")
    prev = "v0"
    # Each clip duration is BEAT_SEC + XFADE_SEC (last clip BEAT_SEC), so offsets land cleanly at 5, 10, 15, 20, 25s!
    for i in range(1, n):
        nxt = f"vx{i}"
        offset = BEAT_SEC * i
        vf_parts.append(f"[{prev}][v{i}]xfade=transition=fade:duration={XFADE_SEC:.2f}:offset={offset:.2f}[{nxt}]")
        prev = nxt
    vf_parts.append(f"[{prev}]fade=t=in:st=0:d=0.6,fade=t=out:st=28.3:d=1.7,format=yuv420p[vout]")

    cmd.extend([
        "-filter_complex", ";".join(vf_parts),
        "-map", "[vout]", "-map", f"{n}:a:0",
        "-t", "30.000",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)
    shutil.rmtree(work, ignore_errors=True)
    print(f"[assemble] READY -> {out_mp4.name} ({_probe_duration(out_mp4):.2f}s, {out_mp4.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    return out_mp4


def upload_to_youtube(video_path: Path, privacy: str) -> str:
    token_raw = os.environ.get("YT_TOKEN_JSON", "").strip()
    if not token_raw:
        raise RuntimeError("YT_TOKEN_JSON missing.")
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = Credentials.from_authorized_user_info(json_loads_safe(token_raw), YT_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    body = {
        "snippet": {
            "title": "इंतज़ार… एकतरफ़ा प्यार 💔✨ | Wait Love 2D Anime #Shorts #EmotionalSong #OneSidedLove",
            "description": (
                "पहली नज़र से लेकर तारों भरी ख़ामोश रात तक — कुछ इंतज़ार कभी ख़त्म नहीं होते। 💔✨\n"
                "Attach your favourite emotional Hindi/Marathi song on Reels/Shorts!\n\n"
                "#Shorts #OneSidedLove #WaitLove #EmotionalStatus #2DAnime #Heartbreak #HindiSadSong #ReelsIndia"
            ),
            "tags": ["Shorts", "OneSidedLove", "WaitLove", "2DAnime", "Emotional", "Heartbreak", "StarryNight", "HindiReels"],
            "categoryId": "24",
        },
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }
    req = yt.videos().insert(
        part="snippet,status",
        body=body,
        media_body=MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4"),
    )
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    url = f"https://youtube.com/shorts/{resp['id']}"
    print(f"WAIT_LOVE_YOUTUBE_URL={url}", flush=True)
    return url


def json_loads_safe(s: str) -> dict[str, Any]:
    import json
    return json.loads(s)


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone 30s Wait Love / One-Sided Love 2D Anime Reel")
    parser.add_argument("--privacy", choices=["unlisted", "public", "private"], default="unlisted")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--use-hf", action="store_true", help="Try HF ZeroGPU real AI clips before 2D FX")
    args = parser.parse_args()

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agnes_keys = load_agnes_keys()
    hf_tokens = load_hf_tokens() if args.use_hf else []

    # 1. Permanent locked solo references for this standalone reel
    for idx, cid in enumerate(("boy", "girl")):
        rp = REFS_DIR / f"{cid}.png"
        if rp.exists() and rp.stat().st_size > 15_000:
            print(f"[refs] Reusing {rp.name}", flush=True)
            continue
        p = f"Character design reference portrait of {CHARACTERS[cid]}. {REF_POSES[cid]}."
        if not generate_image_agnes(p, rp, agnes_keys):
            generate_image_fallback(p, rp, 8100 + idx * 17)

    # 2. Generate 6 song-matched locked keyframes + beat clips
    beat_clips: list[Path] = []
    used_backends: list[str] = []
    for idx, beat in enumerate(BEATS):
        kf = OUT_DIR / f"{beat['id']}.png"
        if kf.exists() and kf.stat().st_size > 15_000:
            print(f"[image] Reusing {kf.name}", flush=True)
        else:
            ref_files = [REFS_DIR / f"{c}.png" for c in beat["chars"]]
            lock_txt = " | ".join(CHARACTERS[c] for c in beat["chars"])
            full = (
                f"LOCKED CHARACTERS (MATCH FACES/HAIRSTYLES/OUTFITS FROM {[r.name for r in ref_files]}): {lock_txt}. "
                f"SCENE: {beat['prompt']}"
            )
            if not generate_image_agnes(full, kf, agnes_keys, ref_images=ref_files):
                generate_image_fallback(full, kf, 8200 + idx * 29)

        dur = BEAT_SEC + (XFADE_SEC if idx < len(BEATS) - 1 else 0.0)
        raw_ai = OUT_DIR / f"{beat['id']}_ai.mp4"
        clip = OUT_DIR / f"{beat['id']}.mp4"
        bname = None
        if args.use_hf and hf_tokens:
            bname = _try_hf_i2v(kf, beat["motion"], raw_ai, hf_tokens)
        if bname and raw_ai.exists():
            apply_beat_fx(raw_ai, True, beat, idx, dur, clip)
            raw_ai.unlink(missing_ok=True)
            used_backends.append(bname)
        else:
            apply_beat_fx(kf, False, beat, idx, dur, clip)
            used_backends.append(f"2d_fx_{beat['fx']}")
        print(f"[beat {idx+1}/6] {beat['title']} | backend={used_backends[-1]} | dur={dur:.2f}s", flush=True)
        beat_clips.append(clip)

    final_mp4 = OUT_DIR / "wait_love_30s.mp4"
    print(f"[wait-love] Backends: {used_backends}", flush=True)
    assemble_30s_reel(beat_clips, final_mp4)

    if not args.skip_upload:
        upload_to_youtube(final_mp4, args.privacy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
