#!/usr/bin/env python3
"""
Standalone 30-second emotional "Sun Mere Humsafar (Sad)" flat-2D anime reel generator.
STRICT ISOLATION: Zero imports or file access outside series/humsafar_sad_reel/.
- 6 beats x 5.0s = EXACT 30.00s, 1080x1920@24fps, ZERO baked text, ZERO rain/umbrellas.
- Designed specifically for 'Sun Mere Humsafar (Sad / Slowed + Reverb)' on Reels/Shorts.
- Generates 2 permanent locked solo references (boy.png, girl.png) first, then 6 locked keyframes.
- Tries real AI I2V (HF ZeroGPU ltx-video-distilled across HF_TOKEN..HF_TOKEN_5) first,
  falling back smoothly to dry sunset dust, petals, twilight fireflies & camera choreography.
- Synthesizes a subtle copyright-free slow sad acoustic/minor-chord bed (ZERO rain hiss!).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import shutil
import struct
import subprocess
import threading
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

STYLE_PREFIX = (
    "flat 2D hand-drawn cel-shaded Indian anime screencap, crisp bold dark ink outlines, "
    "expressive anime eyes, Studio Ghibli and classic anime watercolor background, "
    "flat color blocks, zero 3D shading"
)
NEGATIVE_PROMPT = (
    "rain, umbrella, wet road, droplets, floating particles, floating dots, dust motes, petals, "
    "fireflies, glowing orbs, sparkles, confetti, 3d, 3d render, pixar, disney, cgi, blender, "
    "unreal engine, octane render, glossy plastic skin, photorealistic, realistic photo, "
    "semi-realistic, changed outfits, mismatched faces, duplicate character, twin, extra person, "
    "extra fingers, text, watermark, captions, logo"
)

CHARACTERS = {
    "boy": (
        "22-year-old gentle Indian young man, muted navy-blue knit crewneck sweater with a crisp white shirt collar "
        "peeking out neatly, warm beige chino trousers, dark brown loafers, neat slightly wavy dark black hair, "
        "soulful expressive dark anime eyes"
    ),
    "girl": (
        "21-year-old Indian young woman, soft sage-green cotton anarkali kurta with a delicate ivory dupatta "
        "draped over her shoulder, ivory salwar, tiny pearl earrings, long straight open dark brown hair, "
        "tiny bindi, warm nostalgic gentle smile"
    ),
}

REF_POSES = {
    "boy": (
        "Solo three-quarter standing portrait facing slightly forward with gentle emotional eyes, "
        "navy-blue knit sweater over white collar clearly visible, warm golden evening courtyard background, "
        "NO other people, NO rain, NO text"
    ),
    "girl": (
        "Solo three-quarter standing portrait facing slightly forward with sweet nostalgic gentle smile, "
        "soft sage-green kurta and ivory dupatta clearly visible, sunlit pastel terrace background, "
        "NO other people, NO rain, NO text"
    ),
}

## Exact 6 x 5.0s beats synced to 'Sun Mere Humsafar (Sad / Slowed + Reverb)' — ZERO rain, ZERO floating particles!
BEATS: list[dict[str, Any]] = [
    {
        "id": "b1_sun_mere_humsafar",
        "title": "Memory Intro — 'Sun Mere Humsafar...'",
        "chars": ["boy", "girl"],
        "palette": "warm_golden",
        "cam": "wide_push",
        "prompt": (
            "Warm golden-hour memory anime wide shot on a dry breezy hilltop terrace overlooking distant hills "
            "(NO rain, NO floating dots, NO sparkles, clear glowing peach-gold sky). The boy and girl stand close smiling warmly together, "
            "gentle breeze softly lifting her ivory dupatta and wavy hair. STRICT COUNT: Draw EXACTLY 1 boy and 1 girl."
        ),
        "motion": (
            "Clean clear air with ZERO floating particles. Girl smiling shyly looking at him as her dupatta sways softly, "
            "boy smiling warmly back blinking gently; smooth slow diagonal push-in."
        ),
    },
    {
        "id": "b2_kya_tujhe_khabar",
        "title": "Memory Verse — 'Kya Tujhe Itni Si Bhi Khabar...'",
        "chars": ["boy", "girl"],
        "palette": "warm_golden",
        "cam": "ots_drift",
        "prompt": (
            "Romantic dry sunset vertical anime close-medium shot near a clean stone balcony railing "
            "(NO rain, NO petals, NO floating dots, glowing amber dusk light). Gentle boy gazes tenderly at the girl beside him "
            "as she rests her chin lightly smiling out at the glowing orange horizon, their hands touching gently on the railing. "
            "STRICT COUNT: Draw EXACTLY 1 boy and 1 girl."
        ),
        "motion": (
            "Clean clear sunset air with ZERO floating particles. Gentle breeze stirring hair, "
            "boy blinking tenderly watching her soft smile; slow lateral camera drift."
        ),
    },
    {
        "id": "b3_empty_chair",
        "title": "Reality Shift — 'Ki Teri Saansein Chalti Jidhar...'",
        "chars": ["boy"],
        "palette": "melancholy_blue",
        "cam": "pullback",
        "prompt": (
            "Heartbreaking dry twilight vertical anime wide shot inside a quiet shadowed room beside an open "
            "balcony doorway with pale blowing curtains (NO rain, NO floating dust, clear cool dusk sky outside). "
            "The lone boy sits silently at a small wooden table staring sadly at an empty chair across from him "
            "beside two untouched cooling cups of tea. STRICT COUNT: Solo 1 boy ONLY, NO other people."
        ),
        "motion": (
            "Clean quiet room air with ZERO floating particles. Pale curtains billowing softly in cool evening breeze, "
            "boy slowly lowering his gaze silently; slow quiet camera pull-back."
        ),
    },
    {
        "id": "b4_keepsake_photo",
        "title": "Tearful Recall — 'Rahunga Bas Wahin Umr Bhar...'",
        "chars": ["boy"],
        "palette": "melancholy_blue",
        "cam": "ecu_creep",
        "prompt": (
            "Poignant dry night vertical anime close-up shot lit softly by a warm dim bedside lamp against cool blue shadows "
            "(NO rain, NO floating dust, NO sparkles). The boy looks down with glistening emotional eyes holding a small "
            "blank-white-bordered printed photo close to his chest (NO readable text, solo boy only). "
            "Clean empty wall and closed curtains behind him. STRICT COUNT: Solo 1 boy ONLY, NO other people, NO distant silhouette."
        ),
        "motion": (
            "Clean air with ZERO floating particles. Single glistening tear shimmering in warm lamp glow as boy blinks slowly "
            "closing his eyes briefly in deep longing; soft gentle push-in toward his emotional face."
        ),
    },
    {
        "id": "b5_starry_chorus",
        "title": "Emotional Peak — 'Jitni Haseen Ye Mulakatein...'",
        "chars": ["boy"],
        "palette": "starry_night",
        "cam": "tilt_up",
        "prompt": (
            "Breathtaking dry starry-night vertical anime climax shot on the SAME quiet hilltop terrace now beneath "
            "a vast clear midnight-blue sky with soft distant stars and a glowing crescent moon (NO rain, NO fireflies, NO floating glowing orbs). "
            "The lone boy stands peacefully near the empty railing looking up at the moon with a fragile bittersweet tear-smile "
            "and glistening eyes. Completely empty terrace behind him. STRICT COUNT: Solo 1 boy ONLY, NO other people, NO background silhouette."
        ),
        "motion": (
            "Clean clear night air with ZERO floating particles or orbs. Gentle night breeze ruffling his hair, "
            "boy exhaling peacefully with bittersweet smile blinking toward the moon; slow smooth tilt-up."
        ),
    },
    {
        "id": "b6_empty_bench_outro",
        "title": "Fade Out — 'Tere Bina Adhoora Hoon...'",
        "chars": ["boy"],
        "palette": "starry_night",
        "cam": "fade_out_pull",
        "prompt": (
            "Poetic silent night vertical anime wide shot from behind looking at the quiet hilltop wooden bench "
            "under one warm glowing streetlamp and clear dark blue sky (NO rain, NO fireflies, NO floating dots, dry stone path). "
            "The lone boy's back-view silhouette sits calmly on the left side leaving the right side of the bench completely empty. "
            "Empty dark horizon ahead. STRICT COUNT: Solo 1 boy silhouette ONLY, ZERO other people or silhouettes anywhere in frame."
        ),
        "motion": (
            "Clean still night air with ZERO floating particles. Warm lamp light glowing steadily over empty bench, "
            "lone silhouette sitting calmly as camera slowly pulls back fading into peaceful dark silence."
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


def generate_image_agnes(prompt: str, out_path: Path, keys: list[str], ref_images: list[Path] | None = None) -> bool:
    if not keys:
        return False
    url = f"{AGNES_BASE}/v1/images/generations"
    full_prompt = f"{STYLE_PREFIX}. {prompt} No rain, no text, no watermark. Avoid: {NEGATIVE_PROMPT}."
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
    full_prompt = f"{STYLE_PREFIX}. {prompt} No rain, no text, no watermark."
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
    headers = {"User-Agent": "humsafar-sad-reel/1.0"}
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
    neg = "rain, umbrella, static picture, 3d render, pixar, cgi, blurry, distorted face, text, watermark"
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


def _make_glow_particles(out_png: Path, seed: int, count: int = 28) -> Path:
    rng = random.Random(seed)
    glow = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    core = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    gd, cd = ImageDraw.Draw(glow), ImageDraw.Draw(core)
    for _ in range(count):
        x, y = rng.randint(40, OUT_W - 40), rng.randint(50, OUT_H - 50)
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
    cols = [(255, 205, 198, 155), (255, 232, 200, 145), (240, 188, 212, 150)]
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
    if palette == "melancholy_blue":
        return "eq=brightness=-0.03:contrast=1.07:saturation=0.80,colorbalance=rs=-0.05:gs=-0.01:bs=0.08:rm=-0.02:gm=0.0:bm=0.05,vignette=PI/4.2"
    return "eq=brightness='-0.02+0.010*sin(t*0.8)':contrast=1.10:saturation=0.90:eval=frame,colorbalance=rs=-0.04:gs=-0.01:bs=0.07:rh=0.06:gh=0.02:bh=-0.02,vignette=PI/4.0"


def apply_beat_fx(src_path: Path, is_video: bool, beat: dict[str, Any], idx: int, dur: float, out_mp4: Path) -> None:
    frames = max(48, int(round(dur * OUT_FPS)))
    up_w, up_h = OUT_W * 2, OUT_H * 2
    pw, ph = int(OUT_W * 1.22), int(OUT_H * 1.22)
    cam = beat["cam"]
    grade = _palette_grade(beat["palette"])
    zp_d = 1 if is_video else frames
    use_loop = False

    if cam == "wide_push":
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.0+0.13*(0.5-0.5*cos(PI*on/{frames}))':x='iw*0.46-iw/zoom*0.46+on*0.24':y='ih*0.48-ih/zoom*0.48':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
    elif cam == "ots_drift":
        use_loop = not is_video
        cam_vf = f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})*(0.18+0.64*(0.5-0.5*cos(PI*t/{dur:.3f})))':y='(ih-{OUT_H})*(0.42+0.04*sin(t*1.0))'"
    elif cam == "ecu_creep":
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.02+0.14*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.42-ih/zoom*0.42':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
    elif cam == "tilt_up":
        use_loop = not is_video
        cam_vf = f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})/2':y='(ih-{OUT_H})*(0.84-0.66*(0.5-0.5*cos(PI*t/{dur:.3f})))'"
    else:
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.15-0.13*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.48-ih/zoom*0.48':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if is_video:
        raw_d = max(0.5, _probe_duration(src_path))
        cmd.extend(["-i", str(src_path)])
        cam_vf = f"setpts={dur / raw_d:.4f}*PTS,{cam_vf}"
    else:
        cmd.extend((["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}"] if use_loop else []) + ["-i", str(src_path)])

    # Pure clean 2D anime — ZERO floating dust, petals, or fireflies!
    fc = f"[0:v]{cam_vf},{grade},format=yuv420p[vout]"
    cmd.extend([
        "-filter_complex", fc,
        "-map", "[vout]",
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)


def synthesize_sad_bed(out_wav: Path, total_sec: float = 30.0) -> Path:
    """Soft copyright-free slow sad progression (ZERO rain!) for smooth preview under Humsafar."""
    sr = 48000
    n = int(sr * total_sec)
    chords = [
        (196.00, 233.08, 293.66),  # Gm
        (155.56, 196.00, 233.08),  # Eb
        (174.61, 220.00, 261.63),  # F
        (146.83, 174.61, 220.00),  # Dm
        (155.56, 196.00, 233.08),  # Eb
        (196.00, 233.08, 293.66),  # Gm
    ]
    pad_wav = out_wav.with_name("_pad.wav")
    buf = bytearray()
    for i in range(n):
        t = i / sr
        c_idx = min(len(chords) - 1, int(t // 5.0))
        lt = t - c_idx * 5.0
        env = math.sin(math.pi * min(1.0, lt / 5.0)) ** 0.55
        if t < 1.0:
            env *= t / 1.0
        if t > total_sec - 2.2:
            env *= max(0.0, (total_sec - t) / 2.2)
        f1, f2, f3 = chords[c_idx]
        sig = (
            0.40 * math.sin(2.0 * math.pi * f1 * t)
            + 0.30 * math.sin(2.0 * math.pi * f2 * t)
            + 0.22 * math.sin(2.0 * math.pi * f3 * t)
            + 0.14 * math.sin(2.0 * math.pi * (f1 * 0.5) * t)
        )
        pluck = math.exp(-lt * 2.1) * 0.24 * math.sin(2.0 * math.pi * (f3 * 2.0) * t)
        s = max(-0.85, min(0.85, sig * env * 0.20 + pluck * 0.15))
        v = int(s * 32767)
        buf.extend(struct.pack("<hh", v, v))
    with wave.open(str(pad_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(pad_wav),
            "-af", "lowpass=f=1700,aresample=48000,loudnorm=I=-19:TP=-2.0:LRA=9",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    pad_wav.unlink(missing_ok=True)
    return out_wav


def assemble_30s_reel(beat_clips: list[Path], out_mp4: Path) -> Path:
    work = out_mp4.parent / "_tmp_hs"
    work.mkdir(parents=True, exist_ok=True)
    n = len(beat_clips)
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for c in beat_clips:
        cmd.extend(["-i", str(c)])
    bed_wav = work / "sad_bed.wav"
    synthesize_sad_bed(bed_wav, total_sec=30.0)
    cmd.extend(["-i", str(bed_wav)])

    vf = [f"[{i}:v]format=yuv420p,fps={OUT_FPS},setsar=1[v{i}]" for i in range(n)]
    prev = "v0"
    for i in range(1, n):
        nxt = f"vx{i}"
        vf.append(f"[{prev}][v{i}]xfade=transition=fade:duration={XFADE_SEC:.2f}:offset={BEAT_SEC * i:.2f}[{nxt}]")
        prev = nxt
    vf.append(f"[{prev}]fade=t=in:st=0:d=0.6,fade=t=out:st=28.2:d=1.8,format=yuv420p[vout]")

    cmd.extend([
        "-filter_complex", ";".join(vf),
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

    creds = Credentials.from_authorized_user_info(json.loads(token_raw), YT_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    body = {
        "snippet": {
            "title": "Sun Mere Humsafar (Sad) 💔🌙 | 2D Anime Emotional Reel #Shorts #Humsafar #SadLove",
            "description": (
                "कुछ लोग साथ न रहकर भी दिल से कभी नहीं जाते… 💔🌙\n"
                "Attach 'Sun Mere Humsafar (Sad / Slowed + Reverb)' on Reels/Shorts for exact 6x5s beat sync!\n\n"
                "#Shorts #SunMereHumsafar #SadLove #EmotionalStatus #2DAnime #Heartbreak #ReelsIndia"
            ),
            "tags": ["Shorts", "SunMereHumsafar", "SadLove", "2DAnime", "Emotional", "Heartbreak", "HindiReels"],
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
    print(f"HUMSAFAR_SAD_YOUTUBE_URL={url}", flush=True)
    return url


def burn_shayari_on_mp4(in_mp4: Path, out_mp4: Path) -> Path:
    sh_dir = SERIES_DIR / "assets" / "shayari"
    pngs = [sh_dir / f"sh_{i}.png" for i in range(1, 7)]
    for p in pngs:
        if not p.exists():
            raise FileNotFoundError(f"Missing shayari overlay: {p}")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_mp4)]
    for p in pngs:
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", "5.000", "-i", str(p)])
    # Smooth fade-in (0.55s) and fade-out (0.60s) on each 5.0s beat
    fc_parts: list[str] = ["[0:v]format=yuv420p[base0]"]
    for i in range(6):
        st = i * 5.0
        en = st + 4.95
        fc_parts.append(
            f"[{i+1}:v]format=rgba,"
            f"fade=t=in:st=0.35:d=0.55:alpha=1,"
            f"fade=t=out:st=4.05:d=0.60:alpha=1,"
            f"setpts=PTS-STARTPTS+{st:.2f}/TB[sh{i}]"
        )
        fc_parts.append(
            f"[base{i}][sh{i}]overlay=0:0:enable='between(t,{st:.2f},{en:.2f})':format=auto[base{i+1}]"
        )
    fc_parts[-1] = fc_parts[-1].replace("[base6]", ",format=yuv420p[vout]")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend([
        "-filter_complex", ";".join(fc_parts),
        "-map", "[vout]", "-map", "0:a:0",
        "-t", "30.000",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)
    print(f"[shayari] READY -> {out_mp4.name} ({_probe_duration(out_mp4):.2f}s, {out_mp4.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    return out_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone 30s Sun Mere Humsafar (Sad) 2D Anime Reel")
    parser.add_argument("--privacy", choices=["unlisted", "public", "private"], default="unlisted")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--use-hf", action="store_true")
    parser.add_argument("--burn-shayari-mp4", type=str, default="", help="Overlay 6 fading Hindi shayari PNGs onto an existing 30s MP4")
    args = parser.parse_args()

    if args.burn_shayari_mp4:
        in_p = Path(args.burn_shayari_mp4)
        out_p = OUT_DIR / "humsafar_sad_shayari_30s.mp4"
        burn_shayari_on_mp4(in_p, out_p)
        return 0

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agnes_keys = load_agnes_keys()
    hf_tokens = load_hf_tokens() if args.use_hf else []

    for idx, cid in enumerate(("boy", "girl")):
        rp = REFS_DIR / f"{cid}.png"
        if rp.exists() and rp.stat().st_size > 15_000:
            print(f"[refs] Reusing {rp.name}", flush=True)
            continue
        p = f"Character design reference portrait of {CHARACTERS[cid]}. {REF_POSES[cid]}."
        if not generate_image_agnes(p, rp, agnes_keys):
            generate_image_fallback(p, rp, 6100 + idx * 19)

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
                generate_image_fallback(full, kf, 6200 + idx * 31)

        dur = BEAT_SEC + (XFADE_SEC if idx < len(BEATS) - 1 else 0.0)
        raw_ai = OUT_DIR / f"{beat['id']}_ai.mp4"
        clip = OUT_DIR / f"{beat['id']}.mp4"
        bname = _try_hf_i2v(kf, beat["motion"], raw_ai, hf_tokens) if (args.use_hf and hf_tokens) else None
        if bname and raw_ai.exists():
            apply_beat_fx(raw_ai, True, beat, idx, dur, clip)
            raw_ai.unlink(missing_ok=True)
            used_backends.append(bname)
        else:
            apply_beat_fx(kf, False, beat, idx, dur, clip)
            used_backends.append(f"clean_2d_{beat['cam']}")
        print(f"[beat {idx+1}/6] {beat['title']} | backend={used_backends[-1]} | dur={dur:.2f}s", flush=True)
        beat_clips.append(clip)

    final_mp4 = OUT_DIR / "humsafar_sad_30s.mp4"
    print(f"[humsafar-sad] Backends: {used_backends}", flush=True)
    assemble_30s_reel(beat_clips, final_mp4)
    # Also render fading Hindi shayari version for instant Instagram Reels posting
    burn_shayari_on_mp4(final_mp4, OUT_DIR / "humsafar_sad_shayari_30s.mp4")

    if not args.skip_upload:
        upload_to_youtube(final_mp4, args.privacy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
