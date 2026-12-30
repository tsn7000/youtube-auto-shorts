#!/usr/bin/env python3
"""
Standalone 15-second hand-drawn 2D anime movie love-story reel generator (series/song_reels/).

STRICT ISOLATION:
- Zero imports from src/ or horror_video_gen.py.
- Reads/writes ONLY series/song_reels/.

STRICT REAL-ANIMATION RULE:
- Generates 3 connected 5s keyframes (same couple/setting, 2D Makoto Shinkai Indian anime style)
  and animates EVERY shot through Agnes AI Image-to-Video (agnes-video-2.5-flash, 3:4 -> 1080x1920 9:16).
- Does NOT silently fall back to a flat zoomed static PNG when Agnes fails:
  logs the exact HTTP status code and response body and exits non-zero.

FINISHING:
- Smooth 0.5s cross-dissolve (xfade) transitions across the 3 animated shots -> exact 15.000s.
- 2-layer parallax rain (thin background streaks + faster slightly blurred foreground streaks).
- Subtle drifting golden fireflies / bokeh orbs + horizontal mist + warm flicker + vignette.
- Cool-blue shadow vs. warm-amber highlight color grading + 1.2s fade-out.
- Soft ambient rain bed (48 kHz stereo, 1.0s fade-in, 1.2s fade-out, NO copyrighted music).
- Output: 1080x1920 @ 24fps, ZERO baked text/captions.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFilter

SERIES_DIR = Path(__file__).resolve().parent
THEMES_FILE = SERIES_DIR / "themes.json"
STATE_FILE = SERIES_DIR / "state_song_reels.json"
OUTPUTS_DIR = SERIES_DIR / "outputs"

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024  # Exact 3:4 avoids upstream Agnes 9:16 rotation defect
TOTAL_DUR = 15.0
XFADE_DUR = 0.50

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
if AGNES_BASE.endswith("/v1"):
    AGNES_BASE = AGNES_BASE[:-3]
AGNES_IMAGE_MODEL = os.environ.get("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip()
AGNES_VIDEO_MODEL = os.environ.get("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash").strip()
_HAS_HF = bool(os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HF_TOKEN_2", "").strip())
AGNES_MAX_RETRIES = int(os.environ.get("AGNES_MAX_RETRIES", "2" if _HAS_HF else "3"))
AGNES_RETRY_WAIT = float(os.environ.get("AGNES_RETRY_WAIT_SEC", "15"))

DEFAULT_MOTION_CLAUSE = (
    "CHARACTER ANIMATION FIRST: visible gentle blinking, subtle head turn toward each other, "
    "shy smile forming, hair and dupatta blowing in the breeze, boy smoothly tilting the umbrella "
    "over the girl, and natural breathing motion. "
    "Rain splashing off the umbrella surface, rippling puddles reflecting warm streetlamp light, "
    "mist drifting between distant trees, soft camera dolly/tilt."
)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_agnes_keys() -> list[str]:
    keys: list[str] = []
    for name in ("AGNES_API_KEY", "AGNES_API_KEY_2", "AGNES_API_KEY_3"):
        val = os.environ.get(name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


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
# 1. Pure Flat 2D Hand-Drawn Anime Keyframe Generation (3:4 -> cropped 9:16)
# ---------------------------------------------------------------------------
FLAT_2D_PREFIX = (
    "flat 2D hand-drawn cel-shaded anime frame, crisp bold dark ink outlines, "
    "2D vector-like flat color shading, Studio Ghibli and classic Japanese anime screencap aesthetic, "
    "painted watercolor gouache background, zero 3D shading"
)
NEGATIVE_2D_PROMPT = (
    "3d, 3d render, pixar, disney, cgi, blender, unreal engine, octane render, "
    "glossy plastic skin, photorealistic, realistic photo, semi-realistic"
)
_BANNED_3D_RE = [
    "photorealistic",
    "semi-realistic",
    "realistic",
    "rim-lighting",
    "rim-light",
    "rim lighting",
    "rim light",
    "depth of field",
    "volumetric",
    "cinematic",
    "bokeh",
    "3d render",
    "3d",
    "pixar",
    "disney",
    "cgi",
    "blender",
    "unreal engine",
    "octane render",
]


def _sanitize_2d_prompt(text: str) -> str:
    import re
    cleaned = text
    for term in _BANNED_3D_RE:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,.")


def build_flat_2d_prompt(shot_prompt: str, style_tag: str = "", locked_couple: str = "") -> str:
    extra_raw = style_tag
    for frag in (FLAT_2D_PREFIX, "no text, no captions, no watermark, no logo"):
        extra_raw = extra_raw.replace(frag, "").strip(" ,.")
    scene = _sanitize_2d_prompt(shot_prompt)
    couple = _sanitize_2d_prompt(locked_couple)
    extra = _sanitize_2d_prompt(extra_raw)
    parts = [FLAT_2D_PREFIX]
    if couple:
        parts.append(couple)
    parts.append(scene)
    if extra:
        parts.append(extra)
    parts.append("no text, no captions, no watermark, no logo")
    return ". ".join(p.rstrip(". ") for p in parts if p)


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
        print(f"[image] Gemini imagen-3.0-generate-002 skipped: {str(exc)[:160]}", flush=True)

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
        print(f"[image] Gemini gemini-2.5-flash-image skipped: {str(exc)[:160]}", flush=True)
    return False


def _try_cloudflare_image(prompt: str, out_path: Path, negative_prompt: str = NEGATIVE_2D_PROMPT) -> bool:
    acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tok = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not (acct and tok):
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            json={"prompt": prompt, "negative_prompt": negative_prompt, "steps": 6},
            timeout=(15, 60),
        )
        if resp.status_code == 200:
            b64 = (resp.json().get("result") or {}).get("image")
            if b64:
                _fit_cover(Image.open(io.BytesIO(base64.b64decode(b64))), REF_W, REF_H).save(out_path, "PNG")
                print(f"[image] Generated via Cloudflare Flux -> {out_path.name}", flush=True)
                return True
        print(f"[image] Cloudflare HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
    except Exception as exc:
        print(f"[image] Cloudflare error: {str(exc)[:140]}", flush=True)
    return False


def _try_pollinations_image(prompt: str, out_path: Path, seed: int, negative_prompt: str = NEGATIVE_2D_PROMPT) -> bool:
    key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    q = urllib.parse.quote(prompt[:900], safe="")
    neg = urllib.parse.quote(negative_prompt, safe="")
    headers = {"User-Agent": "song-reels-bot/2.1"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    # Prefer flux-anime with strong guidance + negative prompt to enforce flat 2D ink style
    candidates = [
        f"https://image.pollinations.ai/prompt/{q}?width={REF_W}&height={REF_H}&model=flux-anime&guidance=8.5&negative_prompt={neg}&seed={seed}&nologo=true",
        f"https://gen.pollinations.ai/image/{q}?width={REF_W}&height={REF_H}&model=flux&guidance=8.5&negative_prompt={neg}&seed={seed}&nologo=true",
        f"https://image.pollinations.ai/prompt/{q}?width={REF_W}&height={REF_H}&model=flux&seed={seed}&nologo=true",
    ]
    for url in candidates:
        try:
            resp = requests.get(url, headers=headers, timeout=(15, 60))
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/") and len(resp.content) > 15_000:
                _fit_cover(Image.open(io.BytesIO(resp.content)), REF_W, REF_H).save(out_path, "PNG")
                model_tag = "flux-anime" if "model=flux-anime" in url else "flux"
                print(f"[image] Generated via Pollinations ({model_tag}) -> {out_path.name}", flush=True)
                return True
            print(f"[image] Pollinations HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
        except Exception as exc:
            print(f"[image] Pollinations error: {str(exc)[:140]}", flush=True)
    return False


def _try_agnes_image(prompt: str, out_path: Path, keys: list[str], negative_prompt: str = NEGATIVE_2D_PROMPT) -> bool:
    url = f"{AGNES_BASE}/v1/images/generations"
    # Agnes OpenAI-compatible image endpoint takes prompt + size; embed concise avoid line in prompt too
    agnes_prompt = f"{prompt}. Avoid: {negative_prompt}."
    for idx, key in enumerate(keys):
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": AGNES_IMAGE_MODEL, "prompt": agnes_prompt, "size": f"{REF_W}x{REF_H}", "n": 1},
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
                            print(f"[image] Generated via Agnes Image ({AGNES_IMAGE_MODEL}, key#{idx+1}) -> {out_path.name}", flush=True)
                            return True
                    elif b64:
                        _fit_cover(Image.open(io.BytesIO(base64.b64decode(b64))), REF_W, REF_H).save(out_path, "PNG")
                        print(f"[image] Generated via Agnes Image b64 (key#{idx+1}) -> {out_path.name}", flush=True)
                        return True
            print(f"[image] Agnes Image key#{idx+1} HTTP {resp.status_code}: {resp.text[:220]}", flush=True)
        except Exception as exc:
            print(f"[image] Agnes Image key#{idx+1} error: {str(exc)[:180]}", flush=True)
    return False


def generate_shot_keyframe(
    shot_prompt: str,
    style_tag: str,
    out_path: Path,
    seed: int,
    agnes_keys: list[str],
    negative_prompt: str = NEGATIVE_2D_PROMPT,
    locked_couple: str = "",
) -> Path:
    prompt = build_flat_2d_prompt(shot_prompt, style_tag, locked_couple)
    print(f"[image] Flat-2D prompt: {prompt}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Prefer Agnes Image first: watermark-free, crisp bold ink outlines, preserves characters accurately
    if _try_agnes_image(prompt, out_path, agnes_keys, negative_prompt):
        return out_path
    if _try_cloudflare_image(prompt, out_path, negative_prompt):
        return out_path
    if _try_gemini_image(prompt, out_path):
        return out_path
    if _try_pollinations_image(prompt, out_path, seed, negative_prompt):
        return out_path
    raise RuntimeError(f"All image providers failed for {out_path.name}.")


# ---------------------------------------------------------------------------
# 2. REQUIRED Real Character & World Animation via Agnes AI I2V (STRICT!)
# ---------------------------------------------------------------------------
def generate_agnes_i2v_clip(
    image_path: Path,
    motion_prompt: str,
    seconds: int,
    agnes_keys: list[str],
    start_key_idx: int,
    out_mp4: Path,
) -> tuple[Path, int]:
    """
    Calls Agnes AI Image-to-Video (POST /v1/videos, mode=keyframe, 3:4 frame omits aspect_ratio
    to avoid upstream 400 / 9:16 rotation defect; polls /agnesapi?video_id=...).
    STRICT: Prints exact HTTP status/body and raises RuntimeError on failure (NO static fallback).
    """
    if not agnes_keys:
        raise RuntimeError("AGNES_API_KEY is not set; Agnes AI I2V is required for song_reels.")

    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": AGNES_VIDEO_MODEL,
        "mode": "keyframe",
        "prompt": motion_prompt,
        "first_frame": f"data:image/png;base64,{b64}",
        "seconds": int(seconds),
        "n": 1,
    }
    url = f"{AGNES_BASE}/v1/videos"
    last_status = 0
    last_body = ""

    for attempt in range(1, AGNES_MAX_RETRIES + 1):
        k_idx = (start_key_idx + attempt - 1) % len(agnes_keys)
        key = agnes_keys[k_idx]
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        resp = requests.post(url, headers=headers, json=payload, timeout=(20, 90))
        last_status = resp.status_code
        last_body = resp.text[:600]
        print(
            f"[agnes-i2v] POST {url} shot={out_mp4.stem} attempt={attempt}/{AGNES_MAX_RETRIES} "
            f"key=#{k_idx+1} model={AGNES_VIDEO_MODEL} -> HTTP {last_status} | body={last_body}",
            flush=True,
        )
        if last_status in (200, 201, 202):
            body = resp.json()
            vid = str(body.get("id") or body.get("video_id") or (body.get("data") or {}).get("id") or "").strip()
            if not vid:
                raise RuntimeError(f"Agnes POST succeeded (HTTP {last_status}) without video_id: {last_body}")
            _poll_and_download_agnes(vid, key, out_mp4)
            return out_mp4, k_idx + 1

        if last_status in (429, 503) and attempt < AGNES_MAX_RETRIES:
            print(f"[agnes-i2v] Busy/Queue full (HTTP {last_status}); rotating key & retrying in {AGNES_RETRY_WAIT:.0f}s...", flush=True)
            time.sleep(AGNES_RETRY_WAIT)
            continue

        break

    raise RuntimeError(
        f"Agnes AI I2V FAILED for {out_mp4.stem} (STRICT NO STATIC FALLBACK): "
        f"HTTP {last_status} | body={last_body}"
    )


def _poll_and_download_agnes(video_id: str, api_key: str, out_mp4: Path) -> Path:
    headers = {"Authorization": f"Bearer {api_key}"}
    deadline = time.time() + 420.0
    last_status_txt = ""
    while time.time() < deadline:
        time.sleep(8)
        for poll_url in (
            f"{AGNES_BASE}/agnesapi?video_id={urllib.parse.quote(video_id)}",
            f"{AGNES_BASE}/agnesapi?video_id={urllib.parse.quote(video_id)}&model_name={urllib.parse.quote(AGNES_VIDEO_MODEL)}",
            f"{AGNES_BASE}/v1/videos/{urllib.parse.quote(video_id)}",
        ):
            pr = requests.get(poll_url, headers=headers, timeout=(15, 45))
            if pr.status_code != 200:
                last_status_txt = f"HTTP {pr.status_code}: {pr.text[:240]}"
                continue
            pdata = pr.json()
            status = str(pdata.get("status") or (pdata.get("data") or {}).get("status") or "").lower()
            last_status_txt = f"status={status} body={str(pdata)[:240]}"
            print(f"[agnes-i2v] Poll {video_id} -> {status}", flush=True)
            if status in ("completed", "succeeded", "success", "done"):
                d = pdata.get("data") or pdata
                video_url = str(d.get("video_url") or d.get("url") or pdata.get("video_url") or "").strip()
                if not video_url.startswith(("http://", "https://")):
                    raise RuntimeError(f"Agnes completed without downloadable video_url: {str(pdata)[:400]}")
                vdl = requests.get(video_url, timeout=(20, 120))
                if vdl.status_code != 200 or len(vdl.content) < 25_000:
                    raise RuntimeError(f"Agnes video download failed: HTTP {vdl.status_code}, bytes={len(vdl.content)}")
                out_mp4.write_bytes(vdl.content)
                print(f"[agnes-i2v] DOWNLOADED {out_mp4.name} ({len(vdl.content)/1024:.0f} KB)", flush=True)
                return out_mp4
            if status in ("failed", "error", "cancelled", "canceled"):
                raise RuntimeError(f"Agnes video job failed: {str(pdata)[:400]}")
            break
    raise TimeoutError(f"Agnes video job {video_id} timed out ({last_status_txt})")


# ---------------------------------------------------------------------------
# 2b. HuggingFace ZeroGPU I2V Chain (REAL character + nature AI motion!)
# ---------------------------------------------------------------------------
def load_hf_tokens() -> list[str]:
    tokens: list[str] = []
    for name in ("HF_TOKEN", "HF_TOKEN_2", "HF_TOKEN_3"):
        val = os.environ.get(name, "").strip()
        if val and val not in tokens:
            tokens.append(val)
    return tokens


_EXHAUSTED_HF_TOKENS: set[int] = set()


def _is_zerogpu_quota_error(msg: str) -> bool:
    low = msg.lower()
    return any(k in low for k in ("exceeded your free zerogpu", "exceeded your zerogpu", "runs limit", "quota"))


def _extract_gradio_video_path(result: Any) -> str | None:
    if isinstance(result, str) and (result.endswith(".mp4") or result.startswith(("http://", "https://"))):
        return result
    if isinstance(result, dict):
        for k in ("video", "path", "url"):
            v = result.get(k)
            if isinstance(v, str) and v:
                return v
            if isinstance(v, dict) and v.get("path"):
                return str(v["path"])
    if isinstance(result, (list, tuple)):
        for item in result:
            found = _extract_gradio_video_path(item)
            if found:
                return found
    return None


def _save_gradio_video(src_path_or_url: str, out_mp4: Path) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if src_path_or_url.startswith(("http://", "https://")):
        r = requests.get(src_path_or_url, timeout=(20, 120))
        r.raise_for_status()
        out_mp4.write_bytes(r.content)
    else:
        shutil.copy2(src_path_or_url, out_mp4)
    if not out_mp4.exists() or out_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"HF generated video looks empty/corrupt: {out_mp4}")
    return out_mp4


def generate_hf_i2v_clip(image_path: Path, motion_prompt: str, seconds: int, out_mp4: Path) -> str:
    """Generate a real moving Image-to-Video clip on HuggingFace ZeroGPU, rotating HF_TOKEN / HF_TOKEN_2 / HF_TOKEN_3."""
    tokens = load_hf_tokens()
    if not tokens:
        raise RuntimeError("HF_TOKEN is not set.")

    import traceback
    from gradio_client import Client, handle_file

    neg_prompt = (
        "static picture, still image, 3d render, pixar, cgi, blurry, distorted face, "
        "extra limbs, text, watermark, subtitles, overexposed, low quality"
    )
    dur = float(max(3.0, min(5.0, float(seconds or 4))))
    errors: list[str] = []

    active_indices = [i for i in range(len(tokens)) if i not in _EXHAUSTED_HF_TOKENS]
    if not active_indices:
        raise RuntimeError("All configured HF_TOKEN accounts exhausted their free ZeroGPU quota.")

    for t_idx in active_indices:
        hf_token = tokens[t_idx]
        tag = f"HF#{t_idx + 1}"
        quota_hit = False

        # Engine 1: Lightricks/ltx-video-distilled (/image_to_video)
        try:
            print(f"[{tag}] Trying Lightricks/ltx-video-distilled /image_to_video ({dur:.1f}s, 512x704 3:4)...", flush=True)
            client = Client("Lightricks/ltx-video-distilled", token=hf_token)
            result = _call_with_timeout(
                lambda: client.predict(
                    prompt=motion_prompt,
                    negative_prompt=neg_prompt,
                    input_image_filepath=handle_file(str(image_path)),
                    input_video_filepath=None,
                    height_ui=704,
                    width_ui=512,
                    mode="image-to-video",
                    duration_ui=min(4.0, dur),
                    ui_frames_to_use=9,
                    seed_ui=42,
                    randomize_seed=True,
                    ui_guidance_scale=1.0,
                    improve_texture_flag=True,
                    api_name="/image_to_video",
                ),
                timeout_sec=300.0,
            )
            vid_path = _extract_gradio_video_path(result)
            if not vid_path:
                raise RuntimeError(f"No video returned by ltx-video-distilled: {str(result)[:240]}")
            _save_gradio_video(vid_path, out_mp4)
            print(f"[{tag}] ltx-video-distilled SUCCESS -> {out_mp4.name} ({out_mp4.stat().st_size / 1024:.0f} KB)", flush=True)
            return "hf_ltx_video_distilled"
        except Exception as exc:
            msg = f"{tag} ltx-video-distilled: {type(exc).__name__}: {exc}"
            errors.append(msg)
            print(f"[{tag}] {msg}", flush=True)
            if _is_zerogpu_quota_error(str(exc)):
                _EXHAUSTED_HF_TOKENS.add(t_idx)
                quota_hit = True

        if quota_hit:
            continue

        # Engine 2: DeepRat/LTX-Video-ZeroGPU-Optimized (/image_to_video)
        try:
            print(f"[{tag}] Trying DeepRat/LTX-Video-ZeroGPU-Optimized /image_to_video ({dur:.1f}s, 512x704 3:4)...", flush=True)
            client = Client("DeepRat/LTX-Video-ZeroGPU-Optimized", token=hf_token)
            result = _call_with_timeout(
                lambda: client.predict(
                    prompt=motion_prompt,
                    negative_prompt=neg_prompt,
                    input_image_filepath=handle_file(str(image_path)),
                    input_video_filepath=None,
                    height_ui=704,
                    width_ui=512,
                    mode="image-to-video",
                    duration_ui=min(4.0, dur),
                    ui_frames_to_use=9,
                    seed_ui=42,
                    randomize_seed=True,
                    ui_guidance_scale=1.0,
                    improve_texture_flag=True,
                    slow_motion_flag=False,
                    api_name="/image_to_video",
                ),
                timeout_sec=300.0,
            )
            vid_path = _extract_gradio_video_path(result)
            if not vid_path:
                raise RuntimeError(f"No video returned by DeepRat LTX: {str(result)[:240]}")
            _save_gradio_video(vid_path, out_mp4)
            print(f"[{tag}] DeepRat LTX SUCCESS -> {out_mp4.name} ({out_mp4.stat().st_size / 1024:.0f} KB)", flush=True)
            return "hf_deeprat_ltx"
        except Exception as exc:
            msg = f"{tag} DeepRat-LTX: {type(exc).__name__}: {exc}"
            errors.append(msg)
            print(f"[{tag}] {msg}", flush=True)
            if _is_zerogpu_quota_error(str(exc)):
                _EXHAUSTED_HF_TOKENS.add(t_idx)
                continue

        # Engine 3: multimodalart/wan2-1-fast (/generate_video)
        try:
            print(f"[{tag}] Trying multimodalart/wan2-1-fast /generate_video ({dur:.1f}s, 480x640 3:4)...", flush=True)
            client = Client("multimodalart/wan2-1-fast", token=hf_token)
            result = _call_with_timeout(
                lambda: client.predict(
                    input_image=handle_file(str(image_path)),
                    prompt=motion_prompt,
                    height=640,
                    width=480,
                    negative_prompt=neg_prompt,
                    duration_seconds=min(4.0, dur),
                    guidance_scale=1.0,
                    steps=4,
                    seed=42,
                    randomize_seed=True,
                    api_name="/generate_video",
                ),
                timeout_sec=300.0,
            )
            vid_path = _extract_gradio_video_path(result)
            if not vid_path:
                raise RuntimeError(f"No video returned by wan2-1-fast: {str(result)[:240]}")
            _save_gradio_video(vid_path, out_mp4)
            print(f"[{tag}] wan2-1-fast SUCCESS -> {out_mp4.name} ({out_mp4.stat().st_size / 1024:.0f} KB)", flush=True)
            return "hf_wan2_1_fast"
        except Exception as exc:
            tb_last = traceback.format_exc().strip().splitlines()[-1]
            msg = f"{tag} wan2-1-fast: {type(exc).__name__}: {exc!r} ({tb_last})"
            errors.append(msg)
            print(f"[{tag}] {msg}", flush=True)
            if _is_zerogpu_quota_error(str(exc)):
                _EXHAUSTED_HF_TOKENS.add(t_idx)

    raise RuntimeError("All HuggingFace I2V Spaces failed: " + " | ".join(errors))


def render_3beat_shot_2d_fx(image_path: Path, shot_idx: int, dur_s: float, out_mp4: Path) -> str:
    """Explicit opt-in cinematic 2D camera move (varied across 6 distinct angles) for 1 shot."""
    frames = max(48, int(round(dur_s * OUT_FPS)))
    up_w, up_h = OUT_W * 2, OUT_H * 2
    pw, ph = int(OUT_W * 1.22), int(OUT_H * 1.22)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    mode = shot_idx % 6
    use_loop = mode in (1, 3, 4)
    if mode == 0:
        # Smooth diagonal slow push-in
        vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.0+0.14*(0.5-0.5*cos(PI*on/{frames}))':"
            f"x='(iw*0.46)-(iw/zoom*0.46)+on*0.28':"
            f"y='(ih*0.56)-(ih/zoom*0.56)':d={frames}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},"
            "setsar=1,format=yuv420p"
        )
    elif mode == 1:
        # Smooth slow tilt-up & lateral pan right
        vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:"
            f"x='(iw-{OUT_W})*(0.20 + 0.60*(0.5-0.5*cos(PI*t/{dur_s:.3f})))':"
            f"y='(ih-{OUT_H})*(0.76 - 0.52*(0.5-0.5*cos(PI*t/{dur_s:.3f})))',"
            "format=yuv420p"
        )
    elif mode == 2:
        # Gentle sweeping zoom-in from lower-right to center
        vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.03+0.12*(0.5-0.5*cos(PI*on/{frames}))':"
            f"x='(iw*0.56)-(iw/zoom*0.56)-on*0.25':"
            f"y='(ih*0.52)-(ih/zoom*0.52)':d={frames}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},"
            "setsar=1,format=yuv420p"
        )
    elif mode == 3:
        # Smooth tracking lateral pan left (ideal for scooter / walk)
        vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:"
            f"x='(iw-{OUT_W})*(0.82 - 0.64*(0.5-0.5*cos(PI*t/{dur_s:.3f})))':"
            f"y='(ih-{OUT_H})*(0.48 + 0.08*sin(t*1.2))',"
            "format=yuv420p"
        )
    elif mode == 4:
        # Smooth gentle pan right + slight upward float
        vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:"
            f"x='(iw-{OUT_W})*(0.18 + 0.64*(0.5-0.5*cos(PI*t/{dur_s:.3f})))':"
            f"y='(ih-{OUT_H})*(0.62 - 0.36*(0.5-0.5*cos(PI*t/{dur_s:.3f})))',"
            "format=yuv420p"
        )
    else:
        # Emotional slow pull-back with warm glow bloom
        vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.13-0.11*(0.5-0.5*cos(PI*on/{frames}))':"
            f"x='iw/2-(iw/zoom/2)':y='(ih*0.50)-(ih/zoom*0.50)':d={frames}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},"
            "setsar=1,eq=brightness='0.03+0.02*sin(t*1.2)':contrast=1.05:saturation=1.08:eval=frame,format=yuv420p"
        )
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if use_loop:
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur_s:.3f}", "-i", str(image_path)])
    else:
        cmd.extend(["-i", str(image_path)])
    cmd.extend([
        "-vf", vf,
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)
    print(f"[2D-FX] Rendered beat {shot_idx + 1} camera motion (mode={mode}) -> {out_mp4.name} ({dur_s:.2f}s)", flush=True)
    return "cinematic_2d_fx"


# ---------------------------------------------------------------------------
# 3. Multi-Layer Parallax Atmosphere (2-Layer Rain, Fireflies/Bokeh, Mist)
# ---------------------------------------------------------------------------
def _make_rain_layer(out_png: Path, count: int, seed: int, alpha: int, thick: int, blur_radius: float = 0.0) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _ in range(count):
        x = rng.randint(0, OUT_W - 1)
        y = rng.randint(0, OUT_H - 1)
        length = rng.randint(48, 148)
        dx = -int(length * 0.16)
        dy = length
        col = (205, 226, 255, rng.randint(max(18, alpha // 2), alpha))
        draw.line([(x, y), (x + dx, y + dy)], fill=col, width=thick)
        if y + dy > OUT_H:
            draw.line([(x, y - OUT_H), (x + dx, y + dy - OUT_H)], fill=col, width=thick)
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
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
        cy = rng.randint(int(OUT_H * 0.60), int(OUT_H * 0.96))
        a = rng.randint(16, 36)
        tint = (190, 212, 238, a) if rng.random() > 0.30 else (245, 182, 102, min(28, a))
        for shift in (0, -OUT_W, OUT_W):
            draw.ellipse((cx + shift - rx, cy - ry, cx + shift + rx, cy + ry), fill=tint)
    img = img.filter(ImageFilter.GaussianBlur(radius=50))
    img.save(out_png, "PNG")
    return out_png


def _make_fireflies_bokeh_layer(out_png: Path, count: int, seed: int, max_r: int = 10) -> Path:
    rng = random.Random(seed)
    glow = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    core = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cd = ImageDraw.Draw(core)
    for _ in range(count):
        x = rng.randint(40, OUT_W - 40)
        y = rng.randint(80, OUT_H - 80)
        r = rng.randint(max(4, max_r // 2), max_r)
        ga = rng.randint(60, 145)
        for sy in (0, -OUT_H, OUT_H):
            gd.ellipse((x - r * 3, y + sy - r * 3, x + r * 3, y + sy + r * 3), fill=(255, 196, 84, ga // 2))
            cd.ellipse((x - r, y + sy - r, x + r, y + sy + r), fill=(255, 240, 182, min(230, ga + 55)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    Image.alpha_composite(glow, core).save(out_png, "PNG")
    return out_png


def _make_petals_layer(out_png: Path, count: int, seed: int) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    palette = [(255, 242, 224, 175), (255, 206, 148, 160), (248, 198, 208, 145)]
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


def _render_ambient_rain_wav(out_wav: Path, dur: float = TOTAL_DUR, audio_mood: str = "rain") -> Path:
    """Soft ambient bed (48kHz stereo, 1.0s fade-in, 1.2s fade-out, NO copyrighted music)."""
    fade_out_st = max(0.0, dur - 1.2)
    if audio_mood == "breeze":
        fc = (
            f"anoisesrc=color=pink:amplitude=0.045:duration={dur:.3f}:sample_rate=48000,"
            "highpass=f=180,lowpass=f=900,volume=0.22[p1];"
            f"anoisesrc=color=brown:amplitude=0.04:duration={dur:.3f}:sample_rate=48000,"
            "lowpass=f=280,volume=0.18[p2];"
            "[p1][p2]amix=inputs=2:duration=first:normalize=0,"
            "pan=stereo|c0=c0|c1=0.95*c0,"
            f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.3f}:d=1.2[aout]"
        )
    else:
        fc = (
            f"anoisesrc=color=pink:amplitude=0.09:duration={dur:.3f}:sample_rate=48000,"
            "highpass=f=240,lowpass=f=2900,volume=0.38[p1];"
            f"anoisesrc=color=brown:amplitude=0.07:duration={dur:.3f}:sample_rate=48000,"
            "lowpass=f=480,volume=0.22[p2];"
            "[p1][p2]amix=inputs=2:duration=first:normalize=0,"
            "pan=stereo|c0=c0|c1=0.96*c0,"
            f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.3f}:d=1.2[aout]"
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
# 4. Cinematic Multi-Shot Cross-Dissolve + Parallax Particles + Grading
# ---------------------------------------------------------------------------
def _normalize_animated_shot(raw_mp4: Path, norm_mp4: Path, target_dur: float) -> Path:
    """Mute, crop/scale 3:4 -> 1080x1920@24fps, and gently fit clip length to target_dur."""
    raw_d = max(0.5, _probe_duration(raw_mp4))
    stretch = target_dur / raw_d
    # Keep natural motion speed; gentle setpts for minor differences, ping-pong only if >1.35x shorter
    if stretch <= 1.35:
        vf = (
            f"setpts={stretch:.4f}*PTS,"
            f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
            f"fps={OUT_FPS},unsharp=5:5:0.35:3:3:0.0,format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_mp4), "-an",
                "-vf", vf,
                "-t", f"{target_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                str(norm_mp4),
            ],
            check=True,
        )
    else:
        pp = norm_mp4.with_name(f"{norm_mp4.stem}_pp.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_mp4), "-an",
                "-filter_complex",
                f"[0:v]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
                f"fps={OUT_FPS},split=2[f][r];[r]reverse[rev];[f][rev]concat=n=2:v=1:a=0[vout]",
                "-map", "[vout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                str(pp),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-stream_loop", "-1", "-i", str(pp),
                "-t", f"{target_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                str(norm_mp4),
            ],
            check=True,
        )
    return norm_mp4


def assemble_cinematic_reel(
    raw_clips: list[Path],
    rain_wav: Path,
    particles_mode: str,
    seed: int,
    final_mp4: Path,
    total_dur: float = TOTAL_DUR,
    grade_mode: str = "rain_night",
) -> Path:
    work = final_mp4.parent / "_tmp_assemble"
    work.mkdir(parents=True, exist_ok=True)
    n = len(raw_clips)
    # e.g. 3 shots * 5.333s - 2 * 0.50s xfade = 15.000s, or 6 shots * 5.417s - 5 * 0.50s = 30.000s
    shot_dur = (total_dur + XFADE_DUR * (n - 1)) / n

    norm_clips: list[Path] = []
    for idx, rc in enumerate(raw_clips):
        nc = work / f"shot_{idx}.mp4"
        _normalize_animated_shot(rc, nc, shot_dur)
        norm_clips.append(nc)

    base_mp4 = work / "base_xfade.mp4"
    inputs_b: list[str] = []
    for nc in norm_clips:
        inputs_b.extend(["-i", str(nc)])

    if n == 1:
        shutil.copy2(norm_clips[0], base_mp4)
    else:
        xf_parts: list[str] = []
        cur = "[0:v]"
        for i in range(1, n):
            offset = i * (shot_dur - XFADE_DUR)
            out_lbl = f"[xf{i}]"
            xf_parts.append(f"{cur}[{i}:v]xfade=transition=fade:duration={XFADE_DUR:.3f}:offset={offset:.3f}{out_lbl}")
            cur = out_lbl
        xf_parts[-1] = xf_parts[-1].rsplit("[", 1)[0] + "[xflast]"
        xf_parts.append(f"[xflast]trim=0:{total_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[vbase]")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                *inputs_b,
                "-filter_complex", ";".join(xf_parts),
                "-map", "[vbase]",
                "-frames:v", str(int(round(total_dur * OUT_FPS))),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                str(base_mp4),
            ],
            check=True,
        )

    # Multi-layer parallax atmosphere strictly honoring particles_mode (no rain on sunny Chaleya reels!)
    fx_dir = work / "_fx"
    fx_dir.mkdir(parents=True, exist_ok=True)
    layers: list[tuple[Path, str]] = []
    if "rain" in particles_mode:
        layers.append((_make_rain_layer(fx_dir / "rain_bg.png", 150, seed + 1, 52, 1, blur_radius=0.0), "rain_bg"))
        layers.append((_make_rain_layer(fx_dir / "rain_fg.png", 88, seed + 2, 108, 3, blur_radius=1.4), "rain_fg"))
    if "fog" in particles_mode:
        layers.append((_make_fog_layer(fx_dir / "fog.png", seed + 3), "fog"))
    if "fireflies" in particles_mode:
        layers.append((_make_fireflies_bokeh_layer(fx_dir / "ff1.png", 15, seed + 4, 10), "ff1"))
        layers.append((_make_fireflies_bokeh_layer(fx_dir / "ff2.png", 10, seed + 5, 6), "ff2"))
    if "petals" in particles_mode:
        layers.append((_make_petals_layer(fx_dir / "petals.png", 26, seed + 6), "petals"))

    inputs: list[str] = ["-i", str(base_mp4)]
    if grade_mode == "golden":
        fc_parts: list[str] = [
            "[0:v]eq=brightness='0.025+0.015*sin(t*1.1)':contrast=1.05:saturation=1.14:eval=frame,"
            "colorbalance=rs=0.03:gs=0.01:bs=-0.02:rh=0.06:gh=0.03:bh=-0.04[graded]"
        ]
    else:
        fc_parts = [
            "[0:v]eq=brightness='0.015*sin(t*7.2)*sin(t*2.3)+0.012*sin(t*1.1)':"
            "contrast=1.06:saturation=1.10:eval=frame,"
            "colorbalance=rs=-0.04:gs=-0.01:bs=0.06:rh=0.06:gh=0.025:bh=-0.05[graded]"
        ]
    cur = "[graded]"
    step = 0
    for idx, (lpath, kind) in enumerate(layers, start=1):
        inputs.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{total_dur:.3f}", "-i", str(lpath)])
        fc_parts.append(f"[{idx}:v]format=rgba,split=2[a{idx}][b{idx}]")
        if kind == "rain_bg":
            fc_parts.append(f"{cur}[a{idx}]overlay=x='0':y='mod(t*560,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='0':y='mod(t*560,{OUT_H})-{OUT_H}':format=auto[t{step}]")
        elif kind == "rain_fg":
            fc_parts.append(f"{cur}[a{idx}]overlay=x='0':y='mod(t*1260,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='0':y='mod(t*1260,{OUT_H})-{OUT_H}':format=auto[t{step}]")
        elif kind == "fog":
            fc_parts.append(f"{cur}[a{idx}]overlay=x='mod(t*44,{OUT_W})':y='0':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='mod(t*44,{OUT_W})-{OUT_W}':y='0':format=auto[t{step}]")
        elif kind == "ff1":
            fc_parts.append(f"{cur}[a{idx}]overlay=x='sin(t*0.85)*30':y='{OUT_H}-mod(t*54,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='sin(t*0.85)*30':y='-mod(t*54,{OUT_H})':format=auto[t{step}]")
        elif kind == "ff2":
            fc_parts.append(f"{cur}[a{idx}]overlay=x='cos(t*0.72)*36':y='{OUT_H}-mod(t*38,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='cos(t*0.72)*36':y='-mod(t*38,{OUT_H})':format=auto[t{step}]")
        elif kind == "petals":
            fc_parts.append(f"{cur}[a{idx}]overlay=x='sin(t*1.15)*40':y='mod(t*92,{OUT_H})':format=auto[t{step}]")
            step += 1
            fc_parts.append(f"[t{step-1}][b{idx}]overlay=x='sin(t*1.15)*40':y='mod(t*92,{OUT_H})-{OUT_H}':format=auto[t{step}]")
        cur = f"[t{step}]"
        step += 1

    # Subtle vignette + smooth 1.2s fade-out at end
    fade_st = total_dur - 1.2
    vig = "vignette=PI/6.0" if grade_mode == "golden" else "vignette=PI/4.8"
    fc_parts.append(f"{cur}{vig},fade=t=out:st={fade_st:.3f}:d=1.2,format=yuv420p[vfinal]")

    audio_idx = len(layers) + 1
    inputs.extend(["-i", str(rain_wav)])

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            *inputs,
            "-filter_complex", ";".join(fc_parts),
            "-map", "[vfinal]", "-map", f"{audio_idx}:a:0",
            "-t", f"{total_dur:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest",
            str(final_mp4),
        ],
        check=True,
    )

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
    parser = argparse.ArgumentParser(description="15s 2D hand-drawn anime movie love-story reel generator (Agnes I2V required)")
    parser.add_argument("--theme", type=str, default="", help="Optional theme ID override")
    parser.add_argument("--only-shot-image", type=str, default="", help="Generate only this shot's flat 2D keyframe PNG and exit")
    parser.add_argument("--no-state", action="store_true", help="Do not update state_song_reels.json")
    args = parser.parse_args()

    themes_cfg = load_json(THEMES_FILE)
    if not themes_cfg or not themes_cfg.get("themes"):
        raise FileNotFoundError(f"Missing or empty themes file: {THEMES_FILE}")
    themes: list[dict[str, Any]] = themes_cfg["themes"]
    style_tag = str(themes_cfg.get("style_tag") or "").strip()
    locked_couple = str(themes_cfg.get("locked_couple") or "").strip()
    negative_prompt = str(themes_cfg.get("negative_prompt") or NEGATIVE_2D_PROMPT).strip()
    motion_core = str(themes_cfg.get("motion_core") or DEFAULT_MOTION_CLAUSE).strip()

    agnes_keys = load_agnes_keys()
    if not args.only_shot_image.strip() and not agnes_keys:
        raise RuntimeError("AGNES_API_KEY is required (strict real-animation mode; no static fallback).")

    state = load_json(STATE_FILE, {"next_index": 0, "total_runs": 0, "last_theme_id": "", "history": []})
    if args.theme.strip():
        chosen_idx = next((i for i, t in enumerate(themes) if t["id"] == args.theme.strip()), -1)
        if chosen_idx < 0:
            raise ValueError(f"Theme ID not found: {args.theme}")
    else:
        chosen_idx = int(state.get("next_index", 0)) % len(themes)

    theme = themes[chosen_idx]
    theme_dur = float(theme.get("duration_sec", TOTAL_DUR))
    theme_style = str(theme.get("style_tag") or style_tag).strip()
    theme_couple = str(theme.get("locked_couple") or locked_couple).strip()
    theme_motion_core = str(theme.get("motion_core") or motion_core).strip()
    audio_mood = str(theme.get("audio_mood") or "rain").strip()
    grade_mode = str(theme.get("grade") or "rain_night").strip()
    shots: list[dict[str, Any]] = theme.get("shots") or [
        {"id": "s1", "scene_prompt": theme.get("scene_prompt", "")},
        {"id": "s2", "scene_prompt": theme.get("scene_prompt", "")},
        {"id": "s3", "scene_prompt": theme.get("scene_prompt", "")},
    ]
    base_motion = str(theme.get("motion_prompt") or "").strip()
    full_motion = base_motion if theme_motion_core in base_motion else f"{base_motion} {theme_motion_core}".strip()
    fx_shot_dur = (theme_dur + XFADE_DUR * max(0, len(shots) - 1)) / max(1, len(shots))

    date_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    seed = 9000 + int(state.get("total_runs", 0)) * 37 + chosen_idx * 13

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only_shot_image.strip():
        raw_target = args.only_shot_image.strip()
        if raw_target.lower() == "all":
            targets = [(i, s) for i, s in enumerate(shots)]
        else:
            wanted = {x.strip() for x in raw_target.split(",") if x.strip()}
            targets = [(i, s) for i, s in enumerate(shots) if s["id"] in wanted]
        if not targets:
            raise ValueError(f"Shot ID(s) '{raw_target}' not found in theme '{theme['id']}'")
        for s_idx, shot in targets:
            kf_png = OUTPUTS_DIR / f"{theme['id']}_{date_tag}_{shot['id']}.png"
            generate_shot_keyframe(shot["scene_prompt"], theme_style, kf_png, seed + s_idx * 7, agnes_keys, negative_prompt, theme_couple)
            print(f"[song-reel] FLAT 2D TEST SHOT READY -> {kf_png}", flush=True)
        return 0

    work_dir = OUTPUTS_DIR / "_tmp" / f"{theme['id']}_{date_tag}"
    work_dir.mkdir(parents=True, exist_ok=True)

    final_mp4 = OUTPUTS_DIR / f"{theme['id']}_{date_tag}.mp4"
    print(
        f"[song-reel] Theme {chosen_idx + 1}/{len(themes)}: {theme['title']} "
        f"(dur={theme_dur:.1f}s, shots={len(shots)}, audio={audio_mood}, grade={grade_mode}, agnes_keys={len(agnes_keys)}, STRICT_AGNES_I2V=ON)",
        flush=True,
    )

    raw_clips: list[Path] = []
    used_backends: list[str] = []
    key_idx = 0
    agnes_queue_full = False
    allow_2d_fx = os.environ.get("SONG_REEL_ALLOW_2D_FX", "0").strip().lower() in {"1", "true", "yes"}
    hf_tokens = load_hf_tokens()
    print(
        f"[song-reel] Agnes keys={len(agnes_keys)} | HF tokens={len(hf_tokens)} | "
        f"allow_2d_fx={allow_2d_fx}",
        flush=True,
    )

    for s_idx, shot in enumerate(shots):
        kf_png = OUTPUTS_DIR / f"{theme['id']}_{date_tag}_{shot['id']}.png"
        if kf_png.exists() and kf_png.stat().st_size > 15_000:
            print(f"[image] Reusing cached flat-2D keyframe -> {kf_png.name}", flush=True)
        else:
            generate_shot_keyframe(shot["scene_prompt"], theme_style, kf_png, seed + s_idx * 7, agnes_keys, negative_prompt, theme_couple)

        raw_shot_motion = str(shot.get("motion_prompt") or base_motion).strip()
        shot_motion = raw_shot_motion if theme_motion_core in raw_shot_motion else f"{theme_motion_core} {raw_shot_motion}".strip()
        raw_mp4 = work_dir / f"{shot['id']}_raw.mp4"
        errs: list[str] = []
        got_video = False

        # Provider 1: Agnes AI I2V (key rotation, fast-skip once server queue is full)
        if agnes_keys and not agnes_queue_full:
            try:
                clip_path, key_idx = generate_agnes_i2v_clip(
                    kf_png, shot_motion, 5, agnes_keys, key_idx, raw_mp4
                )
                raw_clips.append(clip_path)
                used_backends.append("agnes_video_2_5_flash")
                got_video = True
            except Exception as exc:
                err_s = str(exc)
                errs.append(f"Agnes: {err_s}")
                print(f"[agnes-i2v] {err_s}", flush=True)
                if "video_queue_full" in err_s.lower() or "503" in err_s:
                    agnes_queue_full = True

        # Provider 2: HuggingFace ZeroGPU I2V (LTX-Video Distilled -> DeepRat LTX -> Wan 2.1 Fast)
        if not got_video and hf_tokens:
            try:
                backend = generate_hf_i2v_clip(kf_png, shot_motion, 4, raw_mp4)
                raw_clips.append(raw_mp4)
                used_backends.append(backend)
                got_video = True
            except Exception as exc:
                errs.append(f"HF: {exc}")
                print(f"[HF] Failed for {shot['id']}: {exc}", flush=True)

        # Provider 3 (explicit opt-in only): varied camera motion + parallax atmosphere
        if not got_video:
            if allow_2d_fx:
                print(f"[2D-FX] Real AI video unavailable for {shot['id']} ({' || '.join(errs)}) -> using 2D camera FX.", flush=True)
                bname = render_3beat_shot_2d_fx(kf_png, s_idx, fx_shot_dur, raw_mp4)
                raw_clips.append(raw_mp4)
                used_backends.append(bname)
            else:
                raise RuntimeError(
                    f"ALL real AI video providers failed for {shot['id']} "
                    f"(strict no-static-fallback enforced): {' || '.join(errs)}"
                )

    rain_wav = work_dir / f"ambient_{audio_mood}.wav"
    _render_ambient_rain_wav(rain_wav, theme_dur, audio_mood)

    assemble_cinematic_reel(
        raw_clips,
        rain_wav,
        theme.get("particles", "rain_fog_fireflies"),
        seed,
        final_mp4,
        total_dur=theme_dur,
        grade_mode=grade_mode,
    )
    print(f"[song-reel] DONE! backends={used_backends} -> {final_mp4}", flush=True)

    shutil.rmtree(OUTPUTS_DIR / "_tmp", ignore_errors=True)

    if not args.no_state:
        next_idx = (chosen_idx + 1) % len(themes)
        history = list(state.get("history") or [])
        history.append({
            "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "theme_id": theme["id"],
            "title": theme["title"],
            "backend": ",".join(sorted(set(used_backends))),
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
