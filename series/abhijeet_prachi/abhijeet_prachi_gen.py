#!/usr/bin/env python3
"""
Standalone 10-episode Hindi flat-2D anime romance-comedy-thriller-action drama generator:
  "आख़िरी बेंच से ख़ामोशी तक" (Aakhiri Bench Se Khamoshi Tak)

STRICT ISOLATION:
- Zero imports from src/, horror_video_gen.py, series/song_reels/, or series/college_love/.
- Reads/writes ONLY series/abhijeet_prachi/.
- STRICT NAME RULE: First names ONLY (Abhijeet, Prachi, Tejas, Sameer, Aryan, Father). Zero surnames.

Modes:
- --generate-refs [--only-chars a,b] [--force-refs]
    Generates 6 permanent 3:4 flat-2D anime reference portraits in
    series/abhijeet_prachi/assets/references/.
- Episode mode (reads next_episode from state_abhijeet_prachi.json; or --episode N):
    1. Synthesizes expressive Hindi dialogue WAVs via gemini-3.8-flash-tts (24 kHz mono).
    2. Generates 12 DISTINCT flat-2D anime keyframes per episode using locked refs &
       color palette arc (warm_golden -> stormy_teal -> dark_slate -> silence_shadow).
       Uses Abhijeet's depressed phase visual lock automatically in EP 9-10.
    3. Animates every shot according to --mode:
       - lipsync_2d (default): Crisp 2D keyframes + localized pixel-locked mouth-open edit
         driven by 24fps Hindi WAV RMS envelope (kuchi-paku lip-sync!) + scene-matched
         camera angles & 2-layer parallax atmosphere FX (rain, warm dust, petals, shake, Dutch).
       - hybrid: Tries real AI I2V (Agnes -> HF_TOKEN..HF_TOKEN_5) first, falls back cleanly
         to lipsync_2d if quota/queue is exhausted.
       - real_ai: Strict real AI I2V only (fails loudly if Agnes + all HF tokens fail).
    4. Clean FFmpeg assembly (tight 2-3.5s anime pacing, 48kHz loudnorm I=-14, mood BGM or
       EP 10 total silence + fading heartbeat, color-coded Devanagari speaker badges,
       1080x1920@24fps H.264 yuv420p AAC 192k +faststart).
    5. Auto-uploads to YouTube via YT_TOKEN_JSON (unless --skip-upload) and advances
       state_abhijeet_prachi.json.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import os
import random
import re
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
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SERIES_DIR = Path(__file__).resolve().parent
CHARS_FILE = SERIES_DIR / "characters.json"
EPISODES_FILE = SERIES_DIR / "episodes_plan.json"
STATE_FILE = SERIES_DIR / "state_abhijeet_prachi.json"
ASSETS_DIR = SERIES_DIR / "assets"
REFS_DIR = ASSETS_DIR / "references"
BGM_DIR = ASSETS_DIR / "bgm"
OUTPUTS_DIR = SERIES_DIR / "outputs"

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024  # Exact 3:4 avoids upstream Agnes 9:16 rotation defect
PAUSE_SEC = 0.14  # Snappy 2-3.5s anime pacing

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
if AGNES_BASE.endswith("/v1"):
    AGNES_BASE = AGNES_BASE[:-3]
AGNES_IMAGE_MODEL = os.environ.get("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip()
AGNES_VIDEO_MODEL = os.environ.get("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash").strip()
AGNES_MAX_RETRIES = int(os.environ.get("AGNES_MAX_RETRIES", "3"))
AGNES_RETRY_WAIT = float(os.environ.get("AGNES_RETRY_WAIT_SEC", "16"))

TTS_MODELS = [
    os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip() or "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
]

YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

_BANNED_3D_RE = [
    "photorealistic", "semi-realistic", "realistic photo", "realistic",
    "rim-lighting", "rim-light", "rim lighting", "rim light",
    "depth of field", "volumetric", "cinematic-free", "cinematic", "bokeh",
    "3d render", "3d", "pixar", "disney", "cgi", "blender",
    "unreal engine", "octane render", "glossy plastic skin",
]

_CUE_TAG_RE = re.compile(r"<[^>]+>")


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


def _sanitize_2d(text: str) -> str:
    cleaned = text
    for term in _BANNED_3D_RE:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,.")


def build_flat_2d_prompt(style_prefix: str, body: str) -> str:
    cleaned_body = _sanitize_2d(body.replace(style_prefix, ""))
    return f"{style_prefix}. {cleaned_body}. No text, no captions, no watermark, no logo."


# ---------------------------------------------------------------------------
# 1. Flat 2D Anime Image Generation & Pixel-Locked Mouth-Open Twin
# ---------------------------------------------------------------------------
def _png_to_data_uri(path: Path, max_side: int = 1024) -> str:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _try_agnes_image(
    prompt: str,
    out_path: Path,
    keys: list[str],
    negative_prompt: str,
    ref_images: list[Path] | None = None,
) -> bool:
    if not keys:
        return False
    url = f"{AGNES_BASE}/v1/images/generations"
    full_prompt = f"{prompt} Avoid: {negative_prompt}."
    data_uris = [_png_to_data_uri(p) for p in (ref_images or [])[:3] if p.exists()]
    payload_modes: list[dict[str, Any]] = []
    if data_uris:
        payload_modes.append({
            "model": AGNES_IMAGE_MODEL,
            "prompt": full_prompt,
            "size": "1K",
            "ratio": "3:4",
            "extra_body": {"image": data_uris, "response_format": "url"},
        })
    payload_modes.append({
        "model": AGNES_IMAGE_MODEL,
        "prompt": full_prompt,
        "size": f"{REF_W}x{REF_H}",
        "n": 1,
    })

    for payload in payload_modes:
        using_refs = "extra_body" in payload and "image" in payload.get("extra_body", {})
        for idx, key in enumerate(keys):
            for retry in range(2):
                try:
                    resp = requests.post(
                        url,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        json=payload,
                        timeout=(20, 140),
                    )
                    if resp.status_code == 200:
                        items = resp.json().get("data") or []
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
                                _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                                tag = f"i2i:{len(data_uris)}ref" if using_refs else "t2i"
                                print(f"[image] Agnes ({AGNES_IMAGE_MODEL}, {tag}, key#{idx+1}) -> {out_path.name}", flush=True)
                                return True
                    print(
                        f"[image] Agnes ({'i2i' if using_refs else 't2i'}) key#{idx+1} "
                        f"try#{retry+1} HTTP {resp.status_code}: {resp.text[:220]}",
                        flush=True,
                    )
                    if resp.status_code in (429, 503) and retry == 0:
                        time.sleep(6)
                        continue
                    break
                except Exception as exc:
                    print(f"[image] Agnes key#{idx+1} error: {str(exc)[:180]}", flush=True)
                    break
        if using_refs:
            print("[image] Agnes i2i unavailable; falling back to plain t2i...", flush=True)
    return False


def _composite_localized_mouth_edit(closed_png: Path, raw_open_png: Path, out_open_png: Path) -> tuple[bool, float]:
    """
    Keep background/eyes/hair/outfits 100% pixel-locked!
    Detect the mouth-change region between closed and edited open frame:
    - If changed pixel area is reasonable (0.04%..28%), composite smoothly via feathered mask.
    - If almost nothing changed (<0.04%), reject so we don't pretend lips moved.
    - If huge portion shifted (>28%), reject so background/face never flickers.
    """
    base = Image.open(closed_png).convert("RGB").resize((REF_W, REF_H), Image.Resampling.LANCZOS)
    edited = Image.open(raw_open_png).convert("RGB").resize((REF_W, REF_H), Image.Resampling.LANCZOS)

    diff_gray = ImageChops.difference(base, edited).convert("L")
    # Threshold out tiny JPEG/compression noise so only true drawn changes trigger the mask
    mask_bin = diff_gray.point(lambda p: 255 if p >= 26 else 0)
    hist = mask_bin.histogram()
    changed_px = hist[255]
    total_px = REF_W * REF_H
    pct = 100.0 * changed_px / total_px

    if pct < 0.03:
        return False, pct
    if pct > 32.0:
        # Image likely re-rendered globally; check if a tight center band exists anyway? Safer to reject flicker.
        return False, pct

    bbox = mask_bin.getbbox()
    if not bbox:
        return False, pct

    # Softly dilate + feather the changed region so mouth edge blends seamlessly onto locked base
    # MaxFilter(9) expands ~4px around drawn mouth lines, GaussianBlur(4) softens seam.
    soft_mask = mask_bin.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(radius=4))
    composited = Image.composite(edited, base, soft_mask)
    composited.save(out_open_png, "PNG")
    return True, pct


def generate_mouth_open_variant(
    closed_png: Path,
    speaker_en: str,
    emotion_style: str,
    out_open_png: Path,
    agnes_keys: list[str],
    negative_prompt: str,
) -> bool:
    """Create a flicker-free pixel-locked mouth-open twin for 2D anime kuchi-paku lip-sync."""
    if not agnes_keys or not closed_png.exists():
        return False

    low_em = emotion_style.lower()
    if any(k in low_em for k in ("shout", "angry", "rage", "scream", "panic", "explosive", "gasp", "shock")):
        mouth_shape = "clearly open in an expressive emotional talking/shouting shape showing subtle upper teeth/tongue"
    elif any(k in low_em for k in ("laugh", "grin", "cheerful", "playful", "teasing", "funny", "excited", "warm")):
        mouth_shape = "naturally open in a warm smiling/laughing talking anime mouth shape"
    elif any(k in low_em for k in ("whisper", "soft", "broken", "sad", "trembl", "hollow", "numb")):
        mouth_shape = "slightly parted open in a fragile soft emotional speaking anime mouth shape"
    else:
        mouth_shape = "naturally open mid-speech (classic flat 2D anime talking mouth shape)"

    edit_prompt = (
        f"Edit ONLY {speaker_en}'s mouth in the input anime image to be {mouth_shape}. "
        "Keep EVERY other pixel 100% strictly identical — exact same head position, face shape, eyes, "
        "eyebrows, hair, hands, clothes, background, lighting, colors, ink outlines, and framing. "
        "Do NOT shift the camera. Do NOT change any other character's face or mouth."
    )
    url = f"{AGNES_BASE}/v1/images/generations"
    payload = {
        "model": AGNES_IMAGE_MODEL,
        "prompt": f"{edit_prompt} Avoid: {negative_prompt}.",
        "size": "1K",
        "ratio": "3:4",
        "extra_body": {"image": [_png_to_data_uri(closed_png)], "response_format": "url"},
    }
    raw_tmp = out_open_png.with_name(f"{out_open_png.stem}_raw.png")
    for attempt in range(2):
        for idx, key in enumerate(agnes_keys):
            try:
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=(20, 140),
                )
                if resp.status_code == 200:
                    items = resp.json().get("data") or []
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
                            _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(raw_tmp, "PNG")
                            ok, pct = _composite_localized_mouth_edit(closed_png, raw_tmp, out_open_png)
                            raw_tmp.unlink(missing_ok=True)
                            if ok:
                                print(f"[lip-sync] Pixel-locked mouth-open twin for {speaker_en} ({pct:.2f}% delta) -> {out_open_png.name}", flush=True)
                                return True
                            print(f"[lip-sync] Edit rejected ({pct:.2f}% delta) for {speaker_en} try#{attempt+1}; retrying...", flush=True)
                            break
                print(f"[lip-sync] Agnes mouth-edit key#{idx+1} HTTP {resp.status_code}: {resp.text[:200]}", flush=True)
                if resp.status_code in (429, 503):
                    time.sleep(5)
            except Exception as exc:
                print(f"[lip-sync] Agnes mouth-edit key#{idx+1} error: {str(exc)[:160]}", flush=True)
        raw_tmp.unlink(missing_ok=True)
    return False


def _try_cloudflare_image(prompt: str, out_path: Path, negative_prompt: str) -> bool:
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
                print(f"[image] Cloudflare Flux -> {out_path.name}", flush=True)
                return True
        print(f"[image] Cloudflare HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
    except Exception as exc:
        print(f"[image] Cloudflare error: {str(exc)[:140]}", flush=True)
    return False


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
                    print(f"[image] Gemini 2.5 Flash Image -> {out_path.name}", flush=True)
                    return True
    except Exception as exc:
        print(f"[image] Gemini 2.5 Flash Image skipped: {str(exc)[:160]}", flush=True)
    return False


def _try_pollinations_image(prompt: str, out_path: Path, seed: int, negative_prompt: str) -> bool:
    key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    q = urllib.parse.quote(prompt[:900], safe="")
    neg = urllib.parse.quote(negative_prompt, safe="")
    headers = {"User-Agent": "abhijeet-prachi-bot/1.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    candidates = [
        f"https://image.pollinations.ai/prompt/{q}?width={REF_W}&height={REF_H}&model=flux-anime&guidance=8.5&negative_prompt={neg}&seed={seed}&nologo=true",
        f"https://image.pollinations.ai/prompt/{q}?width={REF_W}&height={REF_H}&model=flux&seed={seed}&nologo=true",
    ]
    for url in candidates:
        try:
            resp = requests.get(url, headers=headers, timeout=(15, 60))
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/") and len(resp.content) > 15_000:
                _fit_cover(Image.open(io.BytesIO(resp.content)), REF_W, REF_H).save(out_path, "PNG")
                print(f"[image] Pollinations -> {out_path.name}", flush=True)
                return True
            print(f"[image] Pollinations HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
        except Exception as exc:
            print(f"[image] Pollinations error: {str(exc)[:140]}", flush=True)
    return False


def generate_flat_2d_image(
    body_prompt: str,
    chars_cfg: dict[str, Any],
    out_path: Path,
    seed: int,
    agnes_keys: list[str],
    ref_images: list[Path] | None = None,
) -> Path:
    style_prefix = str(chars_cfg["style_prefix"]).strip()
    negative_prompt = str(chars_cfg["negative_prompt"]).strip()
    prompt = build_flat_2d_prompt(style_prefix, body_prompt)
    print(f"[image] Prompt -> {out_path.name}: {prompt[:300]}...", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _try_agnes_image(prompt, out_path, agnes_keys, negative_prompt, ref_images=ref_images):
        return out_path
    if _try_cloudflare_image(prompt, out_path, negative_prompt):
        return out_path
    if _try_gemini_image(prompt, out_path):
        return out_path
    if _try_pollinations_image(prompt, out_path, seed, negative_prompt):
        return out_path
    raise RuntimeError(f"All image providers failed for {out_path.name}")


def generate_all_references(chars_cfg: dict[str, Any], only_chars: list[str], force: bool = False) -> list[Path]:
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    agnes_keys = load_agnes_keys()
    cast_order: list[str] = chars_cfg.get("cast_order") or list(chars_cfg["characters"].keys())
    targets = [c for c in cast_order if (not only_chars or c in only_chars)]
    if not targets:
        raise ValueError(f"No matching character IDs in {only_chars}")

    saved: list[Path] = []
    for idx, cid in enumerate(targets):
        char = chars_cfg["characters"][cid]
        out_png = REFS_DIR / f"{cid}.png"
        if out_png.exists() and out_png.stat().st_size > 15_000 and not force:
            print(f"[refs] Reusing locked reference -> {out_png.name}", flush=True)
            saved.append(out_png)
            continue
        body = (
            f"Character design reference portrait sheet of {char['visual_lock']}. "
            f"{char['ref_pose']}. "
            "Consistent proportions, clean uncluttered background, crisp bold dark ink line art."
        )
        seed = 5300 + idx * 23
        generate_flat_2d_image(body, chars_cfg, out_png, seed, agnes_keys)
        saved.append(out_png)
        time.sleep(1.5)
    print(f"[refs] DONE! Saved {len(saved)} locked character reference PNGs in {REFS_DIR}", flush=True)
    return saved


# ---------------------------------------------------------------------------
# 2. Expressive Hindi TTS (gemini-3.8-flash-tts primary, 24 kHz mono WAV)
# ---------------------------------------------------------------------------
def _ensure_wav_24k_mono(raw: bytes) -> bytes:
    if raw[:4] == b"RIFF":
        return raw
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(raw)
    return buf.getvalue()


def _make_silence_wav(out_wav: Path, dur_s: float = 2.6, sr: int = 24000) -> Path:
    n = int(sr * dur_s)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n)
    return out_wav


def _extract_audio_bytes_from_interaction(resp: Any) -> bytes:
    oa = getattr(resp, "output_audio", None)
    if oa is not None and getattr(oa, "data", None):
        d = oa.data
        return base64.b64decode(d) if isinstance(d, str) else bytes(d)
    for out in getattr(resp, "outputs", None) or []:
        data = getattr(out, "data", None)
        otype = str(getattr(out, "type", "")).lower()
        if data and ("audio" in otype or len(str(data)) > 1000):
            return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    return b""


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def _strip_cue_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _CUE_TAG_RE.sub("", text)).strip()


def load_gemini_keys() -> list[str]:
    keys: list[str] = []
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        val = os.environ.get(name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def synthesize_hindi_wav(shot: dict[str, Any], chars_cfg: dict[str, Any], out_wav: Path) -> Path:
    text = str(shot.get("dialogue_hi") or "").strip()
    spoken_clean = _strip_cue_tags(text).strip(".… ")
    # Special silent beat (e.g. EP 10 smash-cut to black finale)
    if not spoken_clean or shot.get("fx_hint") == "silence_black":
        print(f"[tts] Silent dramatic beat for {shot['id']} -> 2.80s silence", flush=True)
        return _make_silence_wav(out_wav, dur_s=2.8)

    gemini_keys = load_gemini_keys()
    if not gemini_keys:
        raise RuntimeError("GEMINI_API_KEY is required for expressive Hindi TTS (gemini-3.8-flash-tts).")

    speaker = str(shot.get("speaker") or "narrator").strip()
    if speaker == "narrator":
        sp_cfg = chars_cfg.get("narrator") or {"voice": "Charon", "default_style": "emotional Hindi narrator"}
    else:
        sp_cfg = chars_cfg["characters"].get(speaker) or chars_cfg["narrator"]

    voice = str(sp_cfg.get("voice") or "Charon").strip()
    base_style = str(shot.get("emotion_style") or sp_cfg.get("default_style") or "expressive natural Hindi").strip()
    fx_hint = str(shot.get("fx_hint") or "").strip().lower()
    mood_hint = {
        "rain": "intimate tense monsoon storm emotion, grounded pacing",
        "heartbreak": "fragile aching emotional depth, trembling quiet honesty",
        "comedy": "snappy upbeat comedic timing, playful lively Hindi energy",
        "warm_dust": "nostalgic warm school-day golden-hour tenderness",
        "romance": "soft heartfelt natural warmth and innocence",
        "cliffhanger": "gripping suspenseful pause and dramatic tension",
    }.get(fx_hint, "")
    style = f"{base_style}; scene mood: {mood_hint}" if mood_hint else base_style

    from google import genai
    last_err: Exception | None = None
    for k_idx, api_key in enumerate(gemini_keys):
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 90_000})
        for model_name in TTS_MODELS:
            attempts = [28.0, 28.0] if "3.8" in model_name else ([45.0] if "3.1" in model_name else [45.0, 45.0])
            for a_idx, t_sec in enumerate(attempts):
                try:
                    clean_t = _strip_cue_tags(text).replace("…", ", ").strip()
                    clean_s = re.sub(r"\bwhisper\b", "soft quiet speaking voice", style, flags=re.IGNORECASE)
                    use_text = clean_t if a_idx > 0 else text
                    use_style = clean_s if a_idx > 0 else style
                    if "3.8" in model_name:
                        resp = _call_with_timeout(
                            lambda m=model_name, ut=use_text, us=use_style: client.interactions.create(
                                model=m,
                                input=[
                                    {
                                        "type": "user_input",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": ut,
                                                "annotations": [{"type": "speech_metadata", "style": us}],
                                            }
                                        ],
                                    }
                                ],
                                response_format={"type": "audio"},
                                generation_config={"speech_config": [{"voice": voice}]},
                            ),
                            timeout_sec=t_sec,
                        )
                        raw = _extract_audio_bytes_from_interaction(resp)
                        if raw:
                            out_wav.parent.mkdir(parents=True, exist_ok=True)
                            out_wav.write_bytes(_ensure_wav_24k_mono(raw))
                            tag = "clean" if a_idx > 0 else "full"
                            print(f"[tts] {shot['id']} ({model_name}, key#{k_idx+1}, {tag}, speaker={speaker}, voice={voice}) -> {_probe_duration(out_wav):.2f}s", flush=True)
                            return out_wav
                    else:
                        prompt = f"Speak ONLY the following natural conversational Hindi line with this emotion ({use_style}):\n\n{use_text}"
                        resp = _call_with_timeout(
                            lambda m=model_name, pr=prompt: client.models.generate_content(
                                model=m,
                                contents=pr,
                                config={
                                    "response_modalities": ["AUDIO"],
                                    "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": voice}}},
                                },
                            ),
                            timeout_sec=t_sec,
                        )
                        for cand in getattr(resp, "candidates", None) or []:
                            for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                                inline = getattr(part, "inline_data", None)
                                if inline and getattr(inline, "data", None):
                                    raw = base64.b64decode(inline.data) if isinstance(inline.data, str) else bytes(inline.data)
                                    out_wav.parent.mkdir(parents=True, exist_ok=True)
                                    out_wav.write_bytes(_ensure_wav_24k_mono(raw))
                                    print(f"[tts] {shot['id']} ({model_name}, key#{k_idx+1}, speaker={speaker}, voice={voice}) -> {_probe_duration(out_wav):.2f}s", flush=True)
                                    return out_wav
                    raise RuntimeError(f"Empty audio returned by {model_name}")
                except Exception as exc:
                    last_err = exc
                    print(f"[tts] {model_name} key#{k_idx+1} try#{a_idx+1} skipped for {shot['id']}: {str(exc)[:180]}", flush=True)
                    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                        break
                    time.sleep(2.0)

    raise RuntimeError(f"All Gemini TTS models failed for {shot['id']}. Last error: {last_err}")


# ---------------------------------------------------------------------------
# 3. Optional Real AI Video Backends (Agnes AI I2V -> HF ZeroGPU)
# ---------------------------------------------------------------------------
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


def generate_agnes_i2v_clip(
    image_path: Path,
    motion_prompt: str,
    seconds: int,
    agnes_keys: list[str],
    start_key_idx: int,
    out_mp4: Path,
) -> tuple[Path, int]:
    if not agnes_keys:
        raise RuntimeError("AGNES_API_KEY is missing.")
    locked_prefix = (
        "Keep all characters' exact faces, hairstyles, and clothing strictly identical to the starting image. "
        "Do not morph or change any character. "
    )
    prompt = f"{locked_prefix}{motion_prompt}".strip()
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": AGNES_VIDEO_MODEL,
        "mode": "keyframe",
        "prompt": prompt,
        "first_frame": f"data:image/png;base64,{b64}",
        "seconds": int(max(4, min(5, seconds))),
        "n": 1,
    }
    url = f"{AGNES_BASE}/v1/videos"
    last_status = 0
    last_body = ""
    for attempt in range(1, AGNES_MAX_RETRIES + 1):
        k_idx = (start_key_idx + attempt - 1) % len(agnes_keys)
        key = agnes_keys[k_idx]
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=(20, 90),
        )
        last_status = resp.status_code
        last_body = resp.text[:600]
        print(
            f"[agnes-i2v] POST {url} shot={out_mp4.stem} attempt={attempt}/{AGNES_MAX_RETRIES} "
            f"key=#{k_idx+1} -> HTTP {last_status} | body={last_body}",
            flush=True,
        )
        if last_status in (200, 201, 202):
            body = resp.json()
            vid = str(body.get("id") or body.get("video_id") or (body.get("data") or {}).get("id") or "").strip()
            if not vid:
                raise RuntimeError(f"Agnes POST HTTP {last_status} missing video_id: {last_body}")
            _poll_and_download_agnes(vid, key, out_mp4)
            return out_mp4, k_idx + 1
        if last_status in (429, 503) and attempt < AGNES_MAX_RETRIES:
            time.sleep(AGNES_RETRY_WAIT)
            continue
        break
    raise RuntimeError(f"Agnes AI I2V failed for {out_mp4.stem}: HTTP {last_status} | body={last_body}")


_EXHAUSTED_HF_TOKENS: set[int] = set()


def _is_zerogpu_quota_error(msg: str) -> bool:
    low = msg.lower()
    return "zerogpu quota" in low or "exceeded your free" in low or "quota" in low


def _extract_gradio_video_path(result: Any) -> str:
    if isinstance(result, str) and result.strip():
        return result.strip()
    if isinstance(result, dict):
        return str(result.get("video") or result.get("path") or result.get("url") or "").strip()
    if isinstance(result, (list, tuple)) and result:
        return _extract_gradio_video_path(result[0])
    return ""


def _save_gradio_video(src: str, out_mp4: Path) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if src.startswith(("http://", "https://")):
        r = requests.get(src, timeout=(20, 120))
        r.raise_for_status()
        out_mp4.write_bytes(r.content)
    else:
        shutil.copy2(src, out_mp4)
    if not out_mp4.exists() or out_mp4.stat().st_size < 25_000:
        raise RuntimeError(f"Saved HF video is missing or too small: {out_mp4}")
    return out_mp4


def generate_hf_i2v_clip(image_path: Path, motion_prompt: str, seconds: int, out_mp4: Path) -> str:
    tokens = load_hf_tokens()
    if not tokens:
        raise RuntimeError("HF_TOKEN is not set.")
    from gradio_client import Client, handle_file

    locked_prefix = (
        "Keep all characters' exact faces, hairstyles, and clothing strictly identical to the starting image. "
        "Do not morph or change any character. "
    )
    prompt = f"{locked_prefix}{motion_prompt}".strip()
    neg_prompt = (
        "static picture, still image, 3d render, pixar, cgi, blurry, distorted face, "
        "extra limbs, text, watermark, subtitles, changed outfits, low quality"
    )
    dur = float(max(3.0, min(4.0, float(seconds or 4))))
    errors: list[str] = []
    active = [i for i in range(len(tokens)) if i not in _EXHAUSTED_HF_TOKENS]
    if not active:
        raise RuntimeError("All configured HF_TOKEN accounts exhausted their free ZeroGPU quota.")

    for t_idx in active:
        hf_token = tokens[t_idx]
        tag = f"HF#{t_idx + 1}"
        try:
            print(f"[{tag}] Trying Lightricks/ltx-video-distilled ({dur:.1f}s)...", flush=True)
            client = Client("Lightricks/ltx-video-distilled", token=hf_token)
            result = _call_with_timeout(
                lambda: client.predict(
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    input_image_filepath=handle_file(str(image_path)),
                    input_video_filepath=None,
                    height_ui=704,
                    width_ui=512,
                    mode="image-to-video",
                    duration_ui=dur,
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
                raise RuntimeError(f"No video returned: {str(result)[:200]}")
            _save_gradio_video(vid_path, out_mp4)
            return "hf_ltx_video_distilled"
        except Exception as exc:
            errors.append(f"{tag} ltx: {exc}")
            print(f"[{tag}] ltx failed: {str(exc)[:180]}", flush=True)
            if _is_zerogpu_quota_error(str(exc)):
                _EXHAUSTED_HF_TOKENS.add(t_idx)
                continue

        try:
            print(f"[{tag}] Trying DeepRat/LTX-Video-ZeroGPU-Optimized ({dur:.1f}s)...", flush=True)
            client = Client("DeepRat/LTX-Video-ZeroGPU-Optimized", token=hf_token)
            result = _call_with_timeout(
                lambda: client.predict(
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    input_image_filepath=handle_file(str(image_path)),
                    input_video_filepath=None,
                    height_ui=704,
                    width_ui=512,
                    mode="image-to-video",
                    duration_ui=dur,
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
                raise RuntimeError(f"No video returned: {str(result)[:200]}")
            _save_gradio_video(vid_path, out_mp4)
            return "hf_deeprat_ltx"
        except Exception as exc:
            errors.append(f"{tag} deeprat: {exc}")
            print(f"[{tag}] deeprat failed: {str(exc)[:180]}", flush=True)
            if _is_zerogpu_quota_error(str(exc)):
                _EXHAUSTED_HF_TOKENS.add(t_idx)

    raise RuntimeError("All HF ZeroGPU I2V Spaces failed: " + " | ".join(errors))


# ---------------------------------------------------------------------------
# 4. 2D Kuchi-Paku RMS Lip-Sync + Scene-Matched Camera & 2-Layer Atmosphere FX
# ---------------------------------------------------------------------------
def _make_rain_layer_png(out_png: Path, seed: int, count: int, width_px: int, alpha_range: tuple[int, int], len_range: tuple[int, int]) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _ in range(count):
        x = rng.randint(0, OUT_W - 1)
        y = rng.randint(0, OUT_H - 1)
        length = rng.randint(*len_range)
        dx = -int(length * 0.18)
        col = (205, 228, 255, rng.randint(*alpha_range))
        for sy in (0, -OUT_H, OUT_H):
            draw.line([(x, y + sy), (x + dx, y + sy + length)], fill=col, width=width_px)
    img.save(out_png, "PNG")
    return out_png


def _make_petals_png(out_png: Path, seed: int, count: int = 24) -> Path:
    rng = random.Random(seed)
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    palette = [(255, 198, 214, 155), (255, 232, 200, 140), (255, 174, 196, 145)]
    for _ in range(count):
        x = rng.randint(0, OUT_W - 1)
        y = rng.randint(0, OUT_H - 1)
        rx = rng.randint(6, 13)
        ry = rng.randint(3, 7)
        col = rng.choice(palette)
        for sy in (0, -OUT_H, OUT_H):
            draw.ellipse((x - rx, y + sy - ry, x + rx, y + sy + ry), fill=col)
    img.save(out_png, "PNG")
    return out_png


def _make_warm_dust_png(out_png: Path, seed: int, count: int = 34) -> Path:
    rng = random.Random(seed)
    glow = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    core = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    gd, cd = ImageDraw.Draw(glow), ImageDraw.Draw(core)
    for _ in range(count):
        x = rng.randint(30, OUT_W - 30)
        y = rng.randint(40, OUT_H - 40)
        r = rng.randint(2, 6)
        a = rng.randint(55, 130)
        for sy in (0, -OUT_H, OUT_H):
            gd.ellipse((x - r * 3, y + sy - r * 3, x + r * 3, y + sy + r * 3), fill=(255, 215, 128, a // 2))
            cd.ellipse((x - r, y + sy - r, x + r, y + sy + r), fill=(255, 245, 205, min(220, a + 55)))
    Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=9)), core).save(out_png, "PNG")
    return out_png


def _wav_mouth_open_flags(wav_path: Path, total_frames: int) -> list[bool]:
    """Compute 24fps speaking mouth-open flags from Hindi WAV RMS envelope with hysteresis."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return [(i // 4) % 2 == 1 for i in range(total_frames)]
    if sw != 2 or sr <= 0 or not raw:
        return [False] * total_frames
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch > 1:
        samples = samples[::ch]
    spf = max(1, int(round(sr / OUT_FPS)))
    rms_vals: list[float] = []
    for f in range(total_frames):
        st = f * spf
        chunk = samples[st:st + spf]
        if not chunk:
            rms_vals.append(0.0)
        else:
            rms_vals.append(math.sqrt(sum(s * s for s in chunk) / len(chunk)))
    peak = max(rms_vals) if rms_vals else 0.0
    if peak < 150.0:
        return [False] * total_frames
    hi_th = peak * 0.22
    lo_th = peak * 0.13
    flags: list[bool] = []
    state = False
    hold = 0
    for r in rms_vals:
        if hold > 0:
            hold -= 1
            flags.append(state)
            continue
        if not state and r >= hi_th:
            state = True
            hold = 1
        elif state and r <= lo_th:
            state = False
            hold = 1
        flags.append(state)
    return flags


def _build_kuchipaku_base_mp4(closed_png: Path, open_png: Path, wav_path: Path, dur_s: float, out_mp4: Path) -> Path:
    frames = max(48, int(round(dur_s * OUT_FPS)))
    flags = _wav_mouth_open_flags(wav_path, frames)
    frame_dir = out_mp4.parent / f"_kp_{out_mp4.stem}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    seq_txt = frame_dir / "seq.txt"
    closed_abs = closed_png.resolve()
    open_abs = open_png.resolve()
    fd = 1.0 / OUT_FPS
    lines = []
    for is_open in flags:
        p = open_abs if is_open else closed_abs
        lines.append(f"file '{p}'\nduration {fd:.6f}")
    lines.append(f"file '{closed_abs}'")
    seq_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(seq_txt),
            "-vf", f"scale={REF_W}:{REF_H},fps={OUT_FPS},format=yuv420p",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            str(out_mp4),
        ],
        check=True,
    )
    shutil.rmtree(frame_dir, ignore_errors=True)
    open_pct = 100.0 * sum(flags) / max(1, len(flags))
    print(f"[lip-sync] 24fps kuchi-paku base -> {out_mp4.name} (mouth open {open_pct:.0f}% of frames)", flush=True)
    return out_mp4


def _build_speaking_motion_prompt(shot: dict[str, Any], chars_cfg: dict[str, Any]) -> str:
    base = str(shot.get("motion_prompt") or "").strip()
    speaker = str(shot.get("speaker") or "narrator").strip()
    if speaker == "narrator" or speaker not in chars_cfg.get("characters", {}):
        return base
    sp_name = chars_cfg["characters"][speaker].get("name_en", speaker.title())
    lip_clause = (
        f"SPEAKING CHARACTER LIP-SYNC: {sp_name} faces clearly toward camera with unobstructed mouth, "
        "lips opening and closing naturally while speaking expressive Hindi dialogue, expressive brows, blinking. "
    )
    return base if "LIP-SYNC" in base else f"{lip_clause}{base}"


def _palette_grade(palette: str, fx_hint: str) -> str:
    # Base episode arc grade
    if palette == "warm_golden":
        base = "colorbalance=rs=0.04:gs=0.01:bs=-0.04:rh=0.05:gh=0.02:bh=-0.03"
    elif palette == "stormy_teal":
        base = "colorbalance=rs=-0.04:gs=0.00:bs=0.06:rm=-0.02:gm=0.01:bm=0.04"
    elif palette == "dark_slate":
        base = "colorbalance=rs=-0.05:gs=-0.03:bs=0.05"
    else:  # silence_shadow
        base = "colorbalance=rs=-0.03:gs=-0.03:bs=0.02"

    if fx_hint == "rain":
        return f"eq=brightness=-0.025:contrast=1.08:saturation=0.88,{base},vignette=PI/4.4"
    if fx_hint == "heartbreak":
        return f"eq=brightness='-0.03+0.008*sin(t*0.9)':contrast=1.06:saturation=0.80:eval=frame,{base},vignette=PI/4.2"
    if fx_hint == "comedy":
        return "eq=brightness='0.022+0.012*sin(t*2.6)':contrast=1.06:saturation=1.12:eval=frame"
    if fx_hint == "warm_dust":
        return f"eq=brightness='0.015+0.010*sin(t*1.1)':contrast=1.04:saturation=1.08:eval=frame,{base},vignette=PI/5.6"
    if fx_hint == "romance":
        return f"eq=brightness='0.012+0.009*sin(t*1.0)':contrast=1.04:saturation=1.07:eval=frame,{base},vignette=PI/5.8"
    if fx_hint == "cliffhanger":
        return f"eq=brightness=-0.02:contrast=1.10:saturation=0.92,{base},vignette=PI/4.0"
    if fx_hint == "silence_black":
        return "eq=brightness=-1.0:contrast=1.0"
    return f"eq=contrast=1.04,{base}"


def render_scene_2d_clip(
    image_path: Path,
    shot_idx: int,
    dur_s: float,
    out_mp4: Path,
    shot: dict[str, Any],
    palette: str,
    open_mouth_png: Path | None = None,
    wav_path: Path | None = None,
) -> str:
    """Render scene-matched 2D anime clip with optional pixel-locked kuchi-paku lip-sync & 2-layer FX."""
    dur = max(2.2, float(dur_s))
    frames = max(48, int(round(dur * OUT_FPS)))
    up_w, up_h = OUT_W * 2, OUT_H * 2
    pw, ph = int(OUT_W * 1.24), int(OUT_H * 1.24)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    angle = str(shot.get("camera_angle") or "").lower()
    fx_hint = str(shot.get("fx_hint") or "romance").lower()

    kp_base: Path | None = None
    has_lip_sync = False
    if fx_hint != "silence_black" and open_mouth_png is not None and open_mouth_png.exists() and wav_path is not None and wav_path.exists():
        kp_base = out_mp4.with_name(f"{out_mp4.stem}_kp_base.mp4")
        _build_kuchipaku_base_mp4(image_path, open_mouth_png, wav_path, dur, kp_base)
        src_path = kp_base
        is_video_in = True
        has_lip_sync = True
    else:
        src_path = image_path
        is_video_in = False

    zp_d = 1 if is_video_in else frames
    use_loop = False
    if fx_hint == "silence_black":
        use_loop = True
        cam_vf = f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},fps={OUT_FPS},setsar=1"
        cam_tag = "black_still"
    elif re.search(r"\b(handheld|tracking|chase|action)\b", angle):
        use_loop = not is_video_in
        cam_vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:"
            f"x='(iw-{OUT_W})/2+22*sin(t*13.5)+12*cos(t*7.2)':"
            f"y='(ih-{OUT_H})/2+18*cos(t*11.1)+10*sin(t*8.7)'"
        )
        cam_tag = "handheld_shake"
    elif any(k in angle for k in ("dutch", "tilted")):
        sign = 1 if shot_idx % 2 == 0 else -1
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"rotate={sign * 0.036:.4f}:fillcolor=black@1,"
            f"zoompan=z='1.12+0.10*(0.5-0.5*cos(PI*on/{frames}))':"
            f"x='iw/2-(iw/zoom/2)':y='(ih*0.46)-(ih/zoom*0.46)':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )
        cam_tag = "dutch_tension"
    elif "low-angle" in angle or "power" in angle:
        use_loop = not is_video_in
        cam_vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:"
            f"x='(iw-{OUT_W})/2':"
            f"y='(ih-{OUT_H})*(0.85-0.65*(0.5-0.5*cos(PI*t/{dur:.3f})))'"
        )
        cam_tag = "low_power_tiltup"
    elif any(k in angle for k in ("reaction", "funny", "comedy")) or fx_hint == "comedy":
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.03+0.10*(0.5-0.5*cos(PI*on/{frames}))+0.018*sin(on*0.50)*exp(-on/16)':"
            f"x='iw/2-(iw/zoom/2)':y='(ih*0.42)-(ih/zoom*0.42)':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )
        cam_tag = "comedy_pop"
    elif any(k in angle for k in ("over-the-shoulder", "ots")):
        use_loop = not is_video_in
        cam_vf = (
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
            f"crop={OUT_W}:{OUT_H}:"
            f"x='(iw-{OUT_W})*(0.20+0.58*(0.5-0.5*cos(PI*t/{dur:.3f})))':"
            f"y='(ih-{OUT_H})*(0.42+0.04*sin(t*1.2))'"
        )
        cam_tag = "ots_drift"
    elif any(k in angle for k in ("extreme close-up", "ecu", "macro", "close-up")):
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.02+0.14*(0.5-0.5*cos(PI*on/{frames}))':"
            f"x='iw/2-(iw/zoom/2)':y='(ih*0.42)-(ih/zoom*0.42)':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )
        cam_tag = "ecu_macro"
    elif any(k in angle for k in ("cliffhanger", "silhouette")) or fx_hint == "cliffhanger":
        cam_vf = (
            f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
            f"zoompan=z='1.16-0.14*(0.5-0.5*cos(PI*on/{frames}))':"
            f"x='iw/2-(iw/zoom/2)':y='(ih*0.48)-(ih/zoom*0.48)':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
        )
        cam_tag = "cliff_pullback"
    else:
        if shot_idx % 2 == 0:
            cam_vf = (
                f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},"
                f"zoompan=z='1.0+0.13*(0.5-0.5*cos(PI*on/{frames}))':"
                f"x='(iw*0.47)-(iw/zoom*0.47)+on*0.25':"
                f"y='(ih*0.48)-(ih/zoom*0.48)':d={zp_d}:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
            )
            cam_tag = "wide_crane"
        else:
            use_loop = not is_video_in
            cam_vf = (
                f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
                f"crop={OUT_W}:{OUT_H}:"
                f"x='(iw-{OUT_W})*(0.76-0.52*(0.5-0.5*cos(PI*t/{dur:.3f})))':"
                f"y='(ih-{OUT_H})*(0.54-0.18*(0.5-0.5*cos(PI*t/{dur:.3f})))'"
            )
            cam_tag = "med_pan"

    grade = _palette_grade(palette, fx_hint)
    tmp_overlays: list[Path] = []
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if use_loop:
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(src_path)])
    else:
        cmd.extend(["-i", str(src_path)])

    if fx_hint == "rain":
        rain_bg = out_mp4.with_name(f"{out_mp4.stem}_rain_bg.png")
        rain_fg = out_mp4.with_name(f"{out_mp4.stem}_rain_fg.png")
        _make_rain_layer_png(rain_bg, 9100 + shot_idx * 17, count=110, width_px=1, alpha_range=(45, 90), len_range=(36, 86))
        _make_rain_layer_png(rain_fg, 9200 + shot_idx * 29, count=65, width_px=3, alpha_range=(75, 138), len_range=(75, 155))
        tmp_overlays.extend([rain_bg, rain_fg])
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(rain_bg)])
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(rain_fg)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[rb1][rb2];"
            f"[2:v]format=rgba,split=2[rf1][rf2];"
            f"[bg][rb1]overlay=x='0':y='mod(t*760,{OUT_H})':format=auto[l1];"
            f"[l1][rb2]overlay=x='0':y='mod(t*760,{OUT_H})-{OUT_H}':format=auto[l2];"
            f"[l2][rf1]overlay=x='0':y='mod(t*1320,{OUT_H})':format=auto[l3];"
            f"[l3][rf2]overlay=x='0':y='mod(t*1320,{OUT_H})-{OUT_H}':format=auto,format=yuv420p[vout]"
        )
    elif fx_hint == "warm_dust":
        dust_png = out_mp4.with_name(f"{out_mp4.stem}_dust.png")
        _make_warm_dust_png(dust_png, 9300 + shot_idx * 31)
        tmp_overlays.append(dust_png)
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(dust_png)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[d1][d2];"
            f"[bg][d1]overlay=x='sin(t*0.8)*26':y='{OUT_H}-mod(t*42,{OUT_H})':format=auto[t1];"
            f"[t1][d2]overlay=x='sin(t*0.8)*26':y='-mod(t*42,{OUT_H})':format=auto,format=yuv420p[vout]"
        )
    elif fx_hint == "romance":
        petals_png = out_mp4.with_name(f"{out_mp4.stem}_petals.png")
        _make_petals_png(petals_png, 9400 + shot_idx * 37)
        tmp_overlays.append(petals_png)
        cmd.extend(["-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur:.3f}", "-i", str(petals_png)])
        fc = (
            f"[0:v]{cam_vf},{grade}[bg];"
            f"[1:v]format=rgba,split=2[p1][p2];"
            f"[bg][p1]overlay=x='sin(t*1.1)*32':y='mod(t*82,{OUT_H})':format=auto[t1];"
            f"[t1][p2]overlay=x='sin(t*1.1)*32':y='mod(t*82,{OUT_H})-{OUT_H}':format=auto,format=yuv420p[vout]"
        )
    else:
        fc = f"[0:v]{cam_vf},{grade},format=yuv420p[vout]"

    cmd.extend([
        "-filter_complex", fc,
        "-map", "[vout]",
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)
    for ov in tmp_overlays:
        ov.unlink(missing_ok=True)
    if kp_base is not None:
        kp_base.unlink(missing_ok=True)
    tag = f"kuchipaku_2d_{fx_hint}" if has_lip_sync else f"scene_2d_{fx_hint}"
    print(f"[2D-FX] Shot {shot_idx+1} cam={cam_tag} fx={fx_hint} lip_sync={has_lip_sync} -> {out_mp4.name} ({dur:.2f}s)", flush=True)
    return tag


# ---------------------------------------------------------------------------
# 5. FFmpeg Assembly (Audio-Synced Cuts, Palette Transitions, Loudnorm, Heartbeat)
# ---------------------------------------------------------------------------
def _find_hindi_font() -> str:
    for p in (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    ):
        if Path(p).exists():
            return p
    return ""


_SPEAKER_COLORS: dict[str, tuple[int, int, int]] = {
    "abhijeet": (226, 232, 240),  # crisp slate-white matching checked shirt
    "prachi": (249, 168, 212),    # pastel pink kurti
    "tejas": (254, 243, 199),     # cream kurta
    "father": (248, 113, 113),    # stern crimson-red alert
    "sameer": (250, 204, 21),     # mustard-yellow hoodie
    "aryan": (96, 165, 250),      # dark denim blue
    "narrator": (229, 231, 235),  # neutral white
}


def _find_latin_bold_font() -> str:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ):
        if Path(p).exists():
            return p
    return ""


def _draw_top_ep_badge(
    draw: ImageDraw.ImageDraw,
    ep_num_label: str,
    series_hi: str,
    hi_font_path: str,
    accent: tuple[int, int, int],
) -> None:
    if not ep_num_label:
        return
    lat_path = _find_latin_bold_font() or hi_font_path
    ep_font = ImageFont.truetype(lat_path, 38) if lat_path else ImageFont.load_default()
    eb = draw.textbbox((0, 0), ep_num_label, font=ep_font)
    ew, eh = eb[2] - eb[0], eb[3] - eb[1]
    px0, py0 = 46, 78
    pw, ph = ew + 82, max(62, eh + 28)
    draw.rounded_rectangle((px0, py0, px0 + pw, py0 + ph), radius=ph // 2, fill=(10, 14, 24, 212), outline=(*accent, 235), width=3)
    draw.ellipse((px0 + 20, py0 + ph // 2 - 9, px0 + 38, py0 + ph // 2 + 9), fill=(*accent, 255))
    tx = px0 + 50
    ty = py0 + (ph - eh) // 2 - eb[1]
    draw.text((tx + 2, ty + 2), ep_num_label, font=ep_font, fill=(0, 0, 0, 220))
    draw.text((tx, ty), ep_num_label, font=ep_font, fill=(255, 255, 255, 255))

    if series_hi and hi_font_path:
        s_font = ImageFont.truetype(hi_font_path, 32)
        sb = draw.textbbox((0, 0), series_hi, font=s_font)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        spw, sph = sw + 52, max(62, sh + 26)
        sx0 = OUT_W - 46 - spw
        draw.rounded_rectangle((sx0, py0, sx0 + spw, py0 + sph), radius=sph // 2, fill=(10, 14, 24, 190), outline=(*accent, 185), width=2)
        stx = sx0 + (spw - sw) // 2 - sb[0]
        sty = py0 + (sph - sh) // 2 - sb[1]
        draw.text((stx + 1, sty + 1), series_hi, font=s_font, fill=(0, 0, 0, 210))
        draw.text((stx, sty), series_hi, font=s_font, fill=(255, 255, 255, 245))


def _render_subtitle_overlay(
    text: str,
    speaker_hi: str,
    out_png: Path,
    speaker_id: str = "narrator",
    ep_label: str = "",
    ep_accent: tuple[int, int, int] = (253, 230, 138),
) -> Path:
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_path = _find_hindi_font()
    if ep_label:
        _draw_top_ep_badge(draw, ep_label, "आख़िरी बेंच से ख़ामोशी तक", font_path, ep_accent)

    clean_text = _strip_cue_tags(text)
    if not clean_text or not clean_text.strip(".… "):
        img.save(out_png, "PNG")
        return out_png

    if font_path:
        font = ImageFont.truetype(font_path, 48)
        name_font = ImageFont.truetype(font_path, 34)
    else:
        font = ImageFont.load_default()
        name_font = font

    words = clean_text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) > 28 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)

    accent = _SPEAKER_COLORS.get(speaker_id, (255, 214, 102))
    box_h = 62 * len(lines) + 28
    y0 = OUT_H - 350 - box_h // 2
    left, right = 64, OUT_W - 64
    draw.rounded_rectangle(
        (left, y0 - 18, right, y0 + box_h + 18),
        radius=24,
        fill=(10, 14, 24, 192),
        outline=(*accent, 215),
        width=3,
    )
    draw.rounded_rectangle((left + 14, y0, left + 24, y0 + box_h), radius=5, fill=(*accent, 255))

    if speaker_hi:
        nb = draw.textbbox((0, 0), speaker_hi, font=name_font)
        nw = nb[2] - nb[0]
        pill_w = nw + 64
        px0 = (OUT_W - pill_w) // 2
        py0 = y0 - 66
        draw.rounded_rectangle((px0, py0, px0 + pill_w, py0 + 50), radius=25, fill=(*accent, 245))
        draw.ellipse((px0 + 16, py0 + 16, px0 + 34, py0 + 34), fill=(15, 20, 32, 235))
        draw.text((px0 + 44, py0 + 4), speaker_hi, font=name_font, fill=(15, 20, 32, 255))

    ty = y0 + 14
    for ln in lines:
        lb = draw.textbbox((0, 0), ln, font=font)
        lw = lb[2] - lb[0]
        draw.text(((OUT_W - lw) // 2 + 2, ty + 2), ln, font=font, fill=(0, 0, 0, 230))
        draw.text(((OUT_W - lw) // 2, ty), ln, font=font, fill=(255, 255, 255, 255))
        ty += 58
    img.save(out_png, "PNG")
    return out_png


def _make_heartbeat_wav(out_wav: Path, dur_s: float = 2.8) -> Path:
    """Synthesize a clean YouTube-safe fading heartbeat (thump-thump) for EP 10 finale."""
    sr = 48000
    n = int(sr * dur_s)
    buf = bytearray()
    for i in range(n):
        t = i / sr
        env = 0.0
        for bt in (0.20, 0.44, 1.25, 1.49, 2.25):
            dt_b = t - bt
            if 0.0 <= dt_b < 0.18:
                fade = max(0.0, 1.0 - t / dur_s)
                env += math.exp(-dt_b * 28.0) * math.sin(2.0 * math.pi * 56.0 * dt_b) * (0.48 + 0.52 * fade)
        val = max(-0.9, min(0.9, env * 0.72))
        s = int(val * 32767)
        buf.extend(struct.pack("<hh", s, s))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return out_wav


def assemble_episode(
    ep: dict[str, Any],
    shot_clips: list[Path],
    shot_wavs: list[Path],
    chars_cfg: dict[str, Any],
    final_mp4: Path,
) -> Path:
    shots: list[dict[str, Any]] = ep["shots"]
    ep_num = int(ep["episode"])
    transition_mode = str(ep.get("transition") or "cut").lower()
    work = final_mp4.parent / "_tmp_assemble"
    work.mkdir(parents=True, exist_ok=True)
    seg_files: list[Path] = []
    wav_padded: list[Path] = []
    seg_durs: list[float] = []
    silence_start_t = 0.0
    cum_t = 0.0

    for idx, (clip, wav, shot) in enumerate(zip(shot_clips, shot_wavs, shots)):
        aud_dur = max(1.0, _probe_duration(wav))
        if ep_num == 10 and shot["id"] == "ep10_03_door_creak":
            silence_start_t = cum_t
        extra_pause = 0.40 if (idx == len(shots) - 1) else (0.35 if ep_num == 10 else PAUSE_SEC)
        seg_dur = aud_dur + extra_pause
        seg_durs.append(seg_dur)
        cum_t += seg_dur

        pad_wav = work / f"wav_{idx}.wav"
        if shot.get("fx_hint") == "silence_black":
            _make_heartbeat_wav(pad_wav, dur_s=seg_dur)
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                    "-af", f"apad=pad_dur={seg_dur - aud_dur:.3f}",
                    "-t", f"{seg_dur:.3f}",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(pad_wav),
                ],
                check=True,
            )
        wav_padded.append(pad_wav)

        speaker = str(shot.get("speaker") or "narrator")
        sp_hi = "" if speaker == "narrator" else str(chars_cfg["characters"].get(speaker, {}).get("name_hi", ""))
        sub_png = work / f"sub_{idx}.png"
        ep_accent = {
            "warm_golden": (253, 224, 71),
            "stormy_teal": (103, 232, 249),
            "dark_slate": (148, 163, 184),
            "silence_shadow": (248, 113, 113),
        }.get(str(ep.get("palette") or "warm_golden"), (253, 224, 71))
        ep_label = "" if shot.get("fx_hint") == "silence_black" else f"EP {ep_num}/10"
        _render_subtitle_overlay(
            str(shot.get("dialogue_hi") or ""),
            sp_hi,
            sub_png,
            speaker_id=speaker,
            ep_label=ep_label,
            ep_accent=ep_accent,
        )

        raw_d = max(0.5, _probe_duration(clip))
        stretch = seg_dur / raw_d
        seg_mp4 = work / f"seg_{idx}.mp4"
        fade_in_fx = ",fade=t=in:st=0:d=0.18" if (transition_mode == "dissolve" and idx > 0 and shot.get("fx_hint") not in ("comedy", "silence_black")) else ""
        fade_out_fx = ""
        if transition_mode == "dissolve" and idx < len(shots) - 1 and shot.get("fx_hint") != "comedy":
            fade_out_fx = f",fade=t=out:st={max(0.0, seg_dur - 0.18):.3f}:d=0.18"
        if stretch <= 1.45:
            fc = (
                f"[0:v]setpts={stretch:.4f}*PTS,"
                f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
                f"fps={OUT_FPS}{fade_in_fx}{fade_out_fx},format=yuv420p[vb];"
                f"[vb][1:v]overlay=0:0:format=auto,format=yuv420p[vout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(clip), "-i", str(sub_png), "-an",
                    "-filter_complex", fc, "-map", "[vout]",
                    "-t", f"{seg_dur:.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                    str(seg_mp4),
                ],
                check=True,
            )
        else:
            pp = work / f"pp_{idx}.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-an",
                    "-filter_complex",
                    f"[0:v]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
                    f"fps={OUT_FPS},split=2[f][r];[r]reverse[rev];[f][rev]concat=n=2:v=1:a=0[vo]",
                    "-map", "[vo]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                    str(pp),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-stream_loop", "-1", "-i", str(pp), "-i", str(sub_png),
                    "-filter_complex", f"[0:v]format=yuv420p{fade_in_fx}{fade_out_fx}[vb];[vb][1:v]overlay=0:0:format=auto,format=yuv420p[vout]",
                    "-map", "[vout]",
                    "-t", f"{seg_dur:.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                    str(seg_mp4),
                ],
                check=True,
            )
        seg_files.append(seg_mp4)

    v_list = work / "v_list.txt"
    a_list = work / "a_list.txt"
    v_list.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n", encoding="utf-8")
    a_list.write_text("\n".join(f"file '{p.resolve()}'" for p in wav_padded) + "\n", encoding="utf-8")

    cat_v = work / "cat_v.mp4"
    cat_a = work / "cat_a.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(cat_v)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(cat_a)], check=True)

    total_d = _probe_duration(cat_a)
    bgm_files = sorted([p for p in BGM_DIR.glob("*") if p.suffix.lower() in (".mp3", ".wav", ".m4a")]) if BGM_DIR.exists() else []
    final_mp4.parent.mkdir(parents=True, exist_ok=True)

    if bgm_files:
        bgm = bgm_files[0]
        if ep_num == 10 and silence_start_t > 0.5:
            # Drop ALL BGM cleanly into total silence before heavy footsteps arrive!
            bgm_af = f"aresample=48000,volume=0.13,afade=t=in:st=0:d=0.6,afade=t=out:st={max(0.0, silence_start_t-1.2):.3f}:d=1.2,volume=0:enable='gte(t,{silence_start_t:.3f})'"
        else:
            bgm_af = f"aresample=48000,volume=0.13,afade=t=in:st=0:d=1.0,afade=t=out:st={max(0.0, total_d-1.4):.3f}:d=1.4"
        fc_a = (
            "[1:a]aresample=48000,loudnorm=I=-14:TP=-1.5:LRA=11[voice];"
            f"[2:a]{bgm_af}[bgm];"
            "[voice][bgm]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(cat_v), "-i", str(cat_a), "-stream_loop", "-1", "-i", str(bgm),
                "-filter_complex", fc_a,
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", "-shortest",
                str(final_mp4),
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(cat_v), "-i", str(cat_a),
                "-af", "aresample=48000,loudnorm=I=-14:TP=-1.5:LRA=11",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", "-shortest",
                str(final_mp4),
            ],
            check=True,
        )

    shutil.rmtree(work, ignore_errors=True)
    print(f"[assemble] READY -> {final_mp4.name} ({_probe_duration(final_mp4):.2f}s, {final_mp4.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    return final_mp4


# ---------------------------------------------------------------------------
# 6. YouTube Auto-Upload
# ---------------------------------------------------------------------------
def upload_to_youtube(video_path: Path, ep: dict[str, Any], privacy: str) -> str:
    token_raw = os.environ.get("YT_TOKEN_JSON", "").strip()
    if not token_raw:
        raise RuntimeError("YT_TOKEN_JSON secret is missing.")
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = Credentials.from_authorized_user_info(json.loads(token_raw), YT_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    raw_title = str(ep.get("youtube_title") or f"आख़िरी बेंच से ख़ामोशी तक | EP {ep['episode']}/10 #Shorts #HindiLoveStory").strip()
    if len(raw_title) > 100:
        title = raw_title[:100].rsplit(" ", 1)[0].strip()
    else:
        title = raw_title
    desc = str(ep.get("youtube_description") or "")
    body = {
        "snippet": {
            "title": title,
            "description": desc,
            "tags": ["Shorts", "HindiLoveStory", "2DAnimation", "HindiAnime", "AbhijeetPrachi", "Romance", "Thriller", "EmotionalStory"],
            "categoryId": "24",
        },
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    print(f"[youtube] Uploading EP {ep['episode']}: '{title}' ({privacy})...", flush=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = req.next_chunk()
        if status:
            print(f"[youtube] Progress: {int(status.progress() * 100)}%", flush=True)
    url = f"https://youtube.com/shorts/{response['id']}"
    print(f"[youtube] Uploaded -> {url}", flush=True)
    print(f"ABHIJEET_PRACHI_YOUTUBE_URL={url}", flush=True)
    return url


def _render_lipsync_shot(
    kf_path: Path,
    wav_path: Path,
    shot: dict[str, Any],
    s_idx: int,
    fx_dur: float,
    palette: str,
    chars_cfg: dict[str, Any],
    ep_dir: Path,
    agnes_keys: list[str],
    clip_path: Path,
) -> str:
    open_png: Path | None = None
    speaker = str(shot.get("speaker") or "narrator").strip()
    if speaker != "narrator" and speaker in chars_cfg["characters"] and shot.get("fx_hint") != "silence_black":
        cand_open = ep_dir / f"{shot['id']}_open.png"
        if cand_open.exists() and cand_open.stat().st_size > 15_000:
            open_png = cand_open
        else:
            sp_en = chars_cfg["characters"][speaker]["name_en"]
            em_style = str(shot.get("emotion_style") or "")
            if generate_mouth_open_variant(kf_path, sp_en, em_style, cand_open, agnes_keys, str(chars_cfg["negative_prompt"])):
                open_png = cand_open
    return render_scene_2d_clip(
        kf_path,
        s_idx,
        fx_dur,
        clip_path,
        shot=shot,
        palette=palette,
        open_mouth_png=open_png,
        wav_path=wav_path if open_png is not None else None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Aakhiri Bench Se Khamoshi Tak — 10-ep Hindi flat-2D anime series")
    parser.add_argument("--generate-refs", action="store_true", help="Generate 6 locked reference PNGs and exit")
    parser.add_argument("--only-chars", type=str, default="", help="Comma-separated character IDs for --generate-refs")
    parser.add_argument("--force-refs", action="store_true", help="Overwrite existing reference PNGs")
    parser.add_argument("--episode", type=int, default=0, help="Explicit episode override (1-10)")
    parser.add_argument("--mode", choices=["lipsync_2d", "hybrid", "real_ai"], default="lipsync_2d", help="Animation mode")
    parser.add_argument("--privacy", choices=["unlisted", "public", "private"], default="public")
    parser.add_argument("--skip-upload", action="store_true", help="Render episode without uploading to YouTube")
    parser.add_argument("--no-state", action="store_true", help="Do not update state_abhijeet_prachi.json")
    args = parser.parse_args()

    chars_cfg = load_json(CHARS_FILE)
    if not chars_cfg:
        raise FileNotFoundError(f"Missing {CHARS_FILE}")

    if args.generate_refs:
        only = [x.strip().lower() for x in args.only_chars.split(",") if x.strip()]
        generate_all_references(chars_cfg, only, force=args.force_refs)
        return 0

    state = load_json(
        STATE_FILE,
        {"series_title": "आख़िरी बेंच से ख़ामोशी तक", "total_episodes": 10, "last_completed_episode": 0, "next_episode": 1, "completed": []},
    )
    total_eps = int(state.get("total_episodes", 10))
    if not args.episode and int(state.get("last_completed_episode", 0)) >= total_eps:
        print("All 10 episodes completed", flush=True)
        return 0

    ep_num = int(args.episode or state.get("next_episode", 1))
    eps_cfg = load_json(EPISODES_FILE)
    ep = next((e for e in (eps_cfg or {}).get("episodes", []) if int(e["episode"]) == ep_num), None)
    if not ep:
        raise ValueError(f"Episode {ep_num} not found in {EPISODES_FILE}")

    agnes_keys = load_agnes_keys()
    hf_tokens = load_hf_tokens()
    mode = os.environ.get("ABHIJEET_PRACHI_MODE", args.mode).strip().lower() or "lipsync_2d"
    if mode not in ("lipsync_2d", "hybrid", "real_ai"):
        mode = "lipsync_2d"

    shots: list[dict[str, Any]] = ep["shots"]
    if not (12 <= len(shots) <= 16):
        raise ValueError(f"EP {ep_num} must have 12-16 distinct shots; got {len(shots)}")

    palette = str(ep.get("palette") or "warm_golden")
    ep_dir = OUTPUTS_DIR / f"ep{ep_num:02d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[abhijeet-prachi] EP {ep_num}/{total_eps}: {ep['title_hi']} | shots={len(shots)} | "
        f"palette={palette} | mode={mode} | agnes_keys={len(agnes_keys)} | hf_tokens={len(hf_tokens)}",
        flush=True,
    )

    shot_clips: list[Path] = []
    shot_wavs: list[Path] = []
    used_backends: list[str] = []
    key_idx = 0
    agnes_queue_full = False
    hf_exhausted = False

    for s_idx, shot in enumerate(shots):
        # 1. Expressive Hindi audio (gemini-3.8-flash-tts primary)
        wav_path = ep_dir / f"{shot['id']}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 1000:
            print(f"[tts] Reusing cached {wav_path.name}", flush=True)
        else:
            synthesize_hindi_wav(shot, chars_cfg, wav_path)
        beat_dur = _probe_duration(wav_path)
        print(f"[beat] {s_idx+1}/{len(shots)} {shot['id']} | cam='{shot.get('camera_angle')}' | fx={shot.get('fx_hint')} | audio={beat_dur:.2f}s", flush=True)
        shot_wavs.append(wav_path)

        # 2. Locked flat-2D anime keyframe (special pure black frame for EP 10 finale silence!)
        kf_path = ep_dir / f"{shot['id']}.png"
        if shot.get("fx_hint") == "silence_black":
            if not kf_path.exists():
                Image.new("RGB", (REF_W, REF_H), (0, 0, 0)).save(kf_path, "PNG")
        elif kf_path.exists() and kf_path.stat().st_size > 15_000:
            print(f"[image] Reusing cached {kf_path.name}", flush=True)
        else:
            char_ids = shot.get("characters") or []
            ref_files = [REFS_DIR / f"{cid}.png" for cid in char_ids if cid in chars_cfg["characters"]]
            missing_refs = [p.name for p in ref_files if not p.exists()]
            if missing_refs:
                raise FileNotFoundError(f"Missing locked character reference(s) in {REFS_DIR}: {missing_refs}")

            lock_parts: list[str] = []
            for cid in char_ids:
                if cid not in chars_cfg["characters"]:
                    continue
                if cid == "abhijeet" and ep_num >= 9:
                    lock_parts.append(
                        f"USE FACE FROM abhijeet.png ONLY — OVERRIDE OUTFIT TO DEPRESSED PHASE: "
                        f"{chars_cfg['characters'][cid]['visual_lock_depressed']}"
                    )
                else:
                    lock_parts.append(chars_cfg["characters"][cid]["visual_lock"])
            locked_desc = " | ".join(lock_parts)

            angle = str(shot.get("camera_angle") or "medium shot").strip()
            speaker = str(shot.get("speaker") or "narrator").strip()
            sp_focus = ""
            if speaker != "narrator" and speaker in chars_cfg["characters"]:
                sp_en = chars_cfg["characters"][speaker]["name_en"]
                listeners = [chars_cfg["characters"][c]["name_en"] for c in char_ids if c != speaker and c in chars_cfg["characters"]]
                if listeners and ("over-the-shoulder" in angle.lower() or "ots" in angle.lower()):
                    sp_focus = (
                        f" ACTIVE SPEAKER: {sp_en} faces camera clearly in focus with unobstructed closed/relaxed mouth."
                        f" FOREGROUND SILENT LISTENER (back/shoulder edge only, exact locked outfit): {', '.join(listeners)}."
                    )
                elif listeners:
                    sp_focus = (
                        f" ACTIVE SPEAKER: {sp_en} prominent facing camera clearly with expressive eyes and closed/relaxed mouth."
                        f" SILENT LISTENER(S) (slightly aside, mouth closed, attentive reaction): {', '.join(listeners)}."
                    )
                else:
                    sp_focus = f" ACTIVE SPEAKER: {sp_en} faces camera clearly with vivid eyes and closed/relaxed mouth."

            palette_hint = {
                "warm_golden": "warm sunlit golden-amber color palette",
                "stormy_teal": "stormy cool teal-blue rainy atmosphere palette",
                "dark_slate": "deep dark slate-blue shadowed melancholy palette",
                "silence_shadow": "stark high-contrast pale shadow eerie silence palette (NO blood, NO gore)",
            }.get(palette, "")

            body = (
                f"CAMERA ANGLE: {angle}.{sp_focus} "
                f"COLOR PALETTE: {palette_hint}. "
                f"STRICT COUNT: Draw EXACTLY {len(char_ids)} named character(s) once each ({', '.join(char_ids)}) — NEVER draw duplicates or twins of any character. "
                f"LOCKED CHARACTERS (MATCH FACES/HAIRSTYLES/OUTFITS FROM {[p.name for p in ref_files]}): {locked_desc}. "
                f"SCENE: {shot['scene_prompt']}"
            )
            generate_flat_2d_image(body, chars_cfg, kf_path, 9000 + ep_num * 100 + s_idx * 17, agnes_keys, ref_images=ref_files)

        # 3. Animate shot: lipsync_2d (default), hybrid, or real_ai
        clip_path = ep_dir / f"{shot['id']}.mp4"
        if clip_path.exists() and clip_path.stat().st_size > 20_000:
            print(f"[anim] Reusing cached {clip_path.name}", flush=True)
            used_backends.append("cached_clip")
        elif mode == "lipsync_2d":
            extra_pause = 0.40 if (s_idx == len(shots) - 1) else (0.35 if ep_num == 10 else PAUSE_SEC)
            bname = _render_lipsync_shot(
                kf_path, wav_path, shot, s_idx, beat_dur + extra_pause, palette, chars_cfg, ep_dir, agnes_keys, clip_path
            )
            used_backends.append(bname)
        else:
            dur_s = min(5, max(4, int(round(beat_dur))))
            lip_motion = _build_speaking_motion_prompt(shot, chars_cfg)
            errs: list[str] = []
            got_vid = False
            if agnes_keys and not agnes_queue_full and shot.get("fx_hint") != "silence_black":
                try:
                    _, key_idx = generate_agnes_i2v_clip(kf_path, lip_motion, dur_s, agnes_keys, key_idx, clip_path)
                    used_backends.append("agnes_video_2_5_flash")
                    got_vid = True
                except Exception as exc:
                    err_s = str(exc)
                    errs.append(f"Agnes: {err_s}")
                    print(f"[agnes-i2v] {err_s}", flush=True)
                    if "video_queue_full" in err_s.lower() or "503" in err_s:
                        agnes_queue_full = True
            if not got_vid and hf_tokens and not hf_exhausted and shot.get("fx_hint") != "silence_black":
                try:
                    bname = generate_hf_i2v_clip(kf_path, lip_motion, dur_s, clip_path)
                    used_backends.append(bname)
                    got_vid = True
                except Exception as exc:
                    err_s = str(exc)
                    errs.append(f"HF: {err_s}")
                    print(f"[HF] Failed for {shot['id']}: {err_s}", flush=True)
                    if "all configured hf_token accounts exhausted" in err_s.lower():
                        hf_exhausted = True
            if not got_vid:
                if mode == "hybrid" or shot.get("fx_hint") == "silence_black":
                    extra_pause = 0.40 if (s_idx == len(shots) - 1) else (0.35 if ep_num == 10 else PAUSE_SEC)
                    bname = _render_lipsync_shot(
                        kf_path, wav_path, shot, s_idx, beat_dur + extra_pause, palette, chars_cfg, ep_dir, agnes_keys, clip_path
                    )
                    used_backends.append(bname)
                else:
                    raise RuntimeError(f"ALL real AI video providers failed for {shot['id']}: {' || '.join(errs)}")
        shot_clips.append(clip_path)

    final_mp4 = OUTPUTS_DIR / f"abhijeet_prachi_ep{ep_num:02d}.mp4"
    print(f"[abhijeet-prachi] Backends used for EP {ep_num}: {used_backends}", flush=True)
    assemble_episode(ep, shot_clips, shot_wavs, chars_cfg, final_mp4)

    yt_url = ""
    if not args.skip_upload:
        yt_url = upload_to_youtube(final_mp4, ep, args.privacy)

    if not args.no_state and not args.skip_upload:
        state["last_completed_episode"] = ep_num
        state["next_episode"] = ep_num + 1 if ep_num < total_eps else total_eps + 1
        completed = list(state.get("completed") or [])
        completed.append({
            "episode": ep_num,
            "title_hi": ep["title_hi"],
            "youtube_url": yt_url,
            "mode": mode,
            "backends": used_backends,
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        })
        state["completed"] = completed
        save_json(STATE_FILE, state)
        print(f"[state] Updated -> last_completed_episode={state['last_completed_episode']}, next_episode={state['next_episode']}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
