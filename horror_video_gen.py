#!/usr/bin/env python3
"""
Standalone full-automation script for the parallel 10-part Marathi 2D anime horror series:
"रात्री ११:५५ ची शेवटची ST" (series/last_st_bus/).

STRICT ISOLATION:
- Zero imports from src/ and zero writes to any first-story file or workflow.
- Reads/writes ONLY series/last_st_bus/.

PIPELINE:
1. Episode progression via series/last_st_bus/state_horror.json (Ep 1 -> Ep 10).
   Exits 0 cleanly with "All 10 episodes completed" once last_completed_episode >= 10.
2. Ep 1 reuses pre-generated assets in assets/references/ and assets/audio_ep1/ when present
   (auto-generates any missing asset so scheduled runs stay resilient).
3. Ep 2-10 auto-generate consistent 3:4 2D Indian anime horror images (locked characters.json)
   and emotional Marathi dialogue WAVs via gemini-3.8-flash-tts (Charon/Fenrir/Orus/Aoede).
4. Animates EVERY shot via Agnes AI Image-to-Video (agnes-video-2.5-flash) in 3:4 aspect ratio
   (avoids 9:16 rotation defect), with key rotation across AGNES_API_KEY, AGNES_API_KEY_2, ...
   STRICT NO STATIC FALLBACK: logs exact HTTP status/body and exits non-zero if Agnes fails.
5. FFmpeg mutes raw clip audio, crops/scales 3:4 -> 1080x1920 (9:16) @ 24fps, mixes Marathi
   dialogue (48 kHz stereo, loudnorm=-16) + optional BGM (volume=0.14), burns Marathi .ass
   subtitles, verifies A/V sync, and auto-uploads to YouTube via YT_TOKEN_JSON.
6. Updates state_horror.json ONLY after a successful YouTube upload.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

import requests
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
SERIES_DIR = BASE_DIR / "series" / "last_st_bus"
REFS_DIR = SERIES_DIR / "assets" / "references"
AUDIO_EP1_DIR = SERIES_DIR / "assets" / "audio_ep1"
BGM_DIR = SERIES_DIR / "assets" / "bgm"
OUT_DIR = SERIES_DIR / "outputs"
STATE_FILE = SERIES_DIR / "state_horror.json"
CHARACTERS_FILE = SERIES_DIR / "characters.json"
EPISODES_FILE = SERIES_DIR / "episodes_plan.json"

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
if AGNES_BASE.endswith("/v1"):
    AGNES_BASE = AGNES_BASE[:-3]
AGNES_VIDEO_MODEL = os.environ.get("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash").strip()
AGNES_IMAGE_MODEL = os.environ.get("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip()
AGNES_VIDEO_MODE = os.environ.get("AGNES_VIDEO_MODE", "keyframe").strip().lower()
AGNES_MIN_SUBMIT_INTERVAL = float(os.environ.get("AGNES_MIN_SUBMIT_INTERVAL_SEC", "62"))
_HAS_HF_TOKEN = bool(os.environ.get("HF_TOKEN", "").strip())
AGNES_MAX_RETRIES = int(os.environ.get("AGNES_MAX_RETRIES", "2" if _HAS_HF_TOKEN else "12"))

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024  # Exact 3:4 (multiples of 32) to avoid upstream 9:16 rotation defect
AUDIO_SR = 48000
TTS_SR = 24000

TTS_MODELS = [
    os.environ.get("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview").strip() or "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]

YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

_LAST_AGNES_SUBMIT_TS: dict[str, float] = {}


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_agnes_api_keys() -> list[str]:
    keys: list[str] = []
    primary = os.environ.get("AGNES_API_KEY", "").strip()
    if primary:
        keys.append(primary)
    idx = 2
    while True:
        k = os.environ.get(f"AGNES_API_KEY_{idx}", "").strip()
        if not k:
            break
        if k not in keys:
            keys.append(k)
        idx += 1
    if not keys:
        raise RuntimeError(
            "AGNES_API_KEY is missing! Add AGNES_API_KEY (and optional AGNES_API_KEY_2) to GitHub Secrets."
        )
    return keys


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    img = img.convert("RGB")
    sw, sh = img.size
    tr = target_w / target_h
    sr = sw / sh
    if sr > tr:
        nw = int(sh * tr)
        left = (sw - nw) // 2
        img = img.crop((left, 0, left + nw, sh))
    else:
        nh = int(sw / tr)
        top = (sh - nh) // 2
        img = img.crop((0, top, sw, top + nh))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _image_to_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_locked_image_prompt(shot: dict[str, Any], characters_cfg: dict[str, Any]) -> str:
    style_tag = str(characters_cfg.get("style_tag") or "").strip()
    chars_map = characters_cfg.get("characters") or {}
    scene_p = str(shot.get("scene_prompt") or shot.get("motion_prompt") or "").strip()
    hay = f"{scene_p} {shot.get('speaker', '')}".lower()

    locked_descs: list[str] = []
    speaker = str(shot.get("speaker") or "").strip().lower()
    if speaker in chars_map and speaker != "narrator":
        desc = str(chars_map[speaker].get("visual_description") or "").strip()
        if desc:
            locked_descs.append(desc)
    for cid, cinfo in chars_map.items():
        if cid in {"narrator", speaker}:
            continue
        aliases = [cid.replace("_", " "), cid, str(cinfo.get("display_name") or "").lower()]
        if any(a and a in hay for a in aliases):
            desc = str(cinfo.get("visual_description") or "").strip()
            if desc:
                locked_descs.append(desc)

    parts: list[str] = []
    if locked_descs:
        parts.append("LOCKED CHARACTERS: " + "; ".join(locked_descs))
        active_style = style_tag
    else:
        active_style = str(characters_cfg.get("env_style_tag") or style_tag).strip()
    parts.append(scene_p)
    if active_style:
        parts.append(active_style)
    return ". ".join(p.rstrip(". ") for p in parts if p)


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
# 1. Consistent 2D Indian anime horror image generation (3:4 -> cropped 9:16)
# ---------------------------------------------------------------------------
def _try_gemini_image(prompt: str, out_path: Path) -> bool:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return False
    try:
        from google import genai
        client = genai.Client(api_key=api_key, http_options={"timeout": 90_000})
        for model_name in ("imagen-3.0-generate-002", "gemini-2.5-flash-image"):
            try:
                if model_name.startswith("imagen-"):
                    resp = _call_with_timeout(
                        lambda m=model_name: client.models.generate_images(
                            model=m,
                            prompt=prompt[:1200],
                            config={"number_of_images": 1, "aspect_ratio": "3:4"},
                        ),
                        timeout_sec=75.0,
                    )
                    imgs = getattr(resp, "generated_images", None) or []
                    if imgs and getattr(imgs[0], "image", None) and getattr(imgs[0].image, "image_bytes", None):
                        raw = imgs[0].image.image_bytes
                        _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                        print(f"[image] Generated via Gemini ({model_name}): {out_path.name}", flush=True)
                        return True
                else:
                    resp = _call_with_timeout(
                        lambda m=model_name: client.models.generate_content(
                            model=m,
                            contents=prompt[:1200],
                            config={"response_modalities": ["IMAGE"]},
                        ),
                        timeout_sec=75.0,
                    )
                    for cand in getattr(resp, "candidates", None) or []:
                        for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                raw = inline.data
                                if isinstance(raw, str):
                                    raw = base64.b64decode(raw)
                                _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                                print(f"[image] Generated via Gemini ({model_name}): {out_path.name}", flush=True)
                                return True
            except Exception as exc:
                print(f"[image] Gemini {model_name} skipped: {str(exc)[:180]}", flush=True)
    except Exception as exc:
        print(f"[image] Gemini SDK unavailable: {str(exc)[:160]}", flush=True)
    return False


def _try_cloudflare_image(prompt: str, out_path: Path) -> bool:
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not token:
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"prompt": prompt[:900], "steps": 6},
            timeout=60,
        )
        if resp.status_code == 200:
            ctype = resp.headers.get("content-type", "")
            raw: bytes | None = None
            if "application/json" in ctype:
                b64 = ((resp.json() or {}).get("result") or {}).get("image")
                if b64:
                    raw = base64.b64decode(b64)
            elif len(resp.content) > 12_000:
                raw = resp.content
            if raw:
                _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                print(f"[image] Generated via Cloudflare Flux: {out_path.name}", flush=True)
                return True
        print(f"[image] Cloudflare HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
    except Exception as exc:
        print(f"[image] Cloudflare error: {str(exc)[:160]}", flush=True)
    return False


def _try_pollinations_image(prompt: str, out_path: Path, seed: int) -> bool:
    api_key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    if not api_key:
        return False
    encoded = urllib.parse.quote(prompt[:480], safe="")
    url = f"https://gen.pollinations.ai/image/{encoded}?model=zimage&width={REF_W}&height={REF_H}&seed={seed}&nologo=true"
    try:
        resp = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
        if resp.status_code == 200 and len(resp.content) > 12_000:
            _fit_cover(Image.open(io.BytesIO(resp.content)), REF_W, REF_H).save(out_path, "PNG")
            print(f"[image] Generated via Pollinations: {out_path.name}", flush=True)
            return True
        print(f"[image] Pollinations HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
    except Exception as exc:
        print(f"[image] Pollinations error: {str(exc)[:160]}", flush=True)
    return False


def _try_agnes_image(prompt: str, out_path: Path, api_keys: list[str]) -> str | None:
    """Generate consistent 3:4 image via agnes-image-2.5-flash; returns hosted URL if available."""
    url = f"{AGNES_BASE}/v1/images/generations"
    payload = {
        "model": AGNES_IMAGE_MODEL,
        "prompt": prompt[:1200],
        "n": 1,
        "size": f"{REF_W}x{REF_H}",
        "extra_body": {"response_format": "url"},
    }
    for api_key in api_keys:
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=(20, 120),
            )
            if resp.status_code == 200:
                items = (resp.json() or {}).get("data") or []
                if items:
                    img_url = str(items[0].get("url") or "").strip()
                    b64 = str(items[0].get("b64_json") or "").strip()
                    if img_url.startswith(("http://", "https://")):
                        dl = requests.get(img_url, timeout=(20, 90))
                        if dl.status_code == 200 and len(dl.content) > 12_000:
                            _fit_cover(Image.open(io.BytesIO(dl.content)), REF_W, REF_H).save(out_path, "PNG")
                            cache = out_path.with_name(f"{out_path.name}.agnes.url.json")
                            cache.write_text(
                                json.dumps({"url": img_url, "ts": time.time(), "size": f"{REF_W}x{REF_H}"}),
                                encoding="utf-8",
                            )
                            print(f"[image] Generated via Agnes Image ({AGNES_IMAGE_MODEL}): {out_path.name}", flush=True)
                            return img_url
                    elif b64:
                        _fit_cover(Image.open(io.BytesIO(base64.b64decode(b64))), REF_W, REF_H).save(out_path, "PNG")
                        print(f"[image] Generated via Agnes Image b64: {out_path.name}", flush=True)
                        return ""
            print(f"[image] Agnes Image HTTP {resp.status_code}: {resp.text[:220]}", flush=True)
        except Exception as exc:
            print(f"[image] Agnes Image error: {str(exc)[:180]}", flush=True)
    return None


def ensure_shot_image(
    shot: dict[str, Any],
    ep_num: int,
    shot_idx: int,
    characters_cfg: dict[str, Any],
    api_keys: list[str],
    ep_img_dir: Path,
) -> Path:
    img_name = str(shot["image"])
    # Ep 1 reuses locked reference images in assets/references/ first
    if ep_num == 1:
        ref_candidate = REFS_DIR / img_name
        if ref_candidate.exists() and ref_candidate.stat().st_size > 10_000:
            print(f"[image] Reusing Ep1 locked reference: {ref_candidate}", flush=True)
            return ref_candidate

    ep_img_dir.mkdir(parents=True, exist_ok=True)
    out_path = ep_img_dir / img_name
    if out_path.exists() and out_path.stat().st_size > 10_000:
        print(f"[image] Reusing cached shot image: {out_path}", flush=True)
        return out_path

    prompt = _build_locked_image_prompt(shot, characters_cfg)
    seed = 7000 + ep_num * 100 + shot_idx

    if _try_gemini_image(prompt, out_path):
        return out_path
    if _try_cloudflare_image(prompt, out_path):
        return out_path
    if _try_pollinations_image(prompt, out_path, seed):
        return out_path
    if _try_agnes_image(prompt, out_path, api_keys) is not None and out_path.exists():
        return out_path

    raise RuntimeError(
        f"Failed to generate scene image for {shot['id']} across Gemini, Cloudflare, Pollinations, and Agnes Image."
    )


# ---------------------------------------------------------------------------
# 2. Emotional Marathi dialogue synthesis via gemini-3.8-flash-tts (24 kHz WAV)
# ---------------------------------------------------------------------------
def _ensure_wav_24k_mono(raw: bytes) -> bytes:
    if raw[:4] == b"RIFF":
        return raw
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SR)
        wf.writeframes(raw)
    return buf.getvalue()


def _extract_audio_bytes_from_interaction(interaction: Any) -> bytes | None:
    outputs = getattr(interaction, "outputs", None) or []
    for item in outputs:
        data = getattr(item, "data", None)
        if data:
            return base64.b64decode(data) if isinstance(data, str) else bytes(data)
        if isinstance(item, dict) and item.get("data"):
            d = item["data"]
            return base64.b64decode(d) if isinstance(d, str) else bytes(d)
    return None


def synthesize_marathi_wav(shot: dict[str, Any], characters_cfg: dict[str, Any], out_wav: Path) -> Path:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing! Required for gemini-3.8-flash-tts Marathi voices.")

    speaker = str(shot.get("speaker") or "narrator").strip().lower()
    voices_map = characters_cfg.get("voices") or {}
    chars_map = characters_cfg.get("characters") or {}
    voice = str(voices_map.get(speaker) or (chars_map.get(speaker) or {}).get("voice") or "Charon")
    style = str(
        shot.get("emotion_style")
        or (chars_map.get(speaker) or {}).get("default_style")
        or "deep suspenseful Marathi horror narration with chilling pauses"
    )
    text = str(shot.get("dialogue_mr") or "").strip()
    if not text:
        raise ValueError(f"Shot {shot['id']} has empty dialogue_mr")

    from google import genai
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 90_000})

    last_err: Exception | None = None
    for model_name in TTS_MODELS:
        try:
            if "3.8" in model_name:
                resp = _call_with_timeout(
                    lambda m=model_name: client.interactions.create(
                        model=m,
                        input=[
                            {
                                "type": "text",
                                "text": text,
                                "speech_metadata": {"style": style},
                            }
                        ],
                        response_modalities=["audio"],
                        generation_config={"speech_config": [{"voice": voice}]},
                    ),
                    timeout_sec=75.0,
                )
                raw = _extract_audio_bytes_from_interaction(resp)
                if raw:
                    out_wav.parent.mkdir(parents=True, exist_ok=True)
                    out_wav.write_bytes(_ensure_wav_24k_mono(raw))
                    print(f"[tts] {shot['id']} ({model_name}, voice={voice}) -> {audio_duration(out_wav):.2f}s", flush=True)
                    return out_wav
            else:
                prompt = f"Speak ONLY the following Marathi line with this emotion ({style}):\n\n{text}"
                resp = _call_with_timeout(
                    lambda m=model_name: client.models.generate_content(
                        model=m,
                        contents=prompt,
                        config={
                            "response_modalities": ["AUDIO"],
                            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": voice}}},
                        },
                    ),
                    timeout_sec=75.0,
                )
                for cand in getattr(resp, "candidates", None) or []:
                    for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            data = inline.data
                            raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
                            out_wav.parent.mkdir(parents=True, exist_ok=True)
                            out_wav.write_bytes(_ensure_wav_24k_mono(raw))
                            print(f"[tts] {shot['id']} ({model_name}, voice={voice}) -> {audio_duration(out_wav):.2f}s", flush=True)
                            return out_wav
            raise RuntimeError(f"Empty audio returned by {model_name}")
        except Exception as exc:
            last_err = exc
            print(f"[tts] {model_name} skipped for {shot['id']}: {str(exc)[:180]}", flush=True)
            time.sleep(2.0)

    raise RuntimeError(f"All Gemini TTS models failed for {shot['id']}. Last error: {last_err}")


def ensure_shot_audio(shot: dict[str, Any], ep_num: int, characters_cfg: dict[str, Any], ep_audio_dir: Path) -> Path:
    aud_name = str(shot.get("audio") or f"{shot['id']}.wav")
    if ep_num == 1:
        pre = AUDIO_EP1_DIR / aud_name
        if pre.exists() and pre.stat().st_size > 1000:
            print(f"[tts] Reusing Ep1 pre-generated Marathi audio: {pre}", flush=True)
            return pre

    out_wav = ep_audio_dir / aud_name
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        print(f"[tts] Reusing cached Marathi audio: {out_wav}", flush=True)
        return out_wav

    return synthesize_marathi_wav(shot, characters_cfg, out_wav)


# ---------------------------------------------------------------------------
# 3. Agnes AI Image-to-Video (3:4 safe ratio, key rotation, NO static fallback)
# ---------------------------------------------------------------------------
def _wait_key_window(api_key: str) -> None:
    last = _LAST_AGNES_SUBMIT_TS.get(api_key, 0.0)
    if last <= 0:
        return
    rem = AGNES_MIN_SUBMIT_INTERVAL - (time.monotonic() - last)
    if rem > 0:
        print(f"[Agnes] Waiting {rem:.1f}s for per-key submit window...", flush=True)
        time.sleep(rem)


def _host_image_for_agnes(image_path: Path, api_key: str) -> str:
    """Host 3:4 image via /v1/images/generations (with 1h cache) so Agnes Video gets a clean URL."""
    size_str = f"{REF_W}x{REF_H}"
    cache_path = image_path.with_name(f"{image_path.name}.agnes.url.json")
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("url") and cached.get("size") == size_str and (time.time() - float(cached.get("ts", 0))) < 3600:
                return str(cached["url"])
        except Exception:
            pass

    data_uri = _image_to_data_uri(image_path)
    payload = {
        "model": AGNES_IMAGE_MODEL,
        "prompt": "Keep the image exactly as it is",
        "n": 1,
        "size": size_str,
        "extra_body": {"response_format": "url", "image": data_uri},
    }
    try:
        resp = requests.post(
            f"{AGNES_BASE}/v1/images/generations",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=(25, 120),
        )
        if resp.status_code == 200:
            items = (resp.json() or {}).get("data") or []
            hosted = str(items[0].get("url") or "").strip() if items else ""
            if hosted.startswith(("http://", "https://")):
                cache_path.write_text(
                    json.dumps({"url": hosted, "ts": time.time(), "size": size_str}),
                    encoding="utf-8",
                )
                return hosted
        print(f"[Agnes] Image host HTTP {resp.status_code}: {resp.text[:200]}; falling back to inline data URI.", flush=True)
    except Exception as exc:
        print(f"[Agnes] Image host error: {str(exc)[:160]}; falling back to inline data URI.", flush=True)
    return data_uri


def _extract_video_url(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    for key in ("remixed_from_video_id", "video_url", "url", "output_url"):
        val = data.get(key)
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    for nested_key in ("data", "metadata", "result"):
        found = _extract_video_url(data.get(nested_key))
        if found:
            return found
    return None


def _probe_video_size(path: Path) -> tuple[int | None, int | None]:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(path)],
            text=True,
        )
        streams = json.loads(out).get("streams") or []
        if streams:
            return streams[0].get("width"), streams[0].get("height")
    except Exception:
        pass
    return None, None


def submit_agnes_i2v(image_path: Path, motion_prompt: str, seconds: int, api_keys: list[str], key_idx: int) -> tuple[str, int]:
    """Submit 3:4 Image-to-Video task to Agnes AI with key rotation. STRICT: never silently falls back."""
    secs_str = str(max(4, min(12, int(seconds))))
    url = f"{AGNES_BASE}/v1/videos"

    last_status = 0
    last_body = ""
    for attempt in range(1, AGNES_MAX_RETRIES + 1):
        cur_idx = key_idx % len(api_keys)
        api_key = api_keys[cur_idx]
        frame_ref = _host_image_for_agnes(image_path, api_key)

        if AGNES_VIDEO_MODE == "reference":
            payload: dict[str, Any] = {
                "model": AGNES_VIDEO_MODEL,
                "mode": "reference",
                "prompt": motion_prompt,
                "images": [frame_ref],
                "seconds": secs_str,
                "aspect_ratio": "3:4",
                "size": "720P",
                "n": 1,
            }
        elif AGNES_VIDEO_MODE == "img2video":
            payload = {
                "model": AGNES_VIDEO_MODEL,
                "mode": "img2video",
                "prompt": motion_prompt,
                "first_frame": frame_ref,
                "seconds": secs_str,
                "aspect_ratio": "3:4",
                "size": "720P",
                "n": 1,
            }
        else:
            # Verified v2.5 keyframe protocol: 3:4 input frame dictates 3:4 output (omitting aspect_ratio prevents HTTP 400)
            payload = {
                "model": AGNES_VIDEO_MODEL,
                "mode": "keyframe",
                "prompt": motion_prompt,
                "first_frame": frame_ref,
                "seconds": secs_str,
                "size": "720P",
                "n": 1,
            }

        _wait_key_window(api_key)
        _LAST_AGNES_SUBMIT_TS[api_key] = time.monotonic()
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=(20, 90),
        )
        raw_body = (resp.text or "").strip()[:1000]
        last_status, last_body = resp.status_code, raw_body
        print(
            f"[Agnes] POST {url} attempt={attempt}/{AGNES_MAX_RETRIES} key=#{cur_idx + 1} "
            f"mode={payload['mode']} model={AGNES_VIDEO_MODEL} -> HTTP {resp.status_code} | body={raw_body}",
            flush=True,
        )

        if 200 <= resp.status_code < 300:
            body = resp.json() or {}
            vid = body.get("video_id") or body.get("task_id") or body.get("id") or (body.get("data") or {}).get("video_id")
            if vid:
                return str(vid), cur_idx
            raise RuntimeError(f"Agnes returned HTTP {resp.status_code} without video_id: {raw_body}")

        if resp.status_code in (429, 503):
            key_idx = cur_idx + 1
            wait_s = 15 if len(api_keys) > 1 else 30
            print(f"[Agnes] Busy/Rate-limited (HTTP {resp.status_code}); rotating key & retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue

        raise RuntimeError(f"Agnes API FAILED (HTTP {resp.status_code}): {raw_body}")

    raise RuntimeError(
        f"Agnes queue stayed full/rate-limited across all {AGNES_MAX_RETRIES} retries "
        f"(last HTTP {last_status}): {last_body}"
    )


def poll_and_download_agnes(video_id: str, api_key: str, out_mp4: Path, timeout_sec: int = 900) -> None:
    """Official AgnesAI-Models & 1038lab poll: GET /agnesapi?video_id=... (with model_name and /v1/videos/{id} fallbacks)."""
    legacy_url = f"{AGNES_BASE}/agnesapi?{urllib.parse.urlencode({'video_id': video_id})}"
    legacy_model_url = f"{AGNES_BASE}/agnesapi?{urllib.parse.urlencode({'video_id': video_id, 'model_name': AGNES_VIDEO_MODEL})}"
    rest_url = f"{AGNES_BASE}/v1/videos/{video_id}"
    headers = {"Authorization": f"Bearer {api_key}"}
    start = time.monotonic()
    poll_count = 0

    while time.monotonic() - start < timeout_sec:
        elapsed = int(time.monotonic() - start)
        resp: requests.Response | None = None
        for p_url in (legacy_url, legacy_model_url, rest_url):
            r = requests.get(p_url, headers=headers, timeout=(15, 60))
            resp = r
            if r.status_code == 200:
                break
            if r.status_code == 404 or (r.status_code == 400 and "task_not_exist" in (r.text or "").lower()):
                continue
            break

        assert resp is not None
        raw = (resp.text or "").strip()[:500]
        if resp.status_code == 404 or (resp.status_code == 400 and "task_not_exist" in raw.lower()):
            print(f"[Agnes] poll #{poll_count + 1} elapsed={elapsed}s not yet visible (HTTP {resp.status_code})", flush=True)
            poll_count += 1
            time.sleep(15)
            continue
        if resp.status_code == 401:
            raise RuntimeError(f"Agnes poll auth failed (HTTP 401): {raw}")
        resp.raise_for_status()

        body = resp.json() or {}
        state = str(body.get("status") or body.get("state") or (body.get("data") or {}).get("status") or "").lower()
        print(f"[Agnes] poll #{poll_count + 1} video_id={video_id[:16]} elapsed={elapsed}s state={state}", flush=True)

        video_url = _extract_video_url(body)
        if state in {"completed", "succeeded", "success", "done"} and video_url:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = out_mp4.with_suffix(".dl.mp4")
            with requests.get(video_url, stream=True, timeout=(20, 180)) as dl:
                dl.raise_for_status()
                with open(tmp_mp4, "wb") as f:
                    for chunk in dl.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp_mp4, out_mp4)
            if out_mp4.stat().st_size < 10_000:
                raise RuntimeError(f"Downloaded animated clip is too small/corrupt: {out_mp4}")

            perf = body.get("perf_params") or {}
            cw, ch = _probe_video_size(out_mp4)
            pw, ph = perf.get("width"), perf.get("height")
            if pw and ph and cw and ch and int(pw) > int(ph) and int(ch) > int(cw):
                rot = out_mp4.with_suffix(".rot.mp4")
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-vf", "transpose=2", "-an",
                     "-c:v", "libx264", "-crf", "18", "-preset", "fast", str(rot)],
                    check=True,
                )
                os.replace(rot, out_mp4)
                print(f"[Agnes] Auto-corrected sideways clip via transpose=2: {out_mp4.name}", flush=True)
            return

        if state in {"failed", "error", "cancelled"}:
            raise RuntimeError(f"Agnes video job failed: {raw}")

        poll_count += 1
        time.sleep(min(45, 18 + (poll_count // 5) * 5))

    raise TimeoutError(f"Timed out waiting for Agnes video_id={video_id} after {timeout_sec}s.")


# ---------------------------------------------------------------------------
# 3b. HuggingFace ZeroGPU Real Moving I2V (Wan 2.1 Fast + LTX-Video Distilled)
# ---------------------------------------------------------------------------
def _extract_gradio_video_path(result: Any) -> str | None:
    if isinstance(result, str) and result.endswith((".mp4", ".webm", ".mov")):
        return result
    if isinstance(result, dict):
        vid = result.get("video") or result.get("path") or result.get("url")
        if isinstance(vid, str):
            return vid
        if isinstance(vid, dict):
            return vid.get("path") or vid.get("url")
    if isinstance(result, (list, tuple)):
        for item in result:
            found = _extract_gradio_video_path(item)
            if found:
                return found
    return None


def _save_gradio_video(src_path_or_url: str, out_mp4: Path) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if src_path_or_url.startswith(("http://", "https://")):
        tmp_mp4 = out_mp4.with_suffix(".hf.mp4")
        with requests.get(src_path_or_url, stream=True, timeout=(20, 180)) as dl:
            dl.raise_for_status()
            with open(tmp_mp4, "wb") as f:
                for chunk in dl.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_mp4, out_mp4)
    else:
        import shutil
        shutil.copy2(src_path_or_url, out_mp4)
    if not out_mp4.exists() or out_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"HF generated video looks empty/corrupt: {out_mp4}")
    return out_mp4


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


def generate_hf_i2v_clip(image_path: Path, motion_prompt: str, seconds: int, out_mp4: Path) -> str:
    """Generate a real moving Image-to-Video clip on HuggingFace ZeroGPU, rotating HF_TOKEN / HF_TOKEN_2 / HF_TOKEN_3."""
    tokens = load_hf_tokens()
    if not tokens:
        raise RuntimeError("HF_TOKEN is not set.")

    import traceback
    from gradio_client import Client, handle_file

    neg_prompt = (
        "static picture, still image, blurry, distorted face, extra limbs, text, watermark, "
        "subtitles, overexposed, low quality, flickering artifacts"
    )
    dur = float(max(2.0, min(4.0, float(seconds or 4))))
    errors: list[str] = []

    active_indices = [i for i in range(len(tokens)) if i not in _EXHAUSTED_HF_TOKENS]
    if not active_indices:
        raise RuntimeError("All configured HF_TOKEN accounts exhausted their free ZeroGPU quota.")

    for t_idx in active_indices:
        hf_token = tokens[t_idx]
        tag = f"HF#{t_idx + 1}"
        quota_hit = False

        # Engine 1: Lightricks/ltx-video-distilled (/image_to_video accepts handle_file dict!)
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
            print(f"[{tag}] ZeroGPU quota reached; rotating to next HF token if available.", flush=True)
            continue

        # Engine 2: DeepRat/LTX-Video-ZeroGPU-Optimized (/image_to_video accepts handle_file dict!)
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
                    duration_seconds=dur,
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


# ---------------------------------------------------------------------------
# 4. FFmpeg Assembly + Marathi Subtitles + Sync Check
# ---------------------------------------------------------------------------
def audio_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def _ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _build_marathi_ass(shots: list[dict[str, Any]], durs: list[float], ep_num: int, out_ass: Path) -> Path:
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {OUT_W}\n"
        f"PlayResY: {OUT_H}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Caption,Noto Sans Devanagari,76,&H00FFFFFF,&H0000D7FF,&H00000000,&H96000000,"
        "-1,0,0,0,100,100,0,0,1,8,4,2,64,64,340,1\n"
        "Style: Badge,Noto Sans,38,&H00FFFFFF,&H00FFFFFF,&H00000000,&H001818B0,"
        "-1,0,0,0,100,100,2,0,3,14,0,7,54,54,110,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    total = sum(durs)
    events = [f"Dialogue: 2,0:00:00.00,{_ass_time(total)},Badge,,0,0,0,,EP {ep_num}/10"]
    cursor = 0.0
    for shot, dur in zip(shots, durs):
        text = re.sub(r"<[^>]+>|\[[^\]]+\]:?", "", str(shot.get("dialogue_mr") or "")).strip()
        words = text.split()
        if not words:
            cursor += dur
            continue
        # Chunk into max 3 bold words per line
        chunks: list[list[str]] = []
        buf: list[str] = []
        for w in words:
            if buf and (len(buf) >= 3 or sum(len(x) for x in buf) + len(w) > 22):
                chunks.append(buf)
                buf = [w]
            else:
                buf.append(w)
        if buf:
            chunks.append(buf)

        total_chars = max(1, sum(len(w) for w in words))
        t_pos = cursor
        for ch in chunks:
            ch_chars = max(1, sum(len(w) for w in ch))
            ch_dur = dur * (ch_chars / total_chars)
            w_pos = t_pos
            for wi, _w in enumerate(ch):
                w_dur = ch_dur * (max(1, len(_w)) / ch_chars)
                styled = " ".join(
                    (f"{{\\c&H0000D7FF&\\fscx108\\fscy108}}{tok}{{\\r}}" if j == wi else tok)
                    for j, tok in enumerate(ch)
                )
                events.append(f"Dialogue: 1,{_ass_time(w_pos)},{_ass_time(w_pos + w_dur)},Caption,,0,0,0,,{styled}")
                w_pos += w_dur
            t_pos += ch_dur
        cursor += dur

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def _make_horror_rain_layer(out_png: Path, w: int, h: int, count: int, seed: int, alpha: int, thick: int) -> Path:
    import random
    from PIL import ImageDraw

    rng = random.Random(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _ in range(count):
        x = rng.randint(0, w - 1)
        y = rng.randint(0, h - 1)
        length = rng.randint(36, 115)
        dx = -int(length * 0.22)
        dy = length
        col = (210, 225, 255, rng.randint(max(20, alpha // 2), alpha))
        draw.line([(x, y), (x + dx, y + dy)], fill=col, width=thick)
        # Wrap vertically & horizontally so vertical scroll tiles seamlessly
        if y + dy > h:
            draw.line([(x, y - h), (x + dx, y + dy - h)], fill=col, width=thick)
    img.save(out_png, "PNG")
    return out_png


def _make_horror_fog_layer(out_png: Path, w: int, h: int, seed: int) -> Path:
    import random
    from PIL import ImageDraw, ImageFilter

    rng = random.Random(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _ in range(18):
        rx = rng.randint(int(w * 0.16), int(w * 0.36))
        ry = rng.randint(int(h * 0.05), int(h * 0.14))
        cx = rng.randint(-rx // 2, w + rx // 2)
        cy = rng.randint(int(h * 0.56), int(h * 0.96))
        a = rng.randint(18, 42)
        tint = (195, 210, 225, a) if rng.random() > 0.22 else (190, 45, 55, min(28, a))
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=tint)
        # Wrap horizontally for seamless drift
        if cx + rx > w:
            draw.ellipse((cx - w - rx, cy - ry, cx - w + rx, cy + ry), fill=tint)
        if cx - rx < 0:
            draw.ellipse((cx + w - rx, cy - ry, cx + w + rx, cy + ry), fill=tint)
    img = img.filter(ImageFilter.GaussianBlur(radius=42))
    img.save(out_png, "PNG")
    return out_png


def render_horror_2d_fx_clip(image_path: Path, dur: float, shot: dict[str, Any], shot_idx: int, out_mp4: Path) -> str:
    """Free zero-API layered 2D horror animation: dolly/shake + dual falling rain + drifting mist + flicker/lightning."""
    fx_dir = out_mp4.parent / "_fx_assets"
    fx_dir.mkdir(parents=True, exist_ok=True)
    rain_fg = _make_horror_rain_layer(fx_dir / f"rain_fg_{shot_idx}.png", OUT_W, OUT_H, 130, 100 + shot_idx, 120, 2)
    rain_bg = _make_horror_rain_layer(fx_dir / f"rain_bg_{shot_idx}.png", OUT_W, OUT_H, 180, 200 + shot_idx, 68, 1)
    fog_png = _make_horror_fog_layer(fx_dir / f"fog_{shot_idx}.png", OUT_W, OUT_H, 300 + shot_idx)

    hay = f"{shot.get('id','')} {shot.get('scene_prompt','')} {shot.get('motion_prompt','')}".lower()
    has_lightning = any(k in hay for k in ("lightning", "twist", "mirror", "cliffhanger", "whisper", "flash"))
    dur_s = max(2.0, float(dur))
    frames = max(48, int(round(dur_s * OUT_FPS)))

    # Vary cinematic camera movement per shot (overscaled crop avoids black edges and zoompan jitter)
    pw, ph = int(OUT_W * 1.14), int(OUT_H * 1.14)
    mode = shot_idx % 3
    if mode == 0:
        x_expr = f"(iw-{OUT_W})/2 + sin(t*1.1)*18 + sin(t*17)*2.2"
        y_expr = f"(ih-{OUT_H})*(0.28 + 0.42*t/{dur_s:.3f}) + cos(t*13)*2.0"
    elif mode == 1:
        x_expr = f"(iw-{OUT_W})*(0.15 + 0.70*t/{dur_s:.3f}) + sin(t*19)*2.4"
        y_expr = f"(ih-{OUT_H})/2 + sin(t*0.9)*14"
    else:
        x_expr = f"(iw-{OUT_W})*(0.85 - 0.70*t/{dur_s:.3f}) + sin(t*21)*3.0"
        y_expr = f"(ih-{OUT_H})*(0.65 - 0.35*t/{dur_s:.3f}) + cos(t*15)*2.5"

    # Subtle bulb/headlight horror flicker + optional dramatic lightning pulse
    if has_lightning:
        t1 = max(0.8, dur_s * 0.36)
        t2 = max(1.4, dur_s * 0.72)
        eq_b = (
            f"0.03*sin(t*11)*sin(t*3.7)"
            f"+0.38*exp(-pow((t-{t1:.2f})/0.09,2))"
            f"+0.32*exp(-pow((t-{t2:.2f})/0.07,2))"
        )
    else:
        eq_b = "0.035*sin(t*9.5)*sin(t*2.9)"

    fc = (
        f"[0:v]scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},"
        f"setsar=1,trim=duration={dur_s:.3f},setpts=PTS-STARTPTS,"
        f"crop={OUT_W}:{OUT_H}:x='{x_expr}':y='{y_expr}',"
        f"eq=brightness='{eq_b}':contrast=1.06:saturation=1.08:eval=frame,"
        f"vignette=PI/4.6[bg];"
        f"[1:v]format=rgba,scale={OUT_W}:{OUT_H},split=2[rfg1][rfg2];"
        f"[2:v]format=rgba,scale={OUT_W}:{OUT_H},split=2[rbg1][rbg2];"
        f"[3:v]format=rgba,scale={OUT_W}:{OUT_H},split=2[fog1][fog2];"
        f"[bg][rbg1]overlay=x='0':y='mod(t*680,{OUT_H})':format=auto[v1];"
        f"[v1][rbg2]overlay=x='0':y='mod(t*680,{OUT_H})-{OUT_H}':format=auto[v2];"
        f"[v2][rfg1]overlay=x='0':y='mod(t*1320,{OUT_H})':format=auto[v3];"
        f"[v3][rfg2]overlay=x='0':y='mod(t*1320,{OUT_H})-{OUT_H}':format=auto[v4];"
        f"[v4][fog1]overlay=x='mod(t*55,{OUT_W})':y='0':format=auto[v5];"
        f"[v5][fog2]overlay=x='mod(t*55,{OUT_W})-{OUT_W}':y='0':format=auto[v6];"
        f"[v6]unsharp=5:5:0.4:3:3:0.0,format=yuv420p[vout]"
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur_s:.3f}", "-i", str(image_path),
        "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur_s:.3f}", "-i", str(rain_fg),
        "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur_s:.3f}", "-i", str(rain_bg),
        "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{dur_s:.3f}", "-i", str(fog_png),
        "-filter_complex", fc,
        "-map", "[vout]",
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", str(OUT_FPS),
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    if not out_mp4.exists() or out_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"2D horror FX clip looks empty: {out_mp4}")
    print(f"[2D-FX] Rendered layered animated horror clip -> {out_mp4.name} ({dur_s:.2f}s, lightning={has_lightning})", flush=True)
    return "horror_2d_fx_fallback"


def extract_last_frame(mp4_path: Path, out_png: Path) -> Path:
    """Extract a clean near-final frame from an animated clip to chain the next I2V segment smoothly."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-sseof", "-0.12",
            "-i", str(mp4_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(out_png),
        ],
        check=True,
    )
    if not out_png.exists() or out_png.stat().st_size < 2000:
        raise RuntimeError(f"Failed to extract last frame from {mp4_path}")
    return out_png


def concat_chained_clips(clips: list[Path], out_mp4: Path) -> Path:
    """Concatenate chained moving AI clips into one seamless muted 1080x1920@24fps raw sequence."""
    if len(clips) == 1:
        return clips[0]
    norm_paths: list[Path] = []
    for idx, c in enumerate(clips):
        norm = out_mp4.with_name(f"{out_mp4.stem}_n{idx}.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(c),
                "-an",
                "-vf", (
                    f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
                    f"crop={OUT_W}:{OUT_H},fps={OUT_FPS},unsharp=5:5:0.4:3:3:0.0"
                ),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                str(norm),
            ],
            check=True,
        )
        norm_paths.append(norm)
    clist = out_mp4.with_name(f"{out_mp4.stem}_chain.txt")
    clist.write_text("\n".join(f"file '{p.resolve()}'" for p in norm_paths), encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(clist), "-c", "copy", str(out_mp4)],
        check=True,
    )
    return out_mp4


def build_shot_segment(raw_mp4: Path, audio_wav: Path, seg_mp4: Path) -> float:
    """Fit animated clip (muted -an) to Marathi audio duration smoothly (no abrupt jump-cut loop) and scale 3:4 -> 1080x1920."""
    dur = audio_duration(audio_wav)
    raw_dur = max(0.5, audio_duration(raw_mp4))
    base_vf = (
        f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
        f"crop={OUT_W}:{OUT_H},fps={OUT_FPS},unsharp=5:5:0.4:3:3:0.0"
    )
    if raw_dur >= dur:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-t", f"{dur:.3f}",
            "-vf", base_vf,
            "-af", f"aresample={AUDIO_SR},aformat=sample_rates={AUDIO_SR}:channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(seg_mp4),
        ]
    elif raw_dur * 1.25 >= dur:
        # Gentle slow-motion fit (<=1.25x) keeps 100% forward non-looping motion
        stretch = dur / raw_dur
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-t", f"{dur:.3f}",
            "-vf", f"setpts={stretch:.4f}*PTS,{base_vf}",
            "-af", f"aresample={AUDIO_SR},aformat=sample_rates={AUDIO_SR}:channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(seg_mp4),
        ]
    else:
        # Smooth ping-pong (forward + reverse) loop so motion flows continuously with zero jump cut
        pp_mp4 = seg_mp4.with_name(f"{seg_mp4.stem}_pp.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_mp4),
                "-an",
                "-filter_complex",
                f"[0:v]{base_vf},split=2[f][r];[r]reverse[rev];[f][rev]concat=n=2:v=1:a=0[vout]",
                "-map", "[vout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                str(pp_mp4),
            ],
            check=True,
        )
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1",
            "-i", str(pp_mp4),
            "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-t", f"{dur:.3f}",
            "-af", f"aresample={AUDIO_SR},aformat=sample_rates={AUDIO_SR}:channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(seg_mp4),
        ]
    subprocess.run(cmd, check=True)
    return dur


def assemble_episode(segments: list[Path], ass_path: Path, final_out: Path) -> None:
    list_file = final_out.parent / "concat_list.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in segments), encoding="utf-8")
    merged = final_out.parent / "merged_raw.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(merged)],
        check=True,
    )
    total_dur = audio_duration(merged)
    escaped_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

    bgms = sorted(list(BGM_DIR.glob("*.mp3")) + list(BGM_DIR.glob("*.wav")))
    if bgms:
        fade_out_st = max(0.0, total_dur - 1.8)
        fc = (
            f"[0:a]loudnorm=I=-16:TP=-1.5:LRA=11,aformat=sample_rates={AUDIO_SR}:channel_layouts=stereo[vo];"
            f"[1:a]aresample={AUDIO_SR},aformat=sample_rates={AUDIO_SR}:channel_layouts=stereo,"
            f"atrim=0:{total_dur:.3f},volume=0.14,afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.3f}:d=1.8[bgm];"
            "[vo][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
        )
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(merged),
            "-stream_loop", "-1", "-i", str(bgms[0]),
            "-filter_complex", fc,
            "-vf", f"ass='{escaped_ass}'",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SR), "-ac", "2",
            "-movflags", "+faststart", "-shortest",
            str(final_out),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(merged),
            "-vf", f"ass='{escaped_ass}'",
            "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,aformat=sample_rates={AUDIO_SR}:channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SR), "-ac", "2",
            "-movflags", "+faststart", "-shortest",
            str(final_out),
        ]
    subprocess.run(cmd, check=True)

    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(final_out)], text=True
        )
    )
    vdur = float(next(s for s in probe["streams"] if s["codec_type"] == "video").get("duration", probe["format"]["duration"]))
    adur = float(next(s for s in probe["streams"] if s["codec_type"] == "audio").get("duration", probe["format"]["duration"]))
    diff = abs(vdur - adur)
    status = "PASS" if diff <= 0.15 else "FAIL"
    print(f"[sync] video={vdur:.3f}s audio={adur:.3f}s diff={diff:.4f}s STATUS={status}", flush=True)
    if status != "PASS":
        raise RuntimeError(f"A/V sync check FAILED: diff={diff:.4f}s")


# ---------------------------------------------------------------------------
# 5. Standalone YouTube Auto-Upload (YT_TOKEN_JSON — zero src/ imports)
# ---------------------------------------------------------------------------
def upload_to_youtube(video_path: Path, ep_data: dict[str, Any], ep_num: int, privacy: str) -> str:
    raw_token = os.environ.get("YT_TOKEN_JSON", "").strip()
    if not raw_token and (BASE_DIR / "token.json").exists():
        raw_token = (BASE_DIR / "token.json").read_text(encoding="utf-8").strip()
    if not raw_token:
        raise RuntimeError("YT_TOKEN_JSON secret is missing! Add it to GitHub Secrets for auto-upload.")

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = Credentials.from_authorized_user_info(json.loads(raw_token), YT_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds)

    title = str(ep_data["title_mr"])[:100]
    desc = str(ep_data["description_mr"])[:4900]
    tags = [str(t)[:30] for t in (ep_data.get("tags") or ["Shorts", "MarathiHorror", "STBus"])][:15]
    privacy_clean = privacy.lower() if privacy.lower() in {"public", "unlisted", "private"} else "unlisted"

    body = {
        "snippet": {
            "title": title,
            "description": desc,
            "tags": tags,
            "categoryId": "24",
            "defaultLanguage": "mr",
        },
        "status": {
            "privacyStatus": privacy_clean,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    print(f"[youtube] Uploading EP {ep_num}/10: '{title}' ({privacy_clean})...", flush=True)
    response = None
    while response is None:
        status, response = req.next_chunk()
        if status:
            print(f"[youtube] Progress: {int(status.progress() * 100)}%", flush=True)
    vid_id = str(response["id"])
    print(f"[youtube] Uploaded! https://youtube.com/shorts/{vid_id}", flush=True)
    return vid_id


def resolve_episode(arg_episode: str, state: dict[str, Any]) -> int | None:
    last_done = int(state.get("last_completed_episode", 0))
    total_eps = int(state.get("total_episodes", 10))
    if arg_episode.strip().lower() in {"", "auto"}:
        if last_done >= total_eps or int(state.get("next_episode", 1)) > total_eps:
            return None
        return max(1, int(state.get("next_episode", last_done + 1)))
    ep_num = int(arg_episode)
    if ep_num < 1 or ep_num > total_eps:
        raise ValueError(f"Episode must be between 1 and {total_eps}, got {ep_num}")
    return ep_num


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel Marathi 2D anime horror daily automation (Last ST Bus)")
    parser.add_argument("--episode", type=str, default="auto", help="'auto' (reads state_horror.json) or 1..10")
    parser.add_argument("--only-shot", type=str, default="", help="Optional single shot ID for quick test")
    parser.add_argument("--upload-test", action="store_true", help="Upload --only-shot animated clip as unlisted demo (no state change)")
    parser.add_argument("--dry-run", action="store_true", help="Render animated MP4 without YouTube upload or state update")
    parser.add_argument("--privacy", choices=["public", "unlisted", "private"], default=None)
    args = parser.parse_args()

    state = load_json(STATE_FILE, {"total_episodes": 10, "last_completed_episode": 0, "next_episode": 1, "uploaded_videos": {}})
    characters_cfg = load_json(CHARACTERS_FILE)
    plan_cfg = load_json(EPISODES_FILE)
    if not characters_cfg or not plan_cfg:
        raise FileNotFoundError(f"Missing required metadata files in {SERIES_DIR}")

    ep_num = resolve_episode(args.episode, state)
    if ep_num is None:
        print("All 10 episodes completed", flush=True)
        return 0

    ep_data = next((ep for ep in plan_cfg.get("episodes", []) if int(ep["episode"]) == ep_num), None)
    if not ep_data:
        raise ValueError(f"Episode {ep_num} not found in {EPISODES_FILE}")

    api_keys = load_agnes_api_keys() if (os.environ.get("AGNES_API_KEY", "").strip()) else []
    hf_tokens = load_hf_tokens()
    has_hf = bool(hf_tokens)
    if not api_keys and not has_hf:
        raise RuntimeError("Need AGNES_API_KEY and/or HF_TOKEN for real moving animation (no static fallback allowed).")
    print(
        f"[horror] Starting EP {ep_num}/10: {ep_data['title_mr']} | "
        f"Agnes keys={len(api_keys)} | HF tokens={len(hf_tokens)} | MODE=ONLY_MOVING_ANIMATION",
        flush=True,
    )

    ep_out = OUT_DIR / f"ep{ep_num:02d}"
    raw_dir = ep_out / "raw_clips"
    seg_dir = ep_out / "segments"
    ep_img_dir = ep_out / "images"
    ep_audio_dir = ep_out / "audio"
    for d in (raw_dir, seg_dir, ep_img_dir, ep_audio_dir):
        d.mkdir(parents=True, exist_ok=True)

    shots = [s for s in ep_data["shots"] if not args.only_shot or s["id"] == args.only_shot]
    if not shots:
        raise ValueError(f"Shot id not found in EP {ep_num}: {args.only_shot}")

    segments: list[Path] = []
    seg_durs: list[float] = []
    key_idx = 0
    agnes_queue_full = False
    video_backends: list[str] = []

    default_chunks = "3" if len(hf_tokens) >= 3 else ("2" if len(hf_tokens) == 2 else "1")
    max_chunks = int(os.environ.get("HORROR_MAX_CHUNKS_PER_SHOT", default_chunks))

    for s_idx, shot in enumerate(shots):
        img_path = ensure_shot_image(shot, ep_num, s_idx, characters_cfg, api_keys, ep_img_dir)
        aud_path = ensure_shot_audio(shot, ep_num, characters_cfg, ep_audio_dir)
        aud_dur = audio_duration(aud_path)

        raw_mp4 = raw_dir / f"{shot['id']}_raw.mp4"
        seg_mp4 = seg_dir / f"{shot['id']}_seg.mp4"

        if raw_mp4.exists() and raw_mp4.stat().st_size > 10_000:
            print(f"[Cache] Using cached animated clip: {raw_mp4}", flush=True)
            video_backends.append("cached_animated_clip")
        else:
            needed_chunks = max(1, min(max_chunks, math.ceil(aud_dur / 4.2)))
            print(
                f"[horror] Shot {s_idx + 1}/{len(shots)} {shot['id']}: audio={aud_dur:.2f}s -> "
                f"chaining up to {needed_chunks} continuous moving AI clip(s)",
                flush=True,
            )
            chained_clips: list[Path] = []
            cur_img = img_path
            for c_idx in range(needed_chunks):
                chunk_mp4 = raw_dir / f"{shot['id']}_c{c_idx}.mp4"
                chunk_prompt = shot["motion_prompt"] if c_idx == 0 else (
                    f"Continue the exact same scene smoothly in real-time motion from the starting frame, "
                    f"keeping character appearance and art style strictly identical. {shot['motion_prompt']}"
                )
                provider_errs: list[str] = []
                got_moving = False

                # Provider 1: Agnes AI (agnes-video-2.5-flash, key rotation)
                if api_keys and not agnes_queue_full:
                    try:
                        vid, used_idx = submit_agnes_i2v(
                            cur_img, chunk_prompt, int(shot.get("seconds", 4)), api_keys, key_idx
                        )
                        poll_and_download_agnes(vid, api_keys[used_idx % len(api_keys)], chunk_mp4)
                        key_idx = used_idx + 1
                        video_backends.append("agnes_video_2_5_flash")
                        got_moving = True
                    except Exception as exc:
                        err_s = str(exc)
                        provider_errs.append(f"Agnes: {err_s}")
                        print(f"[Agnes] Failed for {shot['id']} chunk {c_idx}: {err_s}", flush=True)
                        if "video_queue_full" in err_s.lower() or "503" in err_s:
                            agnes_queue_full = True

                # Provider 2-4: HuggingFace ZeroGPU (LTX-Video Distilled -> DeepRat LTX -> Wan 2.1 Fast)
                if not got_moving and has_hf:
                    try:
                        backend = generate_hf_i2v_clip(cur_img, chunk_prompt, 4, chunk_mp4)
                        video_backends.append(backend)
                        got_moving = True
                    except Exception as exc:
                        provider_errs.append(f"HF: {exc}")
                        print(f"[HF] Failed for {shot['id']} chunk {c_idx}: {exc}", flush=True)

                if not got_moving:
                    if c_idx == 0:
                        allow_2d_fx = os.environ.get("HORROR_ALLOW_2D_FX", "0").strip().lower() in {"1", "true", "yes"}
                        if allow_2d_fx:
                            print(
                                f"[2D-FX] All AI video providers unavailable for {shot['id']} "
                                f"({' || '.join(provider_errs)}) -> switching to layered 2D horror animation.",
                                flush=True,
                            )
                            fx_backend = render_horror_2d_fx_clip(img_path, aud_dur, shot, s_idx, chunk_mp4)
                            video_backends.append(fx_backend)
                            chained_clips.append(chunk_mp4)
                            break
                        # STRICT NO STATIC FALLBACK for every shot's first clip when HORROR_ALLOW_2D_FX is off
                        raise RuntimeError(
                            f"ALL moving-video providers failed for {shot['id']} "
                            f"(strict no-static-fallback enforced): {' || '.join(provider_errs)}"
                        )
                    print(
                        f"[horror] Continuation chunk {c_idx} unavailable for {shot['id']}; "
                        f"continuing smoothly with {len(chained_clips)} real moving clip(s).",
                        flush=True,
                    )
                    break

                chained_clips.append(chunk_mp4)
                if c_idx + 1 < needed_chunks:
                    cur_dur = sum(audio_duration(p) for p in chained_clips)
                    if cur_dur >= aud_dur * 0.92:
                        break
                    last_png = raw_dir / f"{shot['id']}_c{c_idx}_last.png"
                    cur_img = extract_last_frame(chunk_mp4, last_png)

            if len(chained_clips) == 1:
                raw_mp4 = chained_clips[0]
            else:
                raw_mp4 = concat_chained_clips(chained_clips, raw_mp4)
                print(
                    f"[horror] Chained {len(chained_clips)} continuous AI clips for {shot['id']} -> "
                    f"{audio_duration(raw_mp4):.2f}s real motion",
                    flush=True,
                )

        seg_dur = build_shot_segment(raw_mp4, aud_path, seg_mp4)
        segments.append(seg_mp4)
        seg_durs.append(seg_dur)

    print(f"[horror] Animated clip backends used: {video_backends}", flush=True)

    if args.only_shot:
        ass_path = _build_marathi_ass(shots, seg_durs, ep_num, ep_out / f"{args.only_shot}.ass")
        test_final = ep_out / f"{args.only_shot}_demo_final.mp4"
        assemble_episode(segments, ass_path, test_final)
        print(f"TEST ANIMATED CLIP READY: {test_final} ({seg_durs[0]:.2f}s, backend={video_backends[0]})", flush=True)
        if args.upload_test:
            test_meta = {
                "title_mr": f"रात्री ११:५५ ची शेवटची ST | EP {ep_num}/10 DEMO #Shorts #Video #MarathiHorror",
                "description_mr": ep_data["description_mr"],
                "tags": ep_data.get("tags", ["Shorts", "Video", "MarathiHorror", "STBus"]),
            }
            vid_id = upload_to_youtube(test_final, test_meta, ep_num, "unlisted")
            print(f"TEST_DEMO_YOUTUBE_URL=https://youtube.com/shorts/{vid_id}", flush=True)
        return 0

    ass_path = _build_marathi_ass(shots, seg_durs, ep_num, ep_out / f"ep{ep_num:02d}.ass")
    final_mp4 = ep_out / f"last_st_bus_ep{ep_num:02d}_final.mp4"
    assemble_episode(segments, ass_path, final_mp4)
    print(f"[horror] FINAL ANIMATED EPISODE READY: {final_mp4} ({final_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    dry_run = args.dry_run or os.environ.get("DRY_RUN", "").strip().lower() in {"true", "1", "yes"}
    if dry_run:
        print("[horror] Dry-run enabled: skipping YouTube upload and state update.", flush=True)
        return 0

    privacy = args.privacy or os.environ.get("PRIVACY_STATUS", "unlisted").strip() or "unlisted"
    video_id = upload_to_youtube(final_mp4, ep_data, ep_num, privacy)

    state["last_completed_episode"] = max(int(state.get("last_completed_episode", 0)), ep_num)
    state["next_episode"] = min(int(state.get("total_episodes", 10)) + 1, ep_num + 1)
    state.setdefault("uploaded_videos", {})[f"ep{ep_num:02d}"] = {
        "video_id": video_id,
        "url": f"https://youtube.com/shorts/{video_id}",
        "title": ep_data["title_mr"],
        "privacy": privacy,
        "uploaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    save_json(STATE_FILE, state)
    print(f"[horror] Updated state_horror.json -> last_completed={state['last_completed_episode']} next={state['next_episode']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())