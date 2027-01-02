#!/usr/bin/env python3
"""
Standalone emotional "Sun Mere Humsafar (Sad)" flat-2D hand-drawn anime reel generator (v2).

STRICT ISOLATION: Zero imports or file access outside series/humsafar_sad_reel/.
Instagram-only: ZERO YouTube upload by default.
Clean-air lock: ZERO rain, ZERO umbrellas, ZERO floating dots/dust/petals/fireflies.

True 2D Emotion & Animation (works 100% even when HF ZeroGPU quota is exhausted!):
- Emotion-first cinematography: genuine eye contact, heartbreak slump, REAL anime tears streaming
  down cheeks, reddened glistening eyes looking up at the moon (zero stiff passport-photo poses!).
- Pixel-locked multi-frame 2D character animation per beat via Agnes i2i + feathered diff mask:
  * Blink / eyes-closed emotional frames on EVERY beat (smoothly timed like a real anime short!)
  * Visible tear-rolling / breathing / head-bow frame transitions
  * 24fps RMS-driven kuchi-paku lip-sync on heartbreak speaking beats (B3, B4, B5)
- Trembling heartbroken Hindi shayari voiceover via gemini-3.8-flash-tts (3-key rotation, Fenrir)
- Outputs TWO ready-for-Instagram MP4s (1080x1920@24fps):
  1. humsafar_sad_voiced_30s.mp4      (crying/blinking animation + trembling Hindi shayari voice + sad bed + fading text)
  2. humsafar_sad_song_ready_30s.mp4  (same crying/blinking animation + fading text + soft bed, NO voiceover)
"""
from __future__ import annotations

import argparse
import base64
import io
import math
import os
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
from PIL import Image, ImageChops, ImageFilter

SERIES_DIR = Path(__file__).resolve().parent
REFS_DIR = SERIES_DIR / "assets" / "references"
SHAYARI_DIR = SERIES_DIR / "assets" / "shayari"
OUT_DIR = SERIES_DIR / "outputs"

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024
XFADE_SEC = 0.40

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
if AGNES_BASE.endswith("/v1"):
    AGNES_BASE = AGNES_BASE[:-3]
AGNES_IMAGE_MODEL = os.environ.get("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip()

TTS_MODELS = [
    os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip() or "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
]

STYLE_PREFIX = (
    "flat 2D hand-drawn cel-shaded Indian anime movie screencap, Makoto Shinkai inspired emotional expression "
    "with crisp bold dark ink outlines, deeply expressive anime eyes, painted watercolor background, "
    "dramatic warm-vs-cool flat color blocks, zero 3D shading"
)
NEGATIVE_PROMPT = (
    "stiff passport pose, staring blankly at camera, awkward straight posture, emotionless face, "
    "rain, umbrella, wet road, droplets, floating particles, floating dots, dust motes, petals, "
    "fireflies, glowing orbs, sparkles, confetti, 3d, 3d render, pixar, disney, cgi, blender, "
    "unreal engine, octane render, glossy plastic skin, photorealistic, realistic photo, "
    "semi-realistic, changed outfits, mismatched faces, duplicate character, twin, extra person, "
    "extra silhouette, extra fingers, text, watermark, captions, logo"
)

CHARACTERS = {
    "boy": (
        "22-year-old gentle Indian young man, muted navy-blue knit crewneck sweater with crisp white shirt collar "
        "peeking neatly, warm beige chino trousers, dark brown loafers, slightly tousled dark black hair, "
        "deeply soulful expressive dark anime eyes"
    ),
    "girl": (
        "21-year-old Indian young woman, soft sage-green cotton anarkali kurta with delicate ivory dupatta "
        "draped over her shoulder, ivory salwar, tiny pearl earrings, long flowing dark brown hair, "
        "tiny bindi, deeply tender affectionate warm smile"
    ),
}

REF_POSES = {
    "boy": (
        "Solo three-quarter standing portrait with gentle emotional soulful eyes and soft natural posture, "
        "navy-blue knit sweater over white collar clearly visible, warm golden evening courtyard background, "
        "NO other people, NO rain, NO text"
    ),
    "girl": (
        "Solo three-quarter standing portrait with warm affectionate loving smile and gentle glowing eyes, "
        "soft sage-green kurta and ivory dupatta clearly visible, sunlit pastel terrace background, "
        "NO other people, NO rain, NO text"
    ),
}

# Exact 6 emotional storytelling beats with REAL expression, eye-contact, tears & multi-frame edits!
BEATS: list[dict[str, Any]] = [
    {
        "id": "b1_memory_gaze",
        "title": "Memory Intro — Warm Eye Contact",
        "chars": ["boy", "girl"],
        "palette": "warm_golden",
        "cam": "slow_push",
        "lip_sync": False,
        "voice_line": "कुछ लोग पास नहीं होते... <short pause> फिर भी हर साँस में रहते हैं।",
        "voice_style": "soft aching nostalgic young Indian man speaking trembling quiet Hindi shayari, warm fond memory turning bittersweet",
        "prompt": (
            "Intimate golden-hour 2D anime romantic movie frame on a breezy dry rooftop terrace overlooking distant warm hills "
            "(NO rain, NO floating dots, clear amber-peach sky). DO NOT face camera — the boy and girl stand angled closely facing EACH OTHER, "
            "gazing deeply into each other's eyes with soft genuine fond smiles, her ivory dupatta gently swept sideways by the evening breeze, "
            "golden warm sunlight across both faces. STRICT COUNT: EXACTLY 1 boy and 1 girl."
        ),
        "blink_edit": (
            "Edit ONLY their eyes and slight hair/dupatta breeze: gently close the girl's eyes in a blissful shy smile and half-close the boy's eyes "
            "in a tender loving blink, shifting the trailing edge of her ivory dupatta slightly higher in the breeze. "
            "Keep EVERY other pixel, pose, face, outfit, lighting, and background 100% strictly identical."
        ),
    },
    {
        "id": "b2_tender_sunset",
        "title": "Sunset Closeness — Head on Shoulder",
        "chars": ["boy", "girl"],
        "palette": "warm_golden",
        "cam": "gentle_drift",
        "lip_sync": False,
        "voice_line": "वक्त ने रास्ते बदल दिए... <short pause> पर दिल आज भी उसी शाम में है।",
        "voice_style": "tender quiet melancholic young Indian man speaking poetic Hindi shayari, gentle sigh of longing",
        "prompt": (
            "Heartwarming deeply emotional dry sunset 2D anime close-up medium shot on a quiet stone balcony "
            "(NO rain, NO petals, NO floating dots, deep glowing amber-orange dusk sky). The girl leans her head tenderly against the boy's "
            "navy-sweater shoulder with peaceful happy eyes, while the boy looks gently down at her with quiet adoration, "
            "both of their hands interlaced warmly together in the foreground. STRICT COUNT: EXACTLY 1 boy and 1 girl."
        ),
        "blink_edit": (
            "Edit ONLY the boy's eyes to be softly closed in peaceful contentment and tilt his smile just slightly warmer. "
            "Keep her head position, hands, clothes, faces, background, and lighting 100% strictly identical."
        ),
    },
    {
        "id": "b3_empty_chair_pain",
        "title": "Reality Shift — Empty Chair & Bowed Head",
        "chars": ["boy"],
        "palette": "melancholy_blue",
        "cam": "sad_pullback",
        "lip_sync": True,
        "voice_line": "दो कप चाय अब भी रख देता हूँ... <sigh> शायद आदत तुमसे ज़्यादा वफ़ादार है।",
        "voice_style": "broken fragile quiet young Indian man speaking aching Hindi shayari, voice trembling gently with quiet loneliness",
        "prompt": (
            "Heart-wrenching dry twilight 2D anime dramatic medium-wide shot inside a dim quiet room beside pale blue evening balcony curtains "
            "(NO rain, NO floating dust, NO extra people). DO NOT stare at camera — the lone boy sits heavily slumped at a small wooden table, "
            "elbows resting on the table, gazing down painfully at the EMPTY chair across from him beside two untouched cold cups of tea, "
            "deep hurt and exhaustion etched clearly on his brows and shadowed eyes. STRICT COUNT: Solo 1 boy ONLY, ZERO other people."
        ),
        "blink_edit": (
            "Edit ONLY the boy's eyes to be closed tightly in quiet grief with slightly tighter furrowed eyebrows, keeping his head, "
            "hands, table, two tea cups, chair, curtains, and shadowed room 100% strictly identical."
        ),
        "mouth_edit": (
            "Edit ONLY the boy's mouth to be slightly parted open mid-whisper in a quiet sorrowful speaking shape. "
            "Keep EVERY other pixel 100% strictly identical."
        ),
    },
    {
        "id": "b4_crying_photo",
        "title": "Heartbreak Peak — Real Tears Over Photo",
        "chars": ["boy"],
        "palette": "melancholy_blue",
        "cam": "tear_ecu",
        "lip_sync": True,
        "voice_line": "तस्वीरों से बातें तो कर लेता हूँ... <short pause> बस वो हँसी अब लौटती नहीं।",
        "voice_style": "heartbroken crying-holding-back tears young Indian man speaking trembling emotional Hindi shayari, soft choked break in voice",
        "prompt": (
            "Devastating deeply emotional dry night 2D anime EXTREME CLOSE-UP shot lit warmly from one side by a dim bedside lamp "
            "against deep cool midnight-blue wall shadows (NO rain, NO floating dust, NO sparkles). The boy clutches a small white-bordered "
            "photo tightly near his chest with trembling fingers; his eyes are REDDENED, wide and FILLED WITH REAL SHIMMERING TEARS, "
            "ONE CLEAR TEAR TRACK rolling visibly down his cheek, painfully heartbroken furrowed eyebrows and parted grieving lips. "
            "Clean empty shadowed wall behind him. STRICT COUNT: Solo 1 boy ONLY, NO other people, NO distant silhouette."
        ),
        "blink_edit": (
            "Edit ONLY the boy's eyes and cheek tear: gently close both tear-soaked eyes tightly squeezing out one more clear shimmering teardrop "
            "sliding lower down his cheek in quiet agony. Keep head, photo, hands, clothes, lamp glow, and wall 100% strictly identical."
        ),
        "mouth_edit": (
            "Edit ONLY the boy's mouth to be clearly parted in a trembling choked heartbreaking speaking shape while tears glisten on his cheeks. "
            "Keep eyes, brows, photo, hair, and background 100% strictly identical."
        ),
    },
    {
        "id": "b5_moonlight_tears",
        "title": "Bittersweet Climax — Tears Under the Moon",
        "chars": ["boy"],
        "palette": "starry_night",
        "cam": "emotional_tiltup",
        "lip_sync": True,
        "voice_line": "शिकवा नहीं कि तुम चले गए... <short pause> बस तुम जैसा कोई फिर मिला नहीं।",
        "voice_style": "deeply moved bittersweet aching young Indian man speaking heartfelt Hindi shayari, fragile emotional release",
        "prompt": (
            "Breathtaking poignant dry starry-night 2D anime close-medium SIDE-THREE-QUARTER shot on the quiet rooftop railing "
            "beneath a deep indigo sky with a glowing crisp crescent moon (NO rain, NO fireflies, NO floating glowing orbs). "
            "DO NOT smile normally or look straight at camera — the lone boy tilts his face UP toward the crescent moon, "
            "glistening wet tear-filled eyes reflecting soft moonlight, a fragile trembling bittersweet half-smile of quiet heartbreak, "
            "gentle night breeze sweeping his hair slightly aside. Empty terrace behind him. STRICT COUNT: Solo 1 boy ONLY, ZERO other people."
        ),
        "blink_edit": (
            "Edit ONLY the boy's eyes to gently close for a long emotional exhale as his moonlit cheek glimmers softly with a tear line. "
            "Keep his upturned head angle, hair, moon, sky, railing, and clothes 100% strictly identical."
        ),
        "mouth_edit": (
            "Edit ONLY the boy's mouth to be gently parted mid-sentence in a soft emotional bittersweet speaking shape. "
            "Keep EVERY other pixel 100% strictly identical."
        ),
    },
    {
        "id": "b6_lonely_bench",
        "title": "Quiet Fade — Empty Bench Beside Him",
        "chars": ["boy"],
        "palette": "starry_night",
        "cam": "fade_out_pull",
        "lip_sync": False,
        "voice_line": "अधूरे ही सही, हम आज भी तुम्हारे हैं... <short pause> सुन मेरे हमसफ़र।",
        "voice_style": "soft breathless quiet heartbreak young Indian man speaking slow fading final Hindi shayari line",
        "prompt": (
            "Poetic aching silent night 2D anime wide shot from behind looking at a dry hilltop wooden bench beneath ONE warm glowing vintage streetlamp "
            "and clear midnight-blue sky (NO rain, NO fireflies, NO floating dots). The lone boy sits slumped slightly forward with his head bowed low "
            "on the FAR LEFT edge of the bench, leaving the entire right two-thirds of the bench heartbreakingly EMPTY under the warm cone of light. "
            "STRICT COUNT: Solo 1 boy silhouette ONLY, ZERO other people or silhouettes anywhere."
        ),
        "blink_edit": (
            "Edit ONLY the boy's posture slightly lowering his head a touch deeper in quiet solitude and softening the warm glow of the lamp slightly. "
            "Keep the bench, empty space, path, sky, and background 100% strictly identical."
        ),
    },
]


def load_agnes_keys() -> list[str]:
    keys: list[str] = []
    for name in ("AGNES_API_KEY", "AGNES_API_KEY_2", "AGNES_API_KEY_3"):
        val = os.environ.get(name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def load_gemini_keys() -> list[str]:
    keys: list[str] = []
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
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


def _strip_cue_tags(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text)).strip()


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


# ---------------------------------------------------------------------------
# 1. Agnes Image Generation + Pixel-Locked Localized Animation Edits
# ---------------------------------------------------------------------------
def generate_image_agnes(prompt: str, out_path: Path, keys: list[str], ref_images: list[Path] | None = None) -> bool:
    if not keys:
        return False
    url = f"{AGNES_BASE}/v1/images/generations"
    full_prompt = f"{STYLE_PREFIX}. {prompt} Clean clear air, NO rain, NO floating dots/particles, NO text. Avoid: {NEGATIVE_PROMPT}."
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
            for retry in range(2):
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
                    if r.status_code in (429, 503) and retry == 0:
                        time.sleep(5)
                        continue
                    break
                except Exception as exc:
                    print(f"[image] Agnes ({tag}) key#{idx+1} err: {str(exc)[:150]}", flush=True)
                    break
    return False


def _composite_pixel_locked_edit(base_png: Path, raw_edit_png: Path, out_png: Path, min_pct: float = 0.03, max_pct: float = 38.0) -> tuple[bool, float]:
    """Composite ONLY the animated local change (eyes/tears/mouth/dupatta) onto the pixel-locked base frame."""
    base = Image.open(base_png).convert("RGB").resize((REF_W, REF_H), Image.Resampling.LANCZOS)
    edited = Image.open(raw_edit_png).convert("RGB").resize((REF_W, REF_H), Image.Resampling.LANCZOS)
    diff_gray = ImageChops.difference(base, edited).convert("L")
    mask_bin = diff_gray.point(lambda p: 255 if p >= 24 else 0)
    pct = 100.0 * mask_bin.histogram()[255] / (REF_W * REF_H)
    if pct < min_pct or pct > max_pct or not mask_bin.getbbox():
        return False, pct
    soft_mask = mask_bin.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.GaussianBlur(radius=5))
    Image.composite(edited, base, soft_mask).save(out_png, "PNG")
    return True, pct


def generate_locked_edit(base_png: Path, edit_prompt: str, out_png: Path, agnes_keys: list[str], label: str) -> bool:
    if not agnes_keys or not base_png.exists():
        return False
    url = f"{AGNES_BASE}/v1/images/generations"
    payload = {
        "model": AGNES_IMAGE_MODEL,
        "prompt": f"{edit_prompt} Avoid: {NEGATIVE_PROMPT}.",
        "size": "1K",
        "ratio": "3:4",
        "extra_body": {"image": [_png_to_data_uri(base_png)], "response_format": "url"},
    }
    raw_tmp = out_png.with_name(f"{out_png.stem}_raw.png")
    for attempt in range(2):
        for idx, key in enumerate(agnes_keys):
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
                            _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(raw_tmp, "PNG")
                            ok, pct = _composite_pixel_locked_edit(base_png, raw_tmp, out_png)
                            raw_tmp.unlink(missing_ok=True)
                            if ok:
                                print(f"[anim-edit] {label} OK ({pct:.2f}% pixel delta) -> {out_png.name}", flush=True)
                                return True
                            print(f"[anim-edit] {label} rejected ({pct:.2f}% delta) try#{attempt+1}; retrying...", flush=True)
                            break
                print(f"[anim-edit] {label} key#{idx+1} HTTP {r.status_code}: {r.text[:160]}", flush=True)
                if r.status_code in (429, 503):
                    time.sleep(4)
            except Exception as exc:
                print(f"[anim-edit] {label} key#{idx+1} err: {str(exc)[:150]}", flush=True)
        raw_tmp.unlink(missing_ok=True)
    return False


# ---------------------------------------------------------------------------
# 2. Heartbreaking Emotional Hindi Shayari Voiceover (gemini-3.8-flash-tts)
# ---------------------------------------------------------------------------
def synthesize_shayari_voice(beat: dict[str, Any], out_wav: Path) -> Path:
    keys = load_gemini_keys()
    if not keys:
        raise RuntimeError("GEMINI_API_KEY missing for emotional shayari voiceover.")
    from google import genai

    text = beat["voice_line"]
    style = beat["voice_style"]
    voice = "Fenrir"
    last_err: Exception | None = None
    for k_idx, api_key in enumerate(keys):
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 90_000})
        for model_name in TTS_MODELS:
            attempts = [28.0, 28.0] if "3.8" in model_name else [45.0]
            for a_idx, t_sec in enumerate(attempts):
                try:
                    clean_t = _strip_cue_tags(text).replace("…", ", ").strip()
                    use_t = clean_t if a_idx > 0 else text
                    use_s = re.sub(r"\bwhisper\b", "soft quiet emotional speaking voice", style, flags=re.IGNORECASE) if a_idx > 0 else style
                    if "3.8" in model_name:
                        resp = _call_with_timeout(
                            lambda m=model_name, ut=use_t, us=use_s: client.interactions.create(
                                model=m,
                                input=[{
                                    "type": "user_input",
                                    "content": [{
                                        "type": "text",
                                        "text": ut,
                                        "annotations": [{"type": "speech_metadata", "style": us}],
                                    }],
                                }],
                                response_format={"type": "audio"},
                                generation_config={"speech_config": [{"voice": voice}]},
                            ),
                            timeout_sec=t_sec,
                        )
                        raw = _extract_audio_bytes_from_interaction(resp)
                        if raw:
                            out_wav.parent.mkdir(parents=True, exist_ok=True)
                            out_wav.write_bytes(_ensure_wav_24k_mono(raw))
                            print(f"[tts] {beat['id']} ({model_name}, key#{k_idx+1}, {'clean' if a_idx else 'full'}) -> {_probe_duration(out_wav):.2f}s", flush=True)
                            return out_wav
                    else:
                        prompt = f"Speak ONLY this heartfelt sad Hindi shayari line with deep aching emotion ({use_s}):\n\n{use_t}"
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
                                    print(f"[tts] {beat['id']} ({model_name}, key#{k_idx+1}) -> {_probe_duration(out_wav):.2f}s", flush=True)
                                    return out_wav
                    raise RuntimeError("Empty audio")
                except Exception as exc:
                    last_err = exc
                    print(f"[tts] {model_name} key#{k_idx+1} try#{a_idx+1} skipped for {beat['id']}: {str(exc)[:160]}", flush=True)
                    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                        break
                    time.sleep(1.5)
    raise RuntimeError(f"All Gemini TTS failed for {beat['id']}: {last_err}")


# ---------------------------------------------------------------------------
# 3. 24fps Hand-Drawn Frame Timeline (Blink + Tear + RMS Kuchi-Paku Lip-Sync!)
# ---------------------------------------------------------------------------
def _wav_mouth_open_flags(wav_path: Path, total_frames: int) -> list[bool]:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return [False] * total_frames
    if sw != 2 or sr <= 0 or not raw:
        return [False] * total_frames
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch > 1:
        samples = samples[::ch]
    spf = max(1, int(round(sr / OUT_FPS)))
    rms_vals = [
        math.sqrt(sum(s * s for s in samples[f * spf:f * spf + spf]) / len(samples[f * spf:f * spf + spf]))
        if samples[f * spf:f * spf + spf]
        else 0.0
        for f in range(total_frames)
    ]
    peak = max(rms_vals) if rms_vals else 0.0
    if peak < 140.0:
        return [False] * total_frames
    hi_th, lo_th = peak * 0.22, peak * 0.13
    flags: list[bool] = []
    state, hold = False, 0
    for r in rms_vals:
        if hold > 0:
            hold -= 1
            flags.append(state)
            continue
        if not state and r >= hi_th:
            state, hold = True, 1
        elif state and r <= lo_th:
            state, hold = False, 1
        flags.append(state)
    return flags


def _palette_grade(palette: str) -> str:
    if palette == "warm_golden":
        return "eq=brightness='0.016+0.010*sin(t*1.2)':contrast=1.06:saturation=1.10:eval=frame,colorbalance=rs=0.05:gs=0.01:bs=-0.04:rh=0.06:gh=0.02:bh=-0.03,vignette=PI/5.2"
    if palette == "melancholy_blue":
        return "eq=brightness='-0.03+0.008*sin(t*0.9)':contrast=1.09:saturation=0.82:eval=frame,colorbalance=rs=-0.05:gs=-0.01:bs=0.08:rm=-0.02:gm=0.0:bm=0.05,vignette=PI/4.0"
    return "eq=brightness='-0.02+0.010*sin(t*0.8)':contrast=1.11:saturation=0.90:eval=frame,colorbalance=rs=-0.04:gs=-0.01:bs=0.07:rh=0.06:gh=0.02:bh=-0.02,vignette=PI/3.8"


def render_animated_beat_clip(
    base_png: Path,
    blink_png: Path | None,
    mouth_png: Path | None,
    wav_path: Path | None,
    beat: dict[str, Any],
    dur: float,
    out_mp4: Path,
    use_lipsync: bool,
) -> str:
    """Build genuine 24fps pixel-locked 2D animation (eyes blink/squeeze shut + RMS lip-sync + camera drift)."""
    frames = max(48, int(round(dur * OUT_FPS)))
    lip_flags = _wav_mouth_open_flags(wav_path, frames) if (use_lipsync and mouth_png and mouth_png.exists() and wav_path and wav_path.exists()) else [False] * frames

    # Schedule natural emotional blinks / eyes-closed moments (real anime timing, NOT robotic!)
    blink_mask = [False] * frames
    if blink_png and blink_png.exists():
        b_id = beat["id"]
        if b_id in ("b3_empty_chair_pain", "b4_crying_photo", "b5_moonlight_tears"):
            # Quick blink early + long aching eyes-closed emotional beat in second half!
            intervals = [(0.9, 1.18), (dur * 0.56, dur * 0.80)]
        elif b_id == "b6_lonely_bench":
            # Slow gradual bow into silent solitude from 45% onward
            intervals = [(dur * 0.45, dur * 0.98)]
        else:
            # Tender warm anime blinks
            intervals = [(1.1, 1.38), (dur * 0.62, dur * 0.78)]
        for st_s, en_s in intervals:
            for f in range(max(0, int(st_s * OUT_FPS)), min(frames, int(en_s * OUT_FPS))):
                blink_mask[f] = True

    seq_dir = out_mp4.parent / f"_seq_{out_mp4.stem}"
    seq_dir.mkdir(parents=True, exist_ok=True)
    fd = 1.0 / OUT_FPS
    base_abs = base_png.resolve()
    blink_abs = blink_png.resolve() if (blink_png and blink_png.exists()) else base_abs
    mouth_abs = mouth_png.resolve() if (mouth_png and mouth_png.exists()) else base_abs

    lines: list[str] = []
    blink_frames = 0
    mouth_frames = 0
    for f in range(frames):
        if blink_mask[f]:
            chosen = blink_abs
            blink_frames += 1
        elif lip_flags[f]:
            chosen = mouth_abs
            mouth_frames += 1
        else:
            chosen = base_abs
        lines.append(f"file '{chosen}'\nduration {fd:.6f}")
    lines.append(f"file '{base_abs}'")
    seq_txt = seq_dir / "seq.txt"
    seq_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_seq = seq_dir / "raw.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(seq_txt),
            "-vf", f"scale={REF_W}:{REF_H},fps={OUT_FPS},format=yuv420p",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            str(raw_seq),
        ],
        check=True,
    )

    up_w, up_h = OUT_W * 2, OUT_H * 2
    pw, ph = int(OUT_W * 1.22), int(OUT_H * 1.22)
    cam = beat["cam"]
    if cam in ("slow_push", "tear_ecu"):
        z_end = 0.14 if cam == "tear_ecu" else 0.11
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.02+{z_end}*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.41-ih/zoom*0.41':d=1:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
    elif cam == "gentle_drift":
        cam_vf = f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})*(0.24+0.52*(0.5-0.5*cos(PI*t/{dur:.3f})))':y='(ih-{OUT_H})*(0.42+0.03*sin(t*1.1))'"
    elif cam == "emotional_tiltup":
        cam_vf = f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})/2':y='(ih-{OUT_H})*(0.82-0.62*(0.5-0.5*cos(PI*t/{dur:.3f})))'"
    else:  # sad_pullback, fade_out_pull
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.15-0.13*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.48-ih/zoom*0.48':d=1:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"

    grade = _palette_grade(beat["palette"])
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_seq),
            "-vf", f"{cam_vf},{grade},format=yuv420p",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
            str(out_mp4),
        ],
        check=True,
    )
    shutil.rmtree(seq_dir, ignore_errors=True)
    info = f"blink={100*blink_frames/frames:.0f}%,lip={100*mouth_frames/frames:.0f}%"
    print(f"[anim] {beat['id']} ({dur:.2f}s, {info}) -> {out_mp4.name}", flush=True)
    return info


# ---------------------------------------------------------------------------
# 4. Expressive Slow Sad Piano-Style Acoustic Bed (ZERO rain!)
# ---------------------------------------------------------------------------
def synthesize_sad_bed(out_wav: Path, total_sec: float) -> Path:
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
    seg_s = total_sec / len(chords)
    pad_wav = out_wav.with_name("_pad.wav")
    buf = bytearray()
    for i in range(n):
        t = i / sr
        c_idx = min(len(chords) - 1, int(t // seg_s))
        lt = t - c_idx * seg_s
        env = math.sin(math.pi * min(1.0, lt / seg_s)) ** 0.55
        if t < 0.8:
            env *= t / 0.8
        if t > total_sec - 2.2:
            env *= max(0.0, (total_sec - t) / 2.2)
        f1, f2, f3 = chords[c_idx]
        sig = (
            0.38 * math.sin(2.0 * math.pi * f1 * t)
            + 0.28 * math.sin(2.0 * math.pi * f2 * t)
            + 0.20 * math.sin(2.0 * math.pi * f3 * t)
            + 0.14 * math.sin(2.0 * math.pi * (f1 * 0.5) * t)
        )
        # Soft piano-like melancholy arpeggio plucks on each beat
        note_f = [f1 * 2, f2 * 2, f3 * 2, f2 * 2][min(3, int((lt / seg_s) * 4))]
        nt = lt - int((lt / seg_s) * 4) * (seg_s / 4.0)
        pluck = math.exp(-nt * 2.8) * 0.26 * math.sin(2.0 * math.pi * note_f * t)
        s = max(-0.85, min(0.85, sig * env * 0.20 + pluck * 0.18))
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
            "-af", "lowpass=f=1850,aresample=48000,loudnorm=I=-19:TP=-2.0:LRA=9",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    pad_wav.unlink(missing_ok=True)
    return out_wav


def assemble_reel(
    beat_clips: list[Path],
    beat_durs: list[float],
    beat_wavs: list[Path],
    out_mp4: Path,
    with_voice: bool,
) -> Path:
    work = out_mp4.parent / f"_tmp_{out_mp4.stem}"
    work.mkdir(parents=True, exist_ok=True)
    n = len(beat_clips)
    total_d = sum(beat_durs)

    # Concat video segments with smooth emotional fade transitions
    seg_files: list[Path] = []
    for i, (clip, d) in enumerate(zip(beat_clips, beat_durs)):
        seg = work / f"seg_{i}.mp4"
        sh_png = SHAYARI_DIR / f"sh_{i+1}.png"
        fade_in_v = ",fade=t=in:st=0:d=0.45" if i == 0 else ",fade=t=in:st=0:d=0.22"
        fade_out_v = f",fade=t=out:st={max(0.0, d - 1.5):.3f}:d=1.5" if i == n - 1 else f",fade=t=out:st={max(0.0, d - 0.22):.3f}:d=0.22"
        if sh_png.exists():
            fc = (
                f"[0:v]format=yuv420p{fade_in_v}{fade_out_v}[vb];"
                f"[1:v]format=rgba,fade=t=in:st=0.25:d=0.50:alpha=1,fade=t=out:st={max(0.5, d-0.75):.3f}:d=0.55:alpha=1[sh];"
                f"[vb][sh]overlay=0:0:format=auto,format=yuv420p[vout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(clip), "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{d:.3f}", "-i", str(sh_png),
                    "-filter_complex", fc, "-map", "[vout]", "-t", f"{d:.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                    str(seg),
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(clip),
                    "-vf", f"format=yuv420p{fade_in_v}{fade_out_v}", "-t", f"{d:.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                    str(seg),
                ],
                check=True,
            )
        seg_files.append(seg)

    v_list = work / "v_list.txt"
    v_list.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n", encoding="utf-8")
    cat_v = work / "cat_v.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(cat_v)], check=True)

    bed_wav = work / "sad_bed.wav"
    synthesize_sad_bed(bed_wav, total_sec=total_d + 0.3)

    if with_voice:
        pad_wavs: list[Path] = []
        for i, (w, d) in enumerate(zip(beat_wavs, beat_durs)):
            pw = work / f"w_{i}.wav"
            wd = _probe_duration(w)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(w),
                    "-af", f"apad=pad_dur={max(0.0, d - wd):.3f}", "-t", f"{d:.3f}",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(pw),
                ],
                check=True,
            )
            pad_wavs.append(pw)
        a_list = work / "a_list.txt"
        a_list.write_text("\n".join(f"file '{p.resolve()}'" for p in pad_wavs) + "\n", encoding="utf-8")
        cat_a = work / "cat_a.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(cat_a)], check=True)

        fc_a = (
            "[1:a]aresample=48000,loudnorm=I=-14:TP=-1.5:LRA=11[voice];"
            f"[2:a]aresample=48000,volume=0.22,afade=t=in:st=0:d=0.6,afade=t=out:st={max(0.0, total_d-1.8):.3f}:d=1.8[bgm];"
            "[voice][bgm]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(cat_v), "-i", str(cat_a), "-i", str(bed_wav),
                "-filter_complex", fc_a, "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", "-shortest", str(out_mp4),
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(cat_v), "-i", str(bed_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", "-shortest", str(out_mp4),
            ],
            check=True,
        )
    shutil.rmtree(work, ignore_errors=True)
    print(f"[assemble] READY -> {out_mp4.name} ({_probe_duration(out_mp4):.2f}s, {out_mp4.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    return out_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Emotional animated v2 Sun Mere Humsafar (Sad) Instagram Reel")
    parser.add_argument("--skip-upload", action="store_true", default=True)
    args = parser.parse_args()

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agnes_keys = load_agnes_keys()
    if not agnes_keys:
        raise RuntimeError("AGNES_API_KEY is required for pixel-locked 2D emotional animation.")

    for cid in ("boy", "girl"):
        rp = REFS_DIR / f"{cid}.png"
        if rp.exists() and rp.stat().st_size > 15_000:
            continue
        p = f"Character design reference portrait of {CHARACTERS[cid]}. {REF_POSES[cid]}."
        if not generate_image_agnes(p, rp, agnes_keys):
            raise RuntimeError(f"Failed to generate reference {cid}.png")

    beat_wavs: list[Path] = []
    beat_durs: list[float] = []
    voiced_clips: list[Path] = []
    song_clips: list[Path] = []
    stats: list[str] = []

    for idx, beat in enumerate(BEATS):
        bid = beat["id"]
        # 1. Emotional trembling Hindi shayari WAV (Fenrir)
        wav = OUT_DIR / f"{bid}.wav"
        if not (wav.exists() and wav.stat().st_size > 1000):
            synthesize_shayari_voice(beat, wav)
        wd = max(3.6, _probe_duration(wav))
        # Natural emotional breathing pause after each couplet
        dur_v = wd + (0.9 if idx == len(BEATS) - 1 else 0.45)
        beat_wavs.append(wav)
        beat_durs.append(dur_v)

        # 2. Emotion-first keyframe (eye contact, bowed slump, REAL crying tears!)
        base_png = OUT_DIR / f"{bid}.png"
        if not (base_png.exists() and base_png.stat().st_size > 15_000):
            ref_files = [REFS_DIR / f"{c}.png" for c in beat["chars"]]
            lock_txt = " | ".join(CHARACTERS[c] for c in beat["chars"])
            full = (
                f"LOCKED CHARACTERS (MATCH FACES/HAIRSTYLES/OUTFITS FROM {[r.name for r in ref_files]}): {lock_txt}. "
                f"SCENE: {beat['prompt']}"
            )
            if not generate_image_agnes(full, base_png, agnes_keys, ref_images=ref_files):
                raise RuntimeError(f"Failed to generate keyframe {bid}.png")

        # 3. Pixel-locked BLINK / EYES-CLOSED / TEAR frame
        blink_png = OUT_DIR / f"{bid}_blink.png"
        has_blink = blink_png.exists() and blink_png.stat().st_size > 15_000
        if not has_blink:
            has_blink = generate_locked_edit(base_png, beat["blink_edit"], blink_png, agnes_keys, f"{bid}:blink")

        # 4. Pixel-locked MOUTH-OPEN speaking frame (B3, B4, B5)
        mouth_png = OUT_DIR / f"{bid}_mouth.png"
        has_mouth = False
        if beat.get("lip_sync") and beat.get("mouth_edit"):
            has_mouth = mouth_png.exists() and mouth_png.stat().st_size > 15_000
            if not has_mouth:
                has_mouth = generate_locked_edit(base_png, beat["mouth_edit"], mouth_png, agnes_keys, f"{bid}:mouth")

        # 5. Render BOTH animated clips: voiced (with lip-sync!) & song-ready (blink/cry/breath, mouth closed!)
        v_clip = OUT_DIR / f"{bid}_voiced.mp4"
        s_clip = OUT_DIR / f"{bid}_song.mp4"
        st_v = render_animated_beat_clip(
            base_png,
            blink_png if has_blink else None,
            mouth_png if has_mouth else None,
            wav,
            beat,
            dur_v,
            v_clip,
            use_lipsync=has_mouth,
        )
        render_animated_beat_clip(
            base_png,
            blink_png if has_blink else None,
            None,
            None,
            beat,
            5.0,
            s_clip,
            use_lipsync=False,
        )
        voiced_clips.append(v_clip)
        song_clips.append(s_clip)
        stats.append(f"{bid}:{st_v}")

    print(f"[humsafar-v2] Animation stats: {stats}", flush=True)
    assemble_reel(voiced_clips, beat_durs, beat_wavs, OUT_DIR / "humsafar_sad_voiced_30s.mp4", with_voice=True)
    assemble_reel(song_clips, [5.0] * len(BEATS), beat_wavs, OUT_DIR / "humsafar_sad_song_ready_30s.mp4", with_voice=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
