#!/usr/bin/env python3
"""
Standalone daily Instagram-ONLY Sad Song 2D Anime Reel generator for @krite_lab.
STRICT ISOLATION: Reads/writes ONLY series/krite_sad_reels/. Zero YouTube upload.
- Clean-air lock: ZERO rain, ZERO umbrellas, ZERO floating dots/dust/petals/fireflies.
- True 2D emotion & animation: eye contact, bowed slump, REAL anime tears, pixel-locked
  blink/cry/head-bow frames + 24fps RMS kuchi-paku lip-sync on speaking beats.
- Subtle classy '@krite_lab' watermark pill inside every frame (top-left safe zone).
- Renders 6 fading original Hindi shayari overlays dynamically (zero clunky boxes).
- Outputs TWO ready-for-Instagram MP4s per song:
  1. krite_<slug>_song_ready_30s.mp4  (exact 30.00s, NO voiceover — attach song on IG!)
  2. krite_<slug>_voiced_30s.mp4      (blink/cry/lip-sync + trembling Fenrir Hindi shayari voice)
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SERIES_DIR = Path(__file__).resolve().parent
PLAN_FILE = SERIES_DIR / "songs_plan.json"
STATE_FILE = SERIES_DIR / "state_krite_sad.json"
PERMANENT_REFS_DIR = SERIES_DIR / "assets" / "references"
OUT_DIR = SERIES_DIR / "outputs"

PAGE_HANDLE = "@krite_lab"
OUT_W, OUT_H, OUT_FPS = 1080, 1920, 24
REF_W, REF_H = 768, 1024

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
    "stiff passport pose, staring blankly at camera, emotionless face, rain, umbrella, wet road, droplets, "
    "floating particles, floating dots, dust motes, petals, fireflies, glowing orbs, sparkles, confetti, "
    "white crown doodle, floating heart doodle, cartoon doodles, "
    "3d, 3d render, pixar, disney, cgi, blender, unreal engine, octane render, glossy plastic skin, "
    "photorealistic, realistic photo, semi-realistic, changed outfits, mismatched faces, duplicate character, "
    "twin, extra person, extra silhouette, extra fingers, text, watermark, captions, logo"
)


def load_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_agnes_keys() -> list[str]:
    keys: list[str] = []
    for name in ("AGNES_API_KEY", "AGNES_API_KEY_2", "AGNES_API_KEY_3"):
        v = os.environ.get(name, "").strip()
        if v and v not in keys:
            keys.append(v)
    return keys


def load_gemini_keys() -> list[str]:
    keys: list[str] = []
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        v = os.environ.get(name, "").strip()
        if v and v not in keys:
            keys.append(v)
    return keys


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src = img.convert("RGB")
    sw, sh = src.size
    scale = max(target_w / sw, target_h / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    left, top = max(0, (nw - target_w) // 2), max(0, (nh - target_h) // 2)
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
# 1. @krite_lab Watermark Pill + Fading Hindi Shayari Overlays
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


def _find_latin_bold_font() -> str:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ):
        if Path(p).exists():
            return p
    return ""


def render_watermark_png(out_png: Path, handle: str = PAGE_HANDLE) -> Path:
    """Classy translucent '@krite_lab' pill inside top-left safe zone (survives IG Reels UI crop)."""
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    lat_path = _find_latin_bold_font()
    font = ImageFont.truetype(lat_path, 30) if lat_path else ImageFont.load_default()
    hb = draw.textbbox((0, 0), handle, font=font)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    px0, py0 = 48, 86
    pw, ph = hw + 62, max(52, hh + 24)
    draw.rounded_rectangle(
        (px0, py0, px0 + pw, py0 + ph),
        radius=ph // 2,
        fill=(10, 14, 24, 150),
        outline=(253, 224, 160, 170),
        width=2,
    )
    draw.ellipse((px0 + 18, py0 + ph // 2 - 6, px0 + 30, py0 + ph // 2 + 6), fill=(253, 214, 138, 225))
    tx = px0 + 40
    ty = py0 + (ph - hh) // 2 - hb[1]
    draw.text((tx + 1, ty + 1), handle, font=font, fill=(0, 0, 0, 190))
    draw.text((tx, ty), handle, font=font, fill=(255, 255, 255, 238))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG")
    return out_png


def render_shayari_png(l1: str, l2: str, is_warm: bool, out_png: Path) -> Path:
    """Delicate bottom-gradient fading Hindi shayari overlay (NO clunky boxes)."""
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    hi_path = _find_hindi_font()
    font = ImageFont.truetype(hi_path, 46) if hi_path else ImageFont.load_default()

    for y in range(1380, 1750):
        dist = abs(y - 1565) / 185.0
        a = int(max(0.0, 1.0 - dist * dist) * 142)
        draw.line([(0, y), (OUT_W, y)], fill=(8, 12, 22, a))

    accent = (253, 214, 138, 220) if is_warm else (196, 216, 245, 215)
    draw.line([(OUT_W // 2 - 70, 1468), (OUT_W // 2 + 70, 1468)], fill=accent, width=3)

    b1, b2 = draw.textbbox((0, 0), l1, font=font), draw.textbbox((0, 0), l2, font=font)
    x1, x2 = (OUT_W - (b1[2] - b1[0])) // 2, (OUT_W - (b2[2] - b2[0])) // 2
    col2 = (255, 232, 186, 252) if is_warm else (226, 236, 252, 252)
    for tx, ty, txt, col in ((x1, 1495, l1, (255, 255, 255, 252)), (x2, 1568, l2, col2)):
        draw.text((tx + 2, ty + 3), txt, font=font, fill=(0, 0, 0, 225))
        draw.text((tx - 1, ty), txt, font=font, fill=(0, 0, 0, 160))
        draw.text((tx, ty), txt, font=font, fill=col)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG")
    return out_png


# ---------------------------------------------------------------------------
# 2. Agnes Image Gen + Pixel-Locked Multi-Frame Animation Edits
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
    payloads.append({"model": AGNES_IMAGE_MODEL, "prompt": full_prompt, "size": f"{REF_W}x{REF_H}", "n": 1})

    for payload in payloads:
        tag = f"i2i:{len(uris)}ref" if "extra_body" in payload else "t2i"
        for idx, key in enumerate(keys):
            for retry in range(2):
                try:
                    r = requests.post(url, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, json=payload, timeout=(20, 140))
                    if r.status_code == 200:
                        items = r.json().get("data") or []
                        if items:
                            img_url = str(items[0].get("url") or "").strip()
                            b64 = str(items[0].get("b64_json") or "").strip()
                            raw = requests.get(img_url, timeout=(20, 90)).content if img_url.startswith(("http://", "https://")) else (base64.b64decode(b64) if b64 else b"")
                            if len(raw) > 12_000:
                                out_path.parent.mkdir(parents=True, exist_ok=True)
                                _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(out_path, "PNG")
                                print(f"[image] Agnes ({tag}, key#{idx+1}) -> {out_path.name}", flush=True)
                                return True
                    print(f"[image] Agnes ({tag}) key#{idx+1} HTTP {r.status_code}: {r.text[:160]}", flush=True)
                    if r.status_code in (429, 503) and retry == 0:
                        time.sleep(5)
                        continue
                    break
                except Exception as exc:
                    print(f"[image] Agnes ({tag}) key#{idx+1} err: {str(exc)[:140]}", flush=True)
                    break
    return False


def _composite_pixel_locked_edit(base_png: Path, raw_edit_png: Path, out_png: Path, min_pct: float = 0.03, max_pct: float = 38.0) -> tuple[bool, float]:
    base = Image.open(base_png).convert("RGB").resize((REF_W, REF_H), Image.Resampling.LANCZOS)
    edited = Image.open(raw_edit_png).convert("RGB").resize((REF_W, REF_H), Image.Resampling.LANCZOS)
    mask_bin = ImageChops.difference(base, edited).convert("L").point(lambda p: 255 if p >= 24 else 0)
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
                r = requests.post(url, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, json=payload, timeout=(20, 140))
                if r.status_code == 200:
                    items = r.json().get("data") or []
                    if items:
                        img_url = str(items[0].get("url") or "").strip()
                        b64 = str(items[0].get("b64_json") or "").strip()
                        raw = requests.get(img_url, timeout=(20, 90)).content if img_url.startswith(("http://", "https://")) else (base64.b64decode(b64) if b64 else b"")
                        if len(raw) > 12_000:
                            _fit_cover(Image.open(io.BytesIO(raw)), REF_W, REF_H).save(raw_tmp, "PNG")
                            ok, pct = _composite_pixel_locked_edit(base_png, raw_tmp, out_png)
                            raw_tmp.unlink(missing_ok=True)
                            if ok:
                                print(f"[anim-edit] {label} OK ({pct:.2f}% delta) -> {out_png.name}", flush=True)
                                return True
                            print(f"[anim-edit] {label} rejected ({pct:.2f}% delta) try#{attempt+1}; retrying...", flush=True)
                            break
                if r.status_code in (429, 503):
                    time.sleep(4)
            except Exception as exc:
                print(f"[anim-edit] {label} err: {str(exc)[:140]}", flush=True)
        raw_tmp.unlink(missing_ok=True)
    return False


# ---------------------------------------------------------------------------
# 3. Trembling Sad Hindi Shayari Voiceover (3-key Gemini TTS rotation)
# ---------------------------------------------------------------------------
def synthesize_shayari_voice(beat: dict[str, Any], out_wav: Path) -> Path:
    keys = load_gemini_keys()
    if not keys:
        raise RuntimeError("GEMINI_API_KEY missing for emotional shayari voiceover.")
    from google import genai

    text, style, voice = beat["voice_line"], beat["voice_style"], "Fenrir"
    last_err: Exception | None = None
    for k_idx, api_key in enumerate(keys):
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 90_000})
        for model_name in TTS_MODELS:
            attempts = [28.0, 28.0] if "3.8" in model_name else [45.0]
            for a_idx, t_sec in enumerate(attempts):
                try:
                    use_t = _strip_cue_tags(text).replace("…", ", ").strip() if a_idx > 0 else text
                    use_s = re.sub(r"\bwhisper\b", "soft quiet emotional speaking voice", style, flags=re.IGNORECASE) if a_idx > 0 else style
                    if "3.8" in model_name:
                        resp = _call_with_timeout(
                            lambda m=model_name, ut=use_t, us=use_s: client.interactions.create(
                                model=m,
                                input=[{"type": "user_input", "content": [{"type": "text", "text": ut, "annotations": [{"type": "speech_metadata", "style": us}]}]}],
                                response_format={"type": "audio"},
                                generation_config={"speech_config": [{"voice": voice}]},
                            ),
                            timeout_sec=t_sec,
                        )
                        raw = _extract_audio_bytes_from_interaction(resp)
                        if raw:
                            out_wav.parent.mkdir(parents=True, exist_ok=True)
                            out_wav.write_bytes(_ensure_wav_24k_mono(raw))
                            print(f"[tts] {beat['id']} ({model_name}, key#{k_idx+1}) -> {_probe_duration(out_wav):.2f}s", flush=True)
                            return out_wav
                    else:
                        prompt = f"Speak ONLY this heartfelt sad Hindi shayari line with deep aching emotion ({use_s}):\n\n{use_t}"
                        resp = _call_with_timeout(
                            lambda m=model_name, pr=prompt: client.models.generate_content(
                                model=m,
                                contents=pr,
                                config={"response_modalities": ["AUDIO"], "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": voice}}}},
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
                    print(f"[tts] {model_name} key#{k_idx+1} try#{a_idx+1} skipped: {str(exc)[:140]}", flush=True)
                    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                        break
                    time.sleep(1.5)
    raise RuntimeError(f"All Gemini TTS failed for {beat['id']}: {last_err}")


# ---------------------------------------------------------------------------
# 4. 24fps Blink + Cry + Kuchi-Paku Animation + @krite_lab Watermark Assembly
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
    flags, state, hold = [], False, 0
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
    idx: int,
    dur: float,
    out_mp4: Path,
    use_lipsync: bool,
) -> str:
    frames = max(48, int(round(dur * OUT_FPS)))
    lip_flags = _wav_mouth_open_flags(wav_path, frames) if (use_lipsync and mouth_png and mouth_png.exists() and wav_path and wav_path.exists()) else [False] * frames
    blink_mask = [False] * frames
    if blink_png and blink_png.exists():
        if idx in (2, 3, 4):
            intervals = [(0.9, 1.18), (dur * 0.56, dur * 0.80)]
        elif idx == 5:
            intervals = [(dur * 0.45, dur * 0.98)]
        else:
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

    lines, bf, mf = [], 0, 0
    for f in range(frames):
        if blink_mask[f]:
            chosen, bf = blink_abs, bf + 1
        elif lip_flags[f]:
            chosen, mf = mouth_abs, mf + 1
        else:
            chosen = base_abs
        lines.append(f"file '{chosen}'\nduration {fd:.6f}")
    lines.append(f"file '{base_abs}'")
    seq_txt = seq_dir / "seq.txt"
    seq_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_seq = seq_dir / "raw.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(seq_txt), "-vf", f"scale={REF_W}:{REF_H},fps={OUT_FPS},format=yuv420p", "-frames:v", str(frames), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS), str(raw_seq)],
        check=True,
    )

    up_w, up_h, pw, ph = OUT_W * 2, OUT_H * 2, int(OUT_W * 1.22), int(OUT_H * 1.22)
    cam = beat["cam"]
    if cam in ("slow_push", "tear_ecu"):
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.02+{0.14 if cam == 'tear_ecu' else 0.11}*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.41-ih/zoom*0.41':d=1:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"
    elif cam == "gentle_drift":
        cam_vf = f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})*(0.24+0.52*(0.5-0.5*cos(PI*t/{dur:.3f})))':y='(ih-{OUT_H})*(0.42+0.03*sin(t*1.1))'"
    elif cam == "emotional_tiltup":
        cam_vf = f"scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,crop={OUT_W}:{OUT_H}:x='(iw-{OUT_W})/2':y='(ih-{OUT_H})*(0.82-0.62*(0.5-0.5*cos(PI*t/{dur:.3f})))'"
    else:
        cam_vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},zoompan=z='1.15-0.13*(0.5-0.5*cos(PI*on/{frames}))':x='iw/2-iw/zoom/2':y='ih*0.48-ih/zoom*0.48':d=1:s={OUT_W}x{OUT_H}:fps={OUT_FPS},setsar=1"

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_seq), "-vf", f"{cam_vf},{_palette_grade(beat['palette'])},format=yuv420p", "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS), str(out_mp4)],
        check=True,
    )
    shutil.rmtree(seq_dir, ignore_errors=True)
    return f"blink={100*bf/frames:.0f}%,lip={100*mf/frames:.0f}%"


def synthesize_sad_bed(out_wav: Path, total_sec: float, bed_mood: str = "slow_piano") -> Path:
    sr, n = 48000, int(48000 * total_sec)
    if bed_mood == "folk_drone":
        chords = [(146.83, 220.00, 293.66), (146.83, 174.61, 220.00), (130.81, 196.00, 261.63), (146.83, 220.00, 293.66), (116.54, 174.61, 233.08), (146.83, 220.00, 293.66)]
        lp_freq, pluck_decay, pluck_gain = 1450, 1.9, 0.20
    elif bed_mood == "deep_cello":
        chords = [(130.81, 155.56, 196.00), (103.83, 155.56, 207.65), (116.54, 146.83, 174.61), (98.00, 130.81, 196.00), (103.83, 155.56, 207.65), (130.81, 155.56, 196.00)]
        lp_freq, pluck_decay, pluck_gain = 1200, 1.6, 0.12
    elif bed_mood == "warm_acoustic":
        chords = [(196.00, 246.94, 293.66), (164.81, 196.00, 246.94), (130.81, 164.81, 196.00), (146.83, 185.00, 220.00), (164.81, 196.00, 246.94), (196.00, 246.94, 293.66)]
        lp_freq, pluck_decay, pluck_gain = 2200, 3.2, 0.22
    else:  # slow_piano
        chords = [(196.00, 233.08, 293.66), (155.56, 196.00, 233.08), (174.61, 220.00, 261.63), (146.83, 174.61, 220.00), (155.56, 196.00, 233.08), (196.00, 233.08, 293.66)]
        lp_freq, pluck_decay, pluck_gain = 1850, 2.8, 0.18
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
        sig = 0.38 * math.sin(2 * math.pi * f1 * t) + 0.28 * math.sin(2 * math.pi * f2 * t) + 0.20 * math.sin(2 * math.pi * f3 * t) + 0.14 * math.sin(2 * math.pi * (f1 * 0.5) * t)
        note_f = [f1 * 2, f2 * 2, f3 * 2, f2 * 2][min(3, int((lt / seg_s) * 4))]
        nt = lt - int((lt / seg_s) * 4) * (seg_s / 4.0)
        pluck = math.exp(-nt * pluck_decay) * 0.26 * math.sin(2 * math.pi * note_f * t)
        v = int(max(-0.85, min(0.85, sig * env * 0.20 + pluck * pluck_gain)) * 32767)
        buf.extend(struct.pack("<hh", v, v))
    with wave.open(str(pad_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(pad_wav), "-af", f"lowpass=f={lp_freq},aresample=48000,loudnorm=I=-19:TP=-2.0:LRA=9", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)], check=True)
    pad_wav.unlink(missing_ok=True)
    return out_wav


def assemble_reel(
    beat_clips: list[Path],
    beat_durs: list[float],
    beat_wavs: list[Path],
    shayari_pngs: list[Path],
    wm_png: Path,
    out_mp4: Path,
    with_voice: bool,
    bed_mood: str = "slow_piano",
) -> Path:
    work = out_mp4.parent / f"_tmp_{out_mp4.stem}"
    work.mkdir(parents=True, exist_ok=True)
    n, total_d = len(beat_clips), sum(beat_durs)

    seg_files: list[Path] = []
    for i, (clip, d, sh_png) in enumerate(zip(beat_clips, beat_durs, shayari_pngs)):
        seg = work / f"seg_{i}.mp4"
        fade_in_v = ",fade=t=in:st=0:d=0.45" if i == 0 else ",fade=t=in:st=0:d=0.22"
        fade_out_v = f",fade=t=out:st={max(0.0, d - 1.5):.3f}:d=1.5" if i == n - 1 else f",fade=t=out:st={max(0.0, d - 0.22):.3f}:d=0.22"
        fc = (
            f"[0:v]format=yuv420p{fade_in_v}{fade_out_v}[vb];"
            f"[1:v]format=rgba,fade=t=in:st=0.25:d=0.50:alpha=1,fade=t=out:st={max(0.5, d-0.75):.3f}:d=0.55:alpha=1[sh];"
            f"[vb][sh]overlay=0:0:format=auto[vw];"
            f"[vw][2:v]overlay=0:0:format=auto,format=yuv420p[vout]"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{d:.3f}", "-i", str(sh_png), "-loop", "1", "-framerate", str(OUT_FPS), "-t", f"{d:.3f}", "-i", str(wm_png), "-filter_complex", fc, "-map", "[vout]", "-t", f"{d:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS), str(seg)],
            check=True,
        )
        seg_files.append(seg)

    v_list = work / "v_list.txt"
    v_list.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n", encoding="utf-8")
    cat_v = work / "cat_v.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(cat_v)], check=True)

    bed_wav = work / "sad_bed.wav"
    synthesize_sad_bed(bed_wav, total_sec=total_d + 0.3, bed_mood=bed_mood)

    if with_voice:
        pad_wavs = []
        for i, (w, d) in enumerate(zip(beat_wavs, beat_durs)):
            pw = work / f"w_{i}.wav"
            wd = _probe_duration(w)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(w), "-af", f"apad=pad_dur={max(0.0, d - wd):.3f}", "-t", f"{d:.3f}", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(pw)], check=True)
            pad_wavs.append(pw)
        a_list = work / "a_list.txt"
        a_list.write_text("\n".join(f"file '{p.resolve()}'" for p in pad_wavs) + "\n", encoding="utf-8")
        cat_a = work / "cat_a.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(cat_a)], check=True)
        fc_a = f"[1:a]aresample=48000,loudnorm=I=-14:TP=-1.5:LRA=11[voice];[2:a]aresample=48000,volume=0.22,afade=t=in:st=0:d=0.6,afade=t=out:st={max(0.0, total_d-1.8):.3f}:d=1.8[bgm];[voice][bgm]amix=inputs=2:duration=first:normalize=0[aout]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(cat_v), "-i", str(cat_a), "-i", str(bed_wav), "-filter_complex", fc_a, "-map", "0:v:0", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", "-shortest", str(out_mp4)], check=True)
    else:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(cat_v), "-i", str(bed_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(OUT_FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", "-shortest", str(out_mp4)], check=True)

    shutil.rmtree(work, ignore_errors=True)
    print(f"[assemble] READY -> {out_mp4.name} ({_probe_duration(out_mp4):.2f}s, {out_mp4.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    return out_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily @krite_lab Instagram-only sad song 2D anime reels")
    parser.add_argument("--song-index", type=int, default=-1, help="Optional song index override (0-9)")
    parser.add_argument("--no-state", action="store_true")
    args = parser.parse_args()

    plan = load_json(PLAN_FILE)
    songs: list[dict[str, Any]] = plan["songs"]
    state = load_json(STATE_FILE, {"series_id": "krite_sad_reels", "page_handle": PAGE_HANDLE, "total_songs": len(songs), "last_completed_index": -1, "next_index": 0, "completed": []})

    idx = int(args.song_index) if args.song_index >= 0 else int(state.get("next_index", 0))
    idx = idx % len(songs)
    song = songs[idx]
    slug = song["slug"]
    song_durs = [float(x) for x in (song.get("beat_durs") or [5.0] * 6)]
    bed_mood = str(song.get("bed_mood") or "slow_piano")
    print(f"[krite_sad_reels] Day {idx+1}/{len(songs)}: {song['song_name']} — {song['artist']} | mood={bed_mood} | durs={song_durs} | page={PAGE_HANDLE}", flush=True)

    agnes_keys = load_agnes_keys()
    if not agnes_keys:
        raise RuntimeError("AGNES_API_KEY is required.")

    work_dir = OUT_DIR / f"{idx+1:02d}_{slug}"
    refs_dir = work_dir / "refs"
    work_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Permanent locked character refs (reuse user-approved couple across ALL upcoming songs)
    for cid in ("boy", "girl"):
        rp = refs_dir / f"{cid}.png"
        perm = PERMANENT_REFS_DIR / f"{cid}.png"
        if perm.exists() and perm.stat().st_size > 15_000:
            shutil.copy2(perm, rp)
            print(f"[refs] Locked permanent ref -> {perm.relative_to(SERIES_DIR)}", flush=True)
            continue
        if rp.exists() and rp.stat().st_size > 15_000:
            continue
        p = f"Character design reference portrait of {song[f'{cid}_lock']}. {song[f'{cid}_ref_pose']}."
        if not generate_image_agnes(p, rp, agnes_keys):
            raise RuntimeError(f"Failed generating {cid}.png for {slug}")

    # 2. Render @krite_lab watermark + 6 fading shayari overlays
    wm_png = render_watermark_png(work_dir / "wm_krite_lab.png", PAGE_HANDLE)
    shayari_pngs: list[Path] = []
    beat_wavs: list[Path] = []
    beat_durs: list[float] = []
    voiced_clips: list[Path] = []
    song_clips: list[Path] = []
    stats: list[str] = []

    for b_idx, beat in enumerate(song["beats"]):
        bid = beat["id"]
        sh_png = render_shayari_png(beat["shayari_l1"], beat["shayari_l2"], is_warm=(beat["palette"] == "warm_golden"), out_png=work_dir / f"sh_{b_idx+1}.png")
        shayari_pngs.append(sh_png)

        wav = work_dir / f"{bid}.wav"
        if not (wav.exists() and wav.stat().st_size > 1000):
            synthesize_shayari_voice(beat, wav)
        wd = max(3.6, _probe_duration(wav))
        dur_v = wd + (0.9 if b_idx == 5 else 0.45)
        dur_s = song_durs[b_idx] if b_idx < len(song_durs) else 5.0
        beat_wavs.append(wav)
        beat_durs.append(dur_v)

        base_png = work_dir / f"{bid}.png"
        if not (base_png.exists() and base_png.stat().st_size > 15_000):
            ref_files = [refs_dir / f"{c}.png" for c in beat["chars"]]
            lock_txt = " | ".join(song[f"{c}_lock"] for c in beat["chars"])
            full = (
                f"STRICT PERMANENT IDENTITY LOCK (copy EXACT faces, hairstyles, eyeglasses, stubble, wrist thread/watch, "
                f"and exact outfits from {[r.name for r in ref_files]} — do NOT change clothes, do NOT add doodles/crown/hearts): "
                f"{lock_txt}. SCENE: {beat['prompt']}"
            )
            if not generate_image_agnes(full, base_png, agnes_keys, ref_images=ref_files):
                raise RuntimeError(f"Failed keyframe {bid}.png")

        blink_png = work_dir / f"{bid}_blink.png"
        has_blink = (blink_png.exists() and blink_png.stat().st_size > 15_000) or generate_locked_edit(base_png, beat["blink_edit"], blink_png, agnes_keys, f"{bid}:blink")

        mouth_png = work_dir / f"{bid}_mouth.png"
        has_mouth = False
        if beat.get("lip_sync") and beat.get("mouth_edit"):
            has_mouth = (mouth_png.exists() and mouth_png.stat().st_size > 15_000) or generate_locked_edit(base_png, beat["mouth_edit"], mouth_png, agnes_keys, f"{bid}:mouth")

        v_clip = work_dir / f"{bid}_voiced.mp4"
        s_clip = work_dir / f"{bid}_song.mp4"
        st_v = render_animated_beat_clip(base_png, blink_png if has_blink else None, mouth_png if has_mouth else None, wav, beat, b_idx, dur_v, v_clip, use_lipsync=has_mouth)
        render_animated_beat_clip(base_png, blink_png if has_blink else None, None, None, beat, b_idx, dur_s, s_clip, use_lipsync=False)
        voiced_clips.append(v_clip)
        song_clips.append(s_clip)
        stats.append(f"{bid}:{st_v}")

    print(f"[krite_sad_reels] Animation stats: {stats}", flush=True)
    song_mp4 = OUT_DIR / f"krite_{idx+1:02d}_{slug}_song_ready_30s.mp4"
    voiced_mp4 = OUT_DIR / f"krite_{idx+1:02d}_{slug}_voiced_30s.mp4"
    assemble_reel(song_clips, song_durs, beat_wavs, shayari_pngs, wm_png, song_mp4, with_voice=False, bed_mood=bed_mood)
    assemble_reel(voiced_clips, beat_durs, beat_wavs, shayari_pngs, wm_png, voiced_mp4, with_voice=True, bed_mood=bed_mood)

    # Write Instagram posting guide with exact beat-by-beat cue timings
    cum = 0.0
    beat_lines = []
    for b_idx, (beat, d) in enumerate(zip(song["beats"], song_durs)):
        beat_lines.append(f"  {cum:04.1f}s–{cum+d:04.1f}s: {beat['title']} | {beat['shayari_l1']} / {beat['shayari_l2']}")
        cum += d
    guide = (
        f"SONG: {song['song_name']} — {song['artist']}\n"
        f"IG SEARCH: {song['ig_search']}\n"
        f"SYNC CUE: {song['ig_start_hint']}\n"
        f"MOOD: {bed_mood} | PAGE: {PAGE_HANDLE}\n"
        f"THEME: {song['theme_title']}\n\n"
        f"BEAT TIMELINE (30.00s):\n" + "\n".join(beat_lines) + "\n\n"
        f"INSTAGRAM CAPTION:\n{song['ig_caption']}\n"
    )
    (OUT_DIR / "instagram_post_guide.txt").write_text(guide, encoding="utf-8")
    print("=== INSTAGRAM POST GUIDE ===\n" + guide, flush=True)

    if not args.no_state:
        state["last_completed_index"] = idx
        state["next_index"] = (idx + 1) % len(songs)
        comp = list(state.get("completed") or [])
        comp.append({"index": idx, "slug": slug, "song_name": song["song_name"], "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        state["completed"] = comp
        save_json(STATE_FILE, state)
        print(f"[state] Updated -> last_completed_index={state['last_completed_index']}, next_index={state['next_index']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
