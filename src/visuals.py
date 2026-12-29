"""Generate 3D Pixar-style vertical 9:16 images using real 2026 free-tier providers with resilient fallbacks.

Provider priority (first configured & working wins):
1. Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell) — generous ongoing daily free tier
2. Pollinations authenticated API (gen.pollinations.ai) — via POLLINATIONS_API_KEY
3. HuggingFace Inference API (FLUX.1-schnell / SDXL) — via HF_TOKEN
4. Pollinations legacy anonymous URL (rate-limited; skips immediately on HTTP 402)
5. Procedural cinematic 3D-graded backdrop (guaranteed never to crash)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; youtube-auto-shorts/1.0)"
}
CHARACTERS_PATH = Path(__file__).resolve().parent.parent / "characters.json"
MOTION_LOCK_PREFIX = (
    "Keep all characters' exact faces, hairstyles, and clothing strictly identical "
    "to the starting image. Do not morph or change any character."
)
_POLLINATIONS_LEGACY_BLOCKED = False
_CLOUDFLARE_AUTH_FAILED = False


def load_characters() -> dict[str, Any]:
    """Load single source of truth character registry from characters.json."""
    if CHARACTERS_PATH.exists():
        return json.loads(CHARACTERS_PATH.read_text(encoding="utf-8"))
    return {"art_style": "", "characters": {}, "motion_rules": {"prefix": MOTION_LOCK_PREFIX, "clip_max_seconds": 5.0}}


def detect_scene_characters(prompt: str, narration: str, registry: dict[str, Any]) -> list[str]:
    """Return ordered list of recurring character IDs appearing in a scene."""
    import re

    # Strip possessive prop references (e.g. "his late father's thin silver wristwatch")
    # so Rohan's watch never falsely injects Papa into solo scenes.
    cleaned_prompt = re.sub(r"\b(?:his\s+)?(?:late\s+)?father's\s+(?:\w+\s+){0,3}(?:watch|wristwatch|shirt|photo|glasses)\b", "", prompt, flags=re.IGNORECASE)
    cleaned_narration = re.sub(r"(?:पापा|पिता|पिताजी)\s+की\s+(?:पुरानी\s+|दी\s+हुई\s+)?(?:घड़ी|याद|निशानी)", "", narration)
    haystack = f"{cleaned_prompt} {cleaned_narration}".lower()
    # Check primary prompt mentions separately so characters named only as props/memories aren't forced in
    found: list[str] = []
    for cid, info in (registry.get("characters") or {}).items():
        if cid == "narrator":
            continue
        aliases = [str(a).lower() for a in (info.get("aliases") or []) if str(a).strip()]
        matched = False
        for alias in aliases:
            if alias.isascii():
                if re.search(rf"\b{re.escape(alias)}\b", haystack):
                    matched = True
                    break
            elif alias in haystack:
                matched = True
                break
        if matched:
            found.append(cid)
    return found


def build_keyframe_prompt(
    scene_prompt: str,
    narration: str = "",
    registry: dict[str, Any] | None = None,
    width: int = 720,
    height: int = 1280,
) -> str:
    """Compose a consistent Keyframe image prompt using locked characters.json visual descriptions."""
    reg = registry if registry is not None else load_characters()
    art_style = str(reg.get("art_style") or "").strip()
    aspect = "vertical 9:16 portrait composition" if height >= width else "horizontal 16:9 widescreen composition"

    matched_ids = detect_scene_characters(scene_prompt, narration, reg)
    locked_blocks: list[str] = []
    low_prompt = scene_prompt.lower()
    for cid in matched_ids:
        desc = str((reg.get("characters") or {}).get(cid, {}).get("visual_description") or "").strip()
        # Prepend locked description only when not already spelled out verbatim
        if desc and desc[:36].lower() not in low_prompt:
            locked_blocks.append(desc)

    parts = []
    if locked_blocks:
        parts.append("LOCKED CHARACTERS: " + "; ".join(locked_blocks))
    parts.append(scene_prompt.strip())
    if aspect not in low_prompt:
        parts.append(aspect)
    if art_style and "pixar" not in low_prompt:
        parts.append(art_style)
    if "no text" not in low_prompt:
        parts.append("no text, no watermark, no subtitles")
    return ". ".join(p.rstrip(". ") for p in parts if p)


_CAMERA_ANGLE_DIRECTIVES = [
    (
        "wide_establishing",
        "CAMERA ANGLE: wide establishing cinematic shot showing the full environment and mood, "
        "natural rule-of-thirds framing, rich atmospheric depth",
    ),
    (
        "closeup_3quarter",
        "CAMERA ANGLE: tight emotional close-up portrait from a 3/4 side angle, shallow depth of field, "
        "sharp focus on expressive eyes and genuine emotion. Keep every character's exact face, hairstyle, "
        "clothing, and lighting strictly identical",
    ),
    (
        "low_ots",
        "CAMERA ANGLE: dramatic low-angle over-the-shoulder cinematic shot looking slightly upward, "
        "soft volumetric rim lighting and dreamy background bokeh. Keep every character's exact face, "
        "hairstyle, clothing, and setting strictly identical",
    ),
    (
        "high_vulnerable",
        "CAMERA ANGLE: emotional slightly high-angle medium shot capturing vulnerability and surroundings, "
        "soft cinematic shadows. Keep every character's exact face, hairstyle, clothing, and lighting strictly identical",
    ),
    (
        "side_profile",
        "CAMERA ANGLE: intimate side-profile shot with glowing rim light outlining the face and shoulders, "
        "deep emotional film atmosphere. Keep every character's exact face, hairstyle, clothing, and setting strictly identical",
    ),
    (
        "detail_medium",
        "CAMERA ANGLE: expressive medium-close framing highlighting hands, posture, and subtle eye contact "
        "with warm/cool color contrast. Keep every character's exact face, hairstyle, clothing, and lighting strictly identical",
    ),
]


def build_angle_keyframe_prompts(
    base_keyframe_prompt: str,
    scene_duration: float,
    scene_index: int = 0,
    min_photos: int = 2,
    max_photos: int = 3,
    target_shot_sec: float = 4.0,
) -> list[tuple[str, str]]:
    """Return list of (angle_tag, prompt) pairs so long scenes cut across multiple consistent 3D angles."""
    wanted = max(min_photos, min(max_photos, int(round(scene_duration / max(2.2, target_shot_sec)))))
    # Keep shot count proportional to scene length (e.g. <=4.8s -> 1, 5-8.5s -> 2, >8.5s -> 3)
    if scene_duration <= 4.8:
        wanted = 1
    elif scene_duration <= 8.8:
        wanted = max(1, min(max_photos, max(min_photos, 2)))
    else:
        wanted = max(1, min(max_photos, max(min_photos, 3)))

    results: list[tuple[str, str]] = [("base_shot", base_keyframe_prompt)]
    if wanted <= 1:
        return results

    # Pick distinct non-repeating camera angles rotated by scene_index
    secondary_pool = _CAMERA_ANGLE_DIRECTIVES[1:]
    start_off = scene_index % len(secondary_pool)
    for k in range(wanted - 1):
        tag, directive = secondary_pool[(start_off + k * 2) % len(secondary_pool)]
        results.append((tag, f"{base_keyframe_prompt}. {directive}"))
    return results


def build_motion_prompt(action_prompt: str, duration_sec: float = 5.0, registry: dict[str, Any] | None = None) -> tuple[str, float]:
    """Build an anti-morphing Image-to-Video prompt capped to 4-5s with a subtle single action."""
    reg = registry if registry is not None else load_characters()
    rules = reg.get("motion_rules") or {}
    prefix = str(rules.get("prefix") or MOTION_LOCK_PREFIX).strip()
    min_s = float(rules.get("clip_min_seconds", 4.0))
    max_s = float(rules.get("clip_max_seconds", 5.0))
    clamped_dur = max(min_s, min(max_s, float(duration_sec)))

    action = action_prompt.strip().rstrip(".")
    prompt = f"{prefix} {clamped_dur:.0f}-second subtle single-action shot: {action}."
    return prompt, clamped_dur


def find_character_reference_image(character_ids: list[str], refs_dir: Path | None = None) -> Path | None:
    """Locate optional saved character reference image for img2img/i2v consistency."""
    base = refs_dir or (Path(__file__).resolve().parent.parent / "keyframes" / "refs")
    for cid in character_ids:
        for ext in (".png", ".jpg", ".jpeg"):
            p = base / f"{cid}{ext}"
            if p.exists() and p.stat().st_size > 10_000:
                return p
    return None


def _fit_vertical(img: Image.Image, width: int = 1080, height: int = 1920) -> Image.Image:
    img = img.convert("RGB")
    src_w, src_h = img.size
    target_ratio = width / height
    src_ratio = src_w / max(src_h, 1)
    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    else:
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _download_agnes_image(prompt: str, out_path: Path, width: int, height: int, seed: int) -> bool:
    """Generate a vertical 3D Pixar keyframe using Agnes AI's free agnes-image-2.5-flash model."""
    api_key = os.getenv("AGNES_API_KEY", "").strip()
    if not api_key:
        return False
    domain = os.getenv("AGNES_DOMAIN", "com").strip().lower()
    root_map = {
        "com": "https://apihub.agnes-ai.com",
        "cn": "https://api.agnes-ai.cn",
        "cn_bak": "https://apihub.agnes-ai.cn",
    }
    base_override = os.getenv("AGNES_BASE_URL", "").strip().rstrip("/")
    if base_override:
        root = base_override[:-3] if base_override.endswith("/v1") else base_override
    else:
        root = root_map.get(domain, root_map["com"])
    model = os.getenv("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash").strip() or "agnes-image-2.5-flash"

    scale = min(1.0, 1280 / max(width, height, 1))
    up_w = max(64, int(round(width * scale / 32)) * 32)
    up_h = max(64, int(round(height * scale / 32)) * 32)
    size_str = f"{up_w}x{up_h}"

    payload = {
        "model": model,
        "prompt": prompt.strip()[:1200],
        "n": 1,
        "size": size_str,
        "extra_body": {"response_format": "url"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(1, 3):
        try:
            resp = requests.post(f"{root}/v1/images/generations", headers=headers, json=payload, timeout=(20, 120))
            if resp.status_code in {401, 403}:
                print(f"[visuals] Agnes Image auth HTTP {resp.status_code}; skipping.")
                return False
            if resp.status_code == 200:
                items = (resp.json() or {}).get("data") or []
                if items:
                    img_url = str(items[0].get("url") or "").strip()
                    b64 = str(items[0].get("b64_json") or "").strip()
                    if img_url.startswith(("http://", "https://")):
                        dl = requests.get(img_url, timeout=(20, 90))
                        if dl.status_code == 200 and len(dl.content) > 12_000:
                            img = Image.open(io.BytesIO(dl.content))
                            _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
                            # Cache hosted URL so AgnesVideoClient can reuse it without re-uploading
                            try:
                                cache_path = out_path.with_name(f"{out_path.name}.agnes.url.json")
                                cache_path.write_text(
                                    json.dumps({"url": img_url, "ts": time.time(), "size": size_str}),
                                    encoding="utf-8",
                                )
                            except Exception:
                                pass
                            print(f"[visuals] Agnes Image OK ({size_str}): {out_path.name}")
                            return True
                    elif b64:
                        img = Image.open(io.BytesIO(base64.b64decode(b64)))
                        _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
                        print(f"[visuals] Agnes Image b64 OK ({size_str}): {out_path.name}")
                        return True
            print(f"[visuals] Agnes Image HTTP {resp.status_code}: {resp.text[:160]}")
        except Exception as exc:
            print(f"[visuals] Agnes Image attempt {attempt} failed: {exc}")
        time.sleep(3 * attempt)
    return False


def _download_cloudflare_ai(prompt: str, out_path: Path, width: int, height: int) -> bool:
    global _CLOUDFLARE_AUTH_FAILED
    if _CLOUDFLARE_AUTH_FAILED:
        return False
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    payload = {"prompt": prompt.strip()[:900], "steps": 6}
    for attempt in range(1, 3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code in {401, 403}:
                print(
                    f"[visuals] Cloudflare AI HTTP {resp.status_code} (check Account ID + Workers AI token permission); skipping rest of run."
                )
                _CLOUDFLARE_AUTH_FAILED = True
                return False
            if resp.status_code == 200:
                ctype = resp.headers.get("content-type", "")
                if "application/json" in ctype:
                    data = resp.json().get("result", {})
                    img_b64 = data.get("image")
                    if img_b64:
                        raw = base64.b64decode(img_b64)
                        img = Image.open(io.BytesIO(raw))
                        _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
                        return True
                elif len(resp.content) > 12_000:
                    img = Image.open(io.BytesIO(resp.content))
                    _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
                    return True
            print(f"[visuals] Cloudflare AI HTTP {resp.status_code}: {resp.text[:160]}")
        except Exception as exc:
            print(f"[visuals] Cloudflare AI attempt {attempt} failed: {exc}")
        time.sleep(2 * attempt)
    return False


def _download_pollinations_auth(prompt: str, out_path: Path, width: int, height: int, seed: int) -> bool:
    api_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    if not api_key:
        return False
    encoded = urllib.parse.quote(prompt.strip()[:480], safe="")
    url = f"https://gen.pollinations.ai/image/{encoded}?model=zimage&width=720&height=1280&seed={seed}&nologo=true"
    try:
        resp = requests.get(url, headers={"Authorization": f"Bearer {api_key}", **HEADERS}, timeout=60)
        if resp.status_code == 200 and len(resp.content) > 12_000:
            img = Image.open(io.BytesIO(resp.content))
            _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
            return True
        print(f"[visuals] Pollinations auth HTTP {resp.status_code}")
    except Exception as exc:
        print(f"[visuals] Pollinations auth error: {exc}")
    return False


def _download_huggingface(prompt: str, out_path: Path, width: int, height: int) -> bool:
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        return False
    models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
    ]
    for model in models:
        try:
            url = f"https://router.huggingface.co/hf-inference/models/{model}"
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={"inputs": prompt[:700], "parameters": {"width": 768, "height": 1344}},
                timeout=65,
            )
            if resp.status_code == 200 and len(resp.content) > 12_000:
                img = Image.open(io.BytesIO(resp.content))
                _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
                return True
            print(f"[visuals] HF {model} HTTP {resp.status_code}")
        except Exception as exc:
            print(f"[visuals] HF {model} error: {exc}")
    return False


def _download_pollinations_legacy(prompt: str, out_path: Path, width: int, height: int, seed: int) -> bool:
    global _POLLINATIONS_LEGACY_BLOCKED
    if _POLLINATIONS_LEGACY_BLOCKED:
        return False
    encoded = urllib.parse.quote(prompt.strip()[:420], safe="")
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=720&height=1280&seed={seed}&nologo=true"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=45)
        if resp.status_code == 402:
            print("[visuals] Pollinations legacy returned HTTP 402 (payment/rate-gate); skipping for rest of run.")
            _POLLINATIONS_LEGACY_BLOCKED = True
            return False
        if resp.status_code == 200 and len(resp.content) > 12_000:
            img = Image.open(io.BytesIO(resp.content))
            if img.width >= 256 and img.height >= 256:
                _fit_vertical(img, width, height).save(out_path, "JPEG", quality=93)
                return True
        print(f"[visuals] Pollinations legacy HTTP {resp.status_code}")
    except Exception as exc:
        print(f"[visuals] Pollinations legacy error: {exc}")
    return False


def _generate_atmospheric_fallback(prompt: str, out_path: Path, width: int, height: int, scene_index: int) -> None:
    """Create a rich cinematic 3D-graded backdrop if external image APIs are unavailable."""
    palettes = [
        ((14, 22, 48), (64, 42, 92), (255, 168, 76)),   # Deep dusk indigo + warm amber rim
        ((12, 34, 48), (38, 92, 118), (255, 214, 112)), # Moody teal + golden sunrise
        ((32, 16, 36), (112, 46, 68), (255, 196, 132)), # Dramatic twilight crimson + peach
        ((18, 28, 42), (48, 76, 128), (138, 212, 255)), # Midnight blue + electric rim
        ((28, 22, 16), (108, 68, 36), (255, 224, 146)), # Warm golden study lamp
    ]
    top_c, mid_c, glow_c = palettes[scene_index % len(palettes)]

    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    upper = np.clip(y * 1.45, 0.0, 1.0)
    lower = np.clip((y - 0.55) * 2.2, 0.0, 1.0)
    img_arr = np.zeros((height, width, 3), dtype=np.float32)
    for c in range(3):
        base = top_c[c] * (1.0 - upper) + mid_c[c] * upper
        img_arr[:, :, c] = base * (1.0 - lower * 0.55)

    gx = 0.5 + 0.18 * np.sin(scene_index * 1.7)
    gy = 0.38 + 0.08 * np.cos(scene_index * 1.3)
    dist2 = ((x - gx) ** 2) * 1.4 + ((y - gy) ** 2) * 2.2
    glow = np.exp(-dist2 * 5.2)
    for c in range(3):
        img_arr[:, :, c] += glow_c[c] * glow * 0.62

    base_img = Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8), "RGB")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    rng = np.random.default_rng(100 + scene_index * 13)
    for _ in range(18):
        cx = int(rng.uniform(0.05, 0.95) * width)
        cy = int(rng.uniform(0.08, 0.88) * height)
        r = int(rng.uniform(28, 120))
        alpha = int(rng.uniform(18, 52))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*glow_c, alpha))

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=22))
    composed = Image.alpha_composite(base_img.convert("RGBA"), overlay)

    city = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(city)
    horizon_y = int(height * 0.72)
    cdraw.rectangle((0, horizon_y, width, height), fill=(10, 12, 22, 215))
    bx = -20
    while bx < width + 20:
        bw = int(rng.integers(55, 130))
        bh = int(rng.integers(90, 320))
        cdraw.rectangle((bx, horizon_y - bh, bx + bw, horizon_y + 10), fill=(14, 16, 28, 235))
        for wy in range(horizon_y - bh + 20, horizon_y - 18, 32):
            for wx in range(bx + 12, bx + bw - 14, 22):
                if rng.random() > 0.68:
                    cdraw.rectangle((wx, wy, wx + 8, wy + 12), fill=(255, 220, 145, 115))
        bx += bw + int(rng.integers(-6, 18))

    composed = Image.alpha_composite(composed, city.filter(ImageFilter.GaussianBlur(radius=2)))
    composed.convert("RGB").save(out_path, "JPEG", quality=92)


def generate_scene_image(
    prompt: str,
    out_path: Path,
    scene_index: int,
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Generate a vertical scene image; returns which backend produced it."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed_int = int(hashlib.md5(f"{scene_index}:{prompt}".encode("utf-8")).hexdigest()[:8], 16) % 999999

    if os.getenv("AGNES_API_KEY", "").strip():
        if _download_agnes_image(prompt, out_path, width, height, seed=seed_int):
            return "agnes_image"
        raise RuntimeError(
            f"Agnes Image failed for scene {scene_index + 1} while AGNES_API_KEY is set; "
            "silent fallback to Pollinations/Cloudflare/procedural is disabled."
        )
    if _download_cloudflare_ai(prompt, out_path, width, height):
        return "cloudflare_flux"
    if _download_pollinations_auth(prompt, out_path, width, height, seed=seed_int):
        return "pollinations_auth"
    if _download_huggingface(prompt, out_path, width, height):
        return "huggingface"
    if _download_pollinations_legacy(prompt, out_path, width, height, seed=seed_int):
        return "pollinations_legacy"

    print(f"[visuals] Using procedural cinematic backdrop for scene {scene_index + 1}.")
    _generate_atmospheric_fallback(prompt, out_path, width, height, scene_index)
    return "procedural_fallback"


def try_animate_liveportrait(
    image_path: Path,
    out_video_path: Path,
    driving_video: Path | None = None,
    repo_dir: Path | None = None,
    space_id: str = "KwaiVGI/LivePortrait",
) -> Optional[Path]:
    """Modular hook for KwaiVGI/LivePortrait (head movement, blinking, expressions)."""
    import subprocess

    # 1. Local GPU checkout (if LIVEPORTRAIT_DIR is configured)
    local_dir = repo_dir or (Path(os.getenv("LIVEPORTRAIT_DIR", "")) if os.getenv("LIVEPORTRAIT_DIR") else None)
    if local_dir and (local_dir / "inference.py").exists():
        drv = driving_video or (local_dir / "assets/examples/driving/d0.mp4")
        if drv.exists():
            try:
                print(f"[visuals] Running local LivePortrait on {image_path.name}...")
                subprocess.run(
                    ["python", "inference.py", "-s", str(image_path.resolve()), "-d", str(drv.resolve()), "-o", str(out_video_path.parent.resolve())],
                    cwd=str(local_dir),
                    check=True,
                )
                candidates = sorted(out_video_path.parent.glob(f"{image_path.stem}*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
                if candidates and candidates[0].stat().st_size > 20_000:
                    candidates[0].rename(out_video_path)
                    return out_video_path
            except Exception as exc:
                print(f"[visuals] Local LivePortrait failed ({exc}); falling back.")

    # 2. Optional HuggingFace Space fallback when ENABLE_LIVEPORTRAIT=true
    if os.getenv("ENABLE_LIVEPORTRAIT", "false").strip().lower() in {"true", "1", "yes"} and driving_video and driving_video.exists():
        try:
            from gradio_client import Client, handle_file  # type: ignore

            print(f"[visuals] Calling LivePortrait HF Space ({space_id})...")
            client = Client(space_id)
            result = client.predict(
                source_image=handle_file(str(image_path)),
                driving_video=handle_file(str(driving_video)),
                api_name="/gpu_wrapped_execute_video",
            )
            candidate = Path(result[0] if isinstance(result, (list, tuple)) else result)
            if candidate.exists() and candidate.stat().st_size > 20_000:
                out_video_path.write_bytes(candidate.read_bytes())
                return out_video_path
        except Exception as exc:
            print(f"[visuals] LivePortrait Space skipped ({exc}); using parallax engine.")
    return None


def try_animate_musetalk(
    image_path: Path,
    audio_path: Path,
    out_video_path: Path,
    repo_dir: Path | None = None,
    space_id: str = "TMElyralab/MuseTalk",
) -> Optional[Path]:
    """Modular hook for TMElyralab/MuseTalk (real-time audio-driven lip-sync)."""
    # 1. Local GPU checkout (if MUSETALK_DIR is configured)
    local_dir = repo_dir or (Path(os.getenv("MUSETALK_DIR", "")) if os.getenv("MUSETALK_DIR") else None)
    if local_dir and (local_dir / "scripts/inference.py").exists():
        print(f"[visuals] Local MuseTalk detected at {local_dir}; configure inference YAML to animate {image_path.name}.")

    # 2. Optional HuggingFace Space hook when ENABLE_MUSETALK=true
    if os.getenv("ENABLE_MUSETALK", "false").strip().lower() in {"true", "1", "yes"}:
        try:
            from gradio_client import Client, handle_file  # type: ignore

            print(f"[visuals] Calling MuseTalk HF Space ({space_id})...")
            client = Client(space_id)
            result = client.predict(
                video_path=handle_file(str(image_path)),
                audio_path=handle_file(str(audio_path)),
                api_name="/inference",
            )
            candidate = Path(result[0] if isinstance(result, (list, tuple)) else result)
            if candidate.exists() and candidate.stat().st_size > 20_000:
                out_video_path.write_bytes(candidate.read_bytes())
                return out_video_path
        except Exception as exc:
            print(f"[visuals] MuseTalk Space skipped ({exc}); using parallax engine.")
    return None


def try_animate_character(
    image_path: Path,
    audio_path: Path,
    out_video_path: Path,
    cfg: dict,
    is_closeup: bool = False,
) -> Optional[Path]:
    """Unified character animation hook router (MuseTalk -> LivePortrait -> SadTalker -> None)."""
    anim_cfg = cfg.get("animation", {})
    if os.getenv("ENABLE_MUSETALK", "false").strip().lower() in {"true", "1", "yes"} or anim_cfg.get("enable_musetalk"):
        res = try_animate_musetalk(image_path, audio_path, out_video_path)
        if res:
            return res
    if is_closeup and (
        os.getenv("ENABLE_LIVEPORTRAIT", "false").strip().lower() in {"true", "1", "yes"}
        or anim_cfg.get("enable_liveportrait")
    ):
        drv_raw = anim_cfg.get("driving_video")
        res = try_animate_liveportrait(image_path, out_video_path, driving_video=Path(drv_raw) if drv_raw else None)
        if res:
            return res
    if anim_cfg.get("enable_hf_video", False):
        return try_animate_hero_scene(
            image_path=image_path,
            audio_path=audio_path,
            out_video_path=out_video_path,
            space_id=anim_cfg.get("hf_video_space", "vinthony/SadTalker"),
        )
    return None


def try_animate_hero_scene(image_path: Path, audio_path: Path, out_video_path: Path, space_id: str) -> Optional[Path]:
    """Optional free HuggingFace Spaces SadTalker (image + audio -> talking character) hook."""
    try:
        from gradio_client import Client, handle_file  # type: ignore

        print(f"[visuals] Attempting optional HF talking-character animation via {space_id}...")
        client = Client(space_id)
        result = client.predict(
            handle_file(str(image_path)),
            handle_file(str(audio_path)),
            "crop",
            False,
            True,
            0,
            256,
            0,
            api_name="/test",
        )
        candidate = Path(result[0] if isinstance(result, (list, tuple)) else result)
        if candidate.exists() and candidate.stat().st_size > 20_000:
            out_video_path.write_bytes(candidate.read_bytes())
            return out_video_path
    except Exception as exc:
        print(f"[visuals] Optional HF animation skipped ({exc}); using cinematic camera engine.")
    return None
