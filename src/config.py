from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
QUEUE_PATH = ROOT_DIR / "content_queue.json"
HISTORY_PATH = ROOT_DIR / "history.json"
ASSETS_DIR = ROOT_DIR / "assets"
BGM_DIR = ASSETS_DIR / "bgm"
SFX_DIR = ASSETS_DIR / "sfx"
WORK_DIR = ROOT_DIR / "temp"
OUTPUT_VIDEO = ROOT_DIR / "final.mp4"
OUTPUT_THUMBNAIL = ROOT_DIR / "thumbnail.jpg"
OUTPUT_METADATA = ROOT_DIR / "metadata.json"

LANGUAGE_LABELS = {
    "hi": "Hindi (Devanagari script, natural conversational Indian Hindi, easy to understand)",
    "mr": "Marathi (Devanagari script, natural conversational Marathi)",
    "en": "English (simple, punchy, globally engaging storytelling English)",
}


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Allow clean overrides via environment variables / GitHub Actions inputs
    env_lang = os.getenv("VIDEO_LANGUAGE", "").strip().lower()
    if env_lang:
        cfg["channel"]["language"] = env_lang
        if env_lang in cfg.get("voices", {}):
            cfg["channel"]["voice"] = cfg["voices"][env_lang]

    env_voice = os.getenv("TTS_VOICE", "").strip()
    if env_voice:
        cfg["channel"]["voice"] = env_voice

    env_niche = os.getenv("VIDEO_NICHE", "").strip()
    if env_niche:
        cfg["channel"]["niche"] = env_niche

    env_privacy = os.getenv("PRIVACY_STATUS", "").strip().lower()
    if env_privacy in {"public", "unlisted", "private"}:
        cfg["channel"]["privacy_status"] = env_privacy

    env_model = os.getenv("GEMINI_MODEL", "").strip()
    if env_model:
        models = cfg["gemini"].setdefault("models", [])
        if env_model in models:
            models.remove(env_model)
        models.insert(0, env_model)

    env_hf_anim = os.getenv("ENABLE_HF_VIDEO", "").strip().lower()
    if env_hf_anim in {"true", "1", "yes"}:
        cfg["animation"]["enable_hf_video"] = True
    elif env_hf_anim in {"false", "0", "no"}:
        cfg["animation"]["enable_hf_video"] = False

    return cfg


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def get_language_label(lang: str) -> str:
    return LANGUAGE_LABELS.get(lang, LANGUAGE_LABELS["hi"])
