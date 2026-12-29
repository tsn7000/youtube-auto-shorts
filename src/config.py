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


def load_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from .env without overriding already-set environment variables."""
    target = env_path or (ROOT_DIR / ".env")
    loaded: dict[str, str] = {}
    if not target.exists():
        return loaded
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def load_config() -> dict[str, Any]:
    load_dotenv_file()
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

    agnes_cfg = cfg.setdefault("agnes", {})
    env_agnes_enabled = os.getenv("AGNES_ENABLED", "").strip().lower()
    if env_agnes_enabled in {"true", "1", "yes"}:
        agnes_cfg["enabled"] = True
    elif env_agnes_enabled in {"false", "0", "no"}:
        agnes_cfg["enabled"] = False
    if os.getenv("AGNES_VIDEO_MODEL", "").strip():
        agnes_cfg["model"] = os.getenv("AGNES_VIDEO_MODEL", "").strip()
    if os.getenv("AGNES_DOMAIN", "").strip():
        agnes_cfg["domain"] = os.getenv("AGNES_DOMAIN", "").strip().lower()
    if os.getenv("AGNES_BASE_URL", "").strip():
        agnes_cfg["base_url"] = os.getenv("AGNES_BASE_URL", "").strip().rstrip("/")
    if os.getenv("AGNES_MODE", "").strip().lower() in {"keyframe", "reference", "text"}:
        agnes_cfg["mode"] = os.getenv("AGNES_MODE", "").strip().lower()
    env_max_shots = os.getenv("AGNES_MAX_SHOTS", "").strip()
    if env_max_shots.isdigit():
        agnes_cfg["max_shots"] = int(env_max_shots)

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
