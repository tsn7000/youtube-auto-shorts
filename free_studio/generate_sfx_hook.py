"""BGM & SFX resolver with optional facebookresearch/audiocraft (MusicGen/AudioGen) hook.

Priority:
1. Local royalty-free assets under assets/bgm/ and assets/sfx/ (instant, 0-cost CPU).
2. Optional AudioCraft generation when --use-audiocraft is enabled on a GPU machine.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT_ASSETS = Path(__file__).resolve().parent.parent / "assets"
LOCAL_SFX_DIR = Path(__file__).resolve().parent / "assets" / "sfx"
LOCAL_BGM_DIR = Path(__file__).resolve().parent / "assets" / "bgm"

VALID_SFX = {"boom", "whoosh", "riser", "pop", "rain", "notification"}
VALID_MOODS = {"motivational", "emotional", "suspense"}

SFX_PROMPTS = {
    "rain": "soft cinematic monsoon rain ambience on city window, subtle, seamless loop",
    "whoosh": "clean fast cinematic air whoosh transition sound effect",
    "notification": "bright clean modern two-note smartphone email chime notification sound",
    "boom": "deep subtle cinematic sub bass impact hit",
    "riser": "smooth suspenseful tension riser build up",
    "pop": "soft crisp UI pop emphasis sound",
}

BGM_PROMPTS = {
    "motivational": "uplifting soft lo-fi emotional piano and warm synth pad, cinematic, instrumental",
    "emotional": "gentle heartfelt ambient strings and soft piano pad, calm background music",
    "suspense": "subtle dark atmospheric ambient pulse, cinematic tension background music",
}


def _find_existing(rel_dir: Path, fallback_dir: Path, stem: str) -> Path | None:
    for d in (rel_dir, fallback_dir):
        for ext in (".mp3", ".wav", ".ogg", ".m4a"):
            p = d / f"{stem}{ext}"
            if p.exists() and p.stat().st_size > 1000:
                return p
    return None


def _try_audiocraft_sfx(sfx_tag: str, out_path: Path, duration: float = 2.0) -> Path | None:
    """Optional GPU hook for facebookresearch/audiocraft AudioGen."""
    if os.getenv("USE_AUDIOCRAFT", "false").lower() not in {"true", "1", "yes"}:
        return None
    try:
        from audiocraft.data.audio import audio_write  # type: ignore
        from audiocraft.models import AudioGen  # type: ignore

        model = AudioGen.get_pretrained("facebook/audiogen-medium")
        model.set_generation_params(duration=duration)
        prompt = SFX_PROMPTS.get(sfx_tag, f"subtle cinematic {sfx_tag} sound effect")
        wav = model.generate([prompt])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        audio_write(str(out_path.with_suffix("")), wav[0].cpu(), model.sample_rate, strategy="loudness")
        return out_path.with_suffix(".wav")
    except Exception as exc:
        print(f"[sfx] AudioCraft skipped ({exc}); using local assets.")
        return None


def _try_audiocraft_bgm(mood: str, out_path: Path, duration: float = 16.0) -> Path | None:
    """Optional GPU hook for facebookresearch/audiocraft MusicGen."""
    if os.getenv("USE_AUDIOCRAFT", "false").lower() not in {"true", "1", "yes"}:
        return None
    try:
        from audiocraft.data.audio import audio_write  # type: ignore
        from audiocraft.models import MusicGen  # type: ignore

        model = MusicGen.get_pretrained("facebook/musicgen-small")
        model.set_generation_params(duration=duration)
        prompt = BGM_PROMPTS.get(mood, BGM_PROMPTS["motivational"])
        wav = model.generate([prompt])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        audio_write(str(out_path.with_suffix("")), wav[0].cpu(), model.sample_rate, strategy="loudness")
        return out_path.with_suffix(".wav")
    except Exception as exc:
        print(f"[bgm] MusicGen skipped ({exc}); using local assets.")
        return None


def resolve_sfx(sfx_tag: str, work_dir: Path) -> Path | None:
    tag = (sfx_tag or "").strip().lower()
    if not tag or tag == "none":
        return None
    existing = _find_existing(LOCAL_SFX_DIR, ROOT_ASSETS / "sfx", tag)
    if existing:
        return existing
    if tag in SFX_PROMPTS:
        return _try_audiocraft_sfx(tag, work_dir / f"audiocraft_sfx_{tag}.wav", duration=4.0 if tag == "rain" else 1.8)
    return None


def resolve_bgm(mood: str, work_dir: Path) -> Path | None:
    m = (mood or "motivational").strip().lower()
    if m not in VALID_MOODS:
        m = "motivational"
    existing = _find_existing(LOCAL_BGM_DIR, ROOT_ASSETS / "bgm", m)
    if existing:
        return existing
    generated = _try_audiocraft_bgm(m, work_dir / f"audiocraft_bgm_{m}.wav")
    if generated:
        return generated
    return _find_existing(LOCAL_BGM_DIR, ROOT_ASSETS / "bgm", "motivational")
