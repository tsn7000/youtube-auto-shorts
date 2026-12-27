#!/usr/bin/env python3
"""CLI helper to regenerate bundled copyright-free SFX and BGM audio assets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_assets import ensure_assets  # noqa: E402

if __name__ == "__main__":
    ensure_assets()
    print("Assets ready under assets/sfx and assets/bgm.")
