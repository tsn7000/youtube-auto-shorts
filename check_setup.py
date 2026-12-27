#!/usr/bin/env python3
"""Quick health check for local/CI dependencies and configured free-tier secrets."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import requests


def check_bin(name: str) -> bool:
    path = shutil.which(name)
    print(f"[{'OK' if path else 'MISSING'}] {name}: {path or 'not found'}")
    return bool(path)


def check_devanagari_font() -> bool:
    try:
        out = subprocess.check_output(["fc-list", ":lang=hi"], text=True, stderr=subprocess.DEVNULL)
        has_noto = "Noto Sans Devanagari" in out
        print(f"[{'OK' if has_noto else 'WARN'}] Devanagari font (Noto Sans Devanagari): {'found' if has_noto else 'missing'}")
        return has_noto
    except Exception:
        print("[WARN] fc-list unavailable")
        return False


def check_gemini() -> None:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        print("[SKIP] GEMINI_API_KEY not set (required after starter 3-part series completes)")
        return
    try:
        from google import genai

        client = genai.Client(api_key=key)
        models = [m.name for m in client.models.list() if "flash" in (m.name or "")]
        print(f"[OK] GEMINI_API_KEY valid ({len(models)} flash models visible)")
    except Exception as exc:
        print(f"[FAIL] GEMINI_API_KEY check failed: {exc}")


def check_cloudflare() -> None:
    acc = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not acc or not tok:
        print("[SKIP] CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN not set (recommended for ₹0 3D FLUX images)")
        return
    try:
        resp = requests.get(
            f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/models/search?search=flux",
            headers={"Authorization": f"Bearer {tok}"},
            timeout=15,
        )
        ok = resp.status_code == 200 and resp.json().get("success")
        print(f"[{'OK' if ok else 'FAIL'}] Cloudflare Workers AI: HTTP {resp.status_code}")
    except Exception as exc:
        print(f"[FAIL] Cloudflare check failed: {exc}")


def check_youtube() -> None:
    raw = os.getenv("YT_TOKEN_JSON", "").strip()
    if not raw:
        print("[SKIP] YT_TOKEN_JSON not set (needed for auto-upload; run python get_token.py locally)")
        return
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        info = json.loads(raw)
        creds = Credentials.from_authorized_user_info(info)
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
        yt = build("youtube", "v3", credentials=creds)
        res = yt.channels().list(part="snippet", mine=True).execute()
        items = res.get("items", [])
        if items:
            print(f"[OK] YT_TOKEN_JSON connected to channel: {items[0]['snippet']['title']}")
        else:
            print("[WARN] YT_TOKEN_JSON valid, but no YouTube channel found on this account")
    except Exception as exc:
        print(f"[FAIL] YT_TOKEN_JSON check failed: {exc}")


def main() -> int:
    print("=== youtube-auto-shorts health check ===")
    check_bin("ffmpeg")
    check_bin("ffprobe")
    check_devanagari_font()
    check_gemini()
    check_cloudflare()
    check_youtube()
    return 0


if __name__ == "__main__":
    sys.exit(main())
