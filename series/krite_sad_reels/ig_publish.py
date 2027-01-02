#!/usr/bin/env python3
"""
Standalone Instagram Reels Auto-Publisher for @krite_lab (Meta Graph API).
STRICT ISOLATION: Used ONLY by series/krite_sad_reels/.
- Reads IG_USER_ID, IG_ACCESS_TOKEN, IG_VIDEO_URL, IG_CAPTION from env.
- Never prints secret token values.
- Exits 0 cleanly (skip) if IG_USER_ID or IG_ACCESS_TOKEN is not configured yet.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

API_VERSION = os.environ.get("IG_GRAPH_VERSION", "v21.0").strip() or "v21.0"
GRAPH_BASE = f"https://graph.facebook.com/{API_VERSION}"


def _mask(val: str) -> str:
    if not val:
        return "(empty)"
    return f"len={len(val)}"


def _safe_err(resp: requests.Response, token: str) -> str:
    txt = (resp.text or "")[:400]
    if token:
        txt = txt.replace(token, "***REDACTED***")
    return f"HTTP {resp.status_code}: {txt}"


def _extract_caption(guide_path: Path) -> str:
    if not guide_path.exists():
        return "@krite_lab #EkTarfaPyaar #SadShayari #2DAnime #krite_lab"
    raw = guide_path.read_text(encoding="utf-8")
    for marker in ("INSTAGRAM CAPTION:\n", "CAPTION:\n", "IG CAPTION:\n"):
        if marker in raw:
            part = raw.split(marker, 1)[1].strip()
            for stop in ("\nBEAT TIMELINE", "\nBEAT TIMINGS:", "\nBEATS:", "\nSONG:", "\nIG SEARCH:"):
                if stop in part:
                    part = part.split(stop, 1)[0].strip()
            return part[:2150]
    return raw.strip()[:2150]


def publish_reel(ig_user_id: str, token: str, video_url: str, caption: str) -> dict[str, Any]:
    print(f"[ig_publish] Graph API {API_VERSION} | user_id={ig_user_id} | token={_mask(token)}", flush=True)
    print(f"[ig_publish] Video URL: {video_url}", flush=True)

    # 1. Create Reels media container
    create_resp = requests.post(
        f"{GRAPH_BASE}/{ig_user_id}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
            "share_to_feed": "true",
            "access_token": token,
        },
        timeout=(20, 60),
    )
    if create_resp.status_code != 200:
        raise RuntimeError(f"Container creation failed: {_safe_err(create_resp, token)}")
    creation_id = str(create_resp.json().get("id") or "").strip()
    if not creation_id:
        raise RuntimeError(f"Missing creation_id in response: {create_resp.text[:300]}")
    print(f"[ig_publish] Created container: {creation_id}", flush=True)

    # 2. Poll processing status until FINISHED
    deadline = time.time() + 300  # 5 minutes max
    last_status = "UNKNOWN"
    while time.time() < deadline:
        time.sleep(10)
        st_resp = requests.get(
            f"{GRAPH_BASE}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=(15, 30),
        )
        if st_resp.status_code != 200:
            print(f"[ig_publish] Poll warn: {_safe_err(st_resp, token)}", flush=True)
            continue
        data = st_resp.json()
        last_status = str(data.get("status_code") or "UNKNOWN").upper()
        print(f"[ig_publish] Container status: {last_status} ({data.get('status', '')})", flush=True)
        if last_status == "FINISHED":
            break
        if last_status in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram rejected media container ({last_status}): {data}")
    if last_status != "FINISHED":
        raise RuntimeError(f"Timed out waiting for container processing (last={last_status})")

    # 3. Publish the Reel live
    pub_resp = requests.post(
        f"{GRAPH_BASE}/{ig_user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
        timeout=(20, 60),
    )
    if pub_resp.status_code != 200:
        raise RuntimeError(f"Publish failed: {_safe_err(pub_resp, token)}")
    media_id = str(pub_resp.json().get("id") or "").strip()
    print(f"[ig_publish] Published Instagram Reel media_id={media_id}", flush=True)

    # 4. Best-effort permalink lookup
    permalink = ""
    if media_id:
        try:
            pl_resp = requests.get(
                f"{GRAPH_BASE}/{media_id}",
                params={"fields": "permalink", "access_token": token},
                timeout=(15, 30),
            )
            if pl_resp.status_code == 200:
                permalink = str(pl_resp.json().get("permalink") or "").strip()
        except Exception as exc:
            print(f"[ig_publish] Permalink lookup skipped: {exc}", flush=True)

    if permalink:
        print(f"[ig_publish] LIVE REEL URL: {permalink}", flush=True)
    return {"creation_id": creation_id, "media_id": media_id, "permalink": permalink}


def main() -> int:
    ig_user_id = os.environ.get("IG_USER_ID", "").strip()
    ig_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    video_url = os.environ.get("IG_VIDEO_URL", "").strip()
    guide_file = Path(os.environ.get("IG_GUIDE_FILE", "series/krite_sad_reels/outputs/instagram_post_guide.txt"))
    caption = os.environ.get("IG_CAPTION", "").strip() or _extract_caption(guide_file)

    if not ig_user_id or not ig_token:
        print("[ig_publish] Skipping auto-post: IG_USER_ID or IG_ACCESS_TOKEN secret is not set yet.", flush=True)
        return 0
    if not video_url:
        print("[ig_publish] Skipping auto-post: IG_VIDEO_URL is empty.", flush=True)
        return 0

    publish_reel(ig_user_id, ig_token, video_url, caption)
    return 0


if __name__ == "__main__":
    sys.exit(main())
