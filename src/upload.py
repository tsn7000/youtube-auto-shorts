"""YouTube Data API v3 resumable auto-uploader with queue/history updates."""
from __future__ import annotations

import json
import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from .config import OUTPUT_METADATA, OUTPUT_VIDEO, load_json
from .planner import mark_item_uploaded

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def _build_youtube_client():
    raw_token = os.getenv("YT_TOKEN_JSON", "").strip()
    if not raw_token:
        token_file = Path("token.json")
        if token_file.exists():
            raw_token = token_file.read_text(encoding="utf-8").strip()
    if not raw_token:
        raise RuntimeError(
            "YT_TOKEN_JSON secret is missing. Run get_token.py locally once and add the JSON to GitHub Secrets."
        )

    token_info = json.loads(raw_token)
    creds = Credentials.from_authorized_user_info(token_info, SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def upload_short(
    video_path: Path = OUTPUT_VIDEO,
    metadata_path: Path = OUTPUT_METADATA,
    privacy_override: str | None = None,
) -> str:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    meta = load_json(metadata_path, {})
    if not meta:
        raise ValueError(f"Metadata file is empty or missing: {metadata_path}")

    privacy = (privacy_override or meta.get("privacy_status") or "unlisted").lower()
    if privacy not in {"public", "unlisted", "private"}:
        privacy = "unlisted"

    youtube = _build_youtube_client()

    title = str(meta["title"])[:100]
    description = str(meta.get("description", "#shorts #3danimation"))[:4900]
    tags = [str(t)[:30] for t in meta.get("tags", ["shorts", "3danimation"])][:15]
    category_id = str(meta.get("category_id", "24"))

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": category_id,
            "defaultLanguage": meta.get("language", "hi"),
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    print(f"[upload] Uploading '{title}' ({privacy})...")
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"[upload] Progress: {int(status.progress() * 100)}%")

    video_id = response["id"]
    print(f"[upload] Done! Video URL: https://youtube.com/shorts/{video_id}")

    if meta.get("series_id") and meta.get("part_number"):
        mark_item_uploaded(meta["series_id"], int(meta["part_number"]), video_id)
    return video_id


if __name__ == "__main__":
    upload_short(privacy_override=os.getenv("PRIVACY_STATUS", "").strip() or None)
