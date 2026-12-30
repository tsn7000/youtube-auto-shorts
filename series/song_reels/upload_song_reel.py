#!/usr/bin/env python3
"""
Standalone YouTube uploader for series/song_reels/ outputs.
Zero imports from src/ or horror_video_gen.py. Reads YT_TOKEN_JSON from env.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

DEFAULT_HASHTAGS = (
    "#Shorts #Video #Konkan #Maharashtra #Sahyadri #MonsoonVibes "
    "#ChaiLovers #RainyDay #MarathiAesthetic #HindiSongs #Nostalgia #AestheticReels"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload a 15s song reel MP4 to YouTube")
    parser.add_argument("--video", required=True, help="Path to MP4 file")
    parser.add_argument("--title", default="", help="Video title")
    parser.add_argument("--description", default="", help="Video description")
    parser.add_argument("--privacy", choices=["unlisted", "public", "private"], default="unlisted")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists() or video_path.stat().st_size < 10_000:
        raise FileNotFoundError(f"Video missing or too small: {video_path}")

    token_raw = os.environ.get("YT_TOKEN_JSON", "").strip()
    if not token_raw:
        raise RuntimeError("YT_TOKEN_JSON secret is not set.")

    token_info = json.loads(token_raw)
    creds = Credentials.from_authorized_user_info(token_info, YT_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    stem_lower = video_path.stem.lower()
    stem = video_path.stem.replace("_", " ").title()
    if "chaleya" in stem_lower:
        title = (args.title.strip() or "Chaleya | 30s 2D Anime Coastal Love Story #Shorts #Chaleya #Jawan")[:100]
        description = args.description.strip() or (
            "30-second flat 2D hand-drawn anime coastal love story inspired by the breezy Chaleya vibe.\n"
            "Soft coastal breeze audio only (no copyrighted music baked in). Attach the official "
            "'Chaleya (From Jawan)' song directly inside YouTube Shorts / Instagram Reels!\n\n"
            "#Shorts #Video #Chaleya #Jawan #2DAnime #BollywoodLove #CoastalVibes "
            "#AnimeRomance #StudioGhibliStyle #AestheticReels #HindiSongs #LoveStory"
        )
        tags = [
            "Shorts", "Video", "Chaleya", "Jawan", "2DAnime", "BollywoodLove", "CoastalVibes",
            "AnimeRomance", "StudioGhibliStyle", "AestheticReels", "HindiSongs", "LoveStory",
        ]
    else:
        title = (args.title.strip() or f"{stem} | Konkan Rainy Aesthetics #Shorts #Video #Konkan")[:100]
        description = args.description.strip() or (
            "15-second 2D Indian anime painterly loop — Konkan & Rainy Maharashtra nostalgia.\n"
            "Soft ambient rain only (no copyrighted music). Attach your favorite Hindi/Marathi song "
            "like Lag Ja Gale directly inside YouTube Shorts / Instagram Reels!\n\n"
            f"{DEFAULT_HASHTAGS}"
        )
        tags = [
            "Shorts", "Video", "Konkan", "Maharashtra", "Sahyadri", "MonsoonVibes",
            "ChaiLovers", "RainyDay", "MarathiAesthetic", "HindiSongs", "Nostalgia", "AestheticReels",
        ]

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": "22",
        },
        "status": {
            "privacyStatus": args.privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    print(f"[youtube] Uploading '{title}' ({args.privacy}, {video_path.stat().st_size / (1024*1024):.2f} MB)...", flush=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = req.next_chunk()
        if status:
            print(f"[youtube] Progress: {int(status.progress() * 100)}%", flush=True)

    vid_id = str(response["id"])
    url = f"https://youtube.com/shorts/{vid_id}"
    print(f"[youtube] Uploaded! {url}", flush=True)
    print(f"SONG_REEL_YOUTUBE_URL={url}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
