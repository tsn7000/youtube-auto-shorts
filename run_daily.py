#!/usr/bin/env python3
"""Single daily entrypoint: .env -> Gemini 3.8 TTS -> Agnes Multi-Shot Clips -> FFmpeg -> YouTube Upload."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from run import produce_video
from src.config import OUTPUT_VIDEO, load_config, load_dotenv_file
from src.planner import get_next_pending_item
from src.upload import upload_short


def main() -> int:
    load_dotenv_file()

    parser = argparse.ArgumentParser(
        description="Daily automated Shorts pipeline: Multi-character TTS + Agnes multi-shot video + FFmpeg + YouTube upload"
    )
    parser.add_argument("--dry-run", action="store_true", help="Generate final.mp4 without uploading to YouTube")
    parser.add_argument("--force-new", action="store_true", help="Ignore pending queue and plan a fresh series")
    parser.add_argument("--privacy", choices=["public", "unlisted", "private"], default=None, help="Override upload privacy")
    parser.add_argument("--max-agnes-shots", type=int, default=None, help="Cap Agnes video shots generated (0 = all scenes)")
    parser.add_argument("--agnes-mode", choices=["keyframe", "reference", "text"], default=None, help="Agnes generation mode")
    parser.add_argument("--agnes-model", type=str, default=None, help="Override Agnes video model (e.g., agnes-video-2.5-flash)")
    parser.add_argument("--disable-agnes", action="store_true", help="Skip Agnes API even if AGNES_API_KEY is set")
    args = parser.parse_args()

    cfg = load_config()
    if args.privacy:
        cfg["channel"]["privacy_status"] = args.privacy
    agnes_cfg = cfg.setdefault("agnes", {})
    if args.disable_agnes:
        agnes_cfg["enabled"] = False
    if args.max_agnes_shots is not None:
        agnes_cfg["max_shots"] = max(0, int(args.max_agnes_shots))
    if args.agnes_mode:
        agnes_cfg["mode"] = args.agnes_mode
    if args.agnes_model:
        agnes_cfg["model"] = args.agnes_model.strip()

    dry_run = args.dry_run or os.getenv("DRY_RUN", "").strip().lower() in {"true", "1", "yes"}
    force_new = args.force_new or os.getenv("FORCE_NEW_SERIES", "").strip().lower() in {"true", "1", "yes"}

    item = get_next_pending_item(cfg, force_new=force_new)
    meta = produce_video(item, cfg)

    agnes_stats = meta.get("agnes_stats", {})
    print(
        f"\n[run_daily] Summary: {OUTPUT_VIDEO} | {meta['duration_seconds']:.2f}s | "
        f"{meta['resolution']}@{meta['fps']}fps | sync={meta['sync_status']} | "
        f"agnes_generated={agnes_stats.get('generated', 0)} agnes_cached={agnes_stats.get('cached', 0)} "
        f"agnes_failed={agnes_stats.get('failed', 0)}",
        flush=True,
    )

    if dry_run:
        print("[run_daily] Dry-run enabled: skipping YouTube upload.", flush=True)
        return 0

    if not os.getenv("YT_TOKEN_JSON", "").strip() and not Path("token.json").exists():
        print("[run_daily] YT_TOKEN_JSON / token.json not configured — saved final.mp4 without uploading.", flush=True)
        return 0

    video_id = upload_short(
        video_path=OUTPUT_VIDEO,
        privacy_override=meta["privacy_status"],
    )
    print(f"[run_daily] Uploaded to YouTube: https://youtube.com/shorts/{video_id}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
