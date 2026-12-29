"""
Automated Image-to-Video & FFmpeg assembly script for the Marathi 2D anime horror series
"रात्री ११:५५ ची शेवटची ST" (series/last_st_bus/).

- Uses Agnes AI Video API (free tier) with strict NO-static-fallback behavior.
- Generates clips in 3:4 aspect ratio (avoids 9:16 rotation defect), then crops/scales
  to 1080x1920 (9:16) in FFmpeg.
- Supports key rotation via AGNES_API_KEY, AGNES_API_KEY_2, AGNES_API_KEY_3, ...
- Supports Episode 1 pre-generated audio inside series/last_st_bus/assets/audio_ep1/.
"""

import argparse
import base64
import json
import mimetypes
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SERIES_DIR = BASE_DIR / "series" / "last_st_bus"
REFS_DIR = SERIES_DIR / "assets" / "references"
AUDIO_EP1_DIR = SERIES_DIR / "assets" / "audio_ep1"
BGM_DIR = SERIES_DIR / "assets" / "bgm"
OUT_DIR = SERIES_DIR / "outputs"
STATE_FILE = SERIES_DIR / "state_horror.json"

AGNES_BASE = os.environ.get("AGNES_API_BASE", "https://apihub.agnes-ai.com").rstrip("/")
AGNES_MODEL = os.environ.get("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash")

EP1_SHOTS = [
    {
        "id": "ep1_01_narrator",
        "image": "st_bus_ghat.png",
        "audio": "ep1_01_narrator.wav",
        "seconds": 8,
        "motion_prompt": (
            "2D Indian anime horror animation, dramatic rainy night on a foggy Konkan ghat road, "
            "heavy rain streaks falling across flickering yellow headlights of a red ST bus, "
            "thick mist swirling around trees, subtle camera push-in, bus vibrating slightly."
        ),
    },
    {
        "id": "ep1_02_dinesh",
        "image": "dinesh.png",
        "audio": "ep1_02_dinesh.wav",
        "seconds": 8,
        "motion_prompt": (
            "2D Indian anime horror animation, nervous young Indian man blinking and breathing heavily "
            "inside a dim moving bus, eyes darting side to side in fear, raindrops sliding down the "
            "window behind him, slight head turn, subtle handheld camera shake."
        ),
    },
    {
        "id": "ep1_03_shankar_kaka",
        "image": "shankar_kaka.png",
        "audio": "ep1_03_shankar_kaka.wav",
        "seconds": 8,
        "motion_prompt": (
            "2D Indian anime horror animation, eerie older Marathi bus conductor slowly tilting his head "
            "with a chilling calm stare, dim flickering overhead bus light casting shadows across his face, "
            "subtle slow zoom in, dust particles drifting."
        ),
    },
    {
        "id": "ep1_04_narrator_twist",
        "image": "kali_savli.png",
        "audio": "ep1_04_narrator_twist.wav",
        "seconds": 8,
        "motion_prompt": (
            "2D Indian anime horror animation, shadowy ghostly figure standing outside the bus in thick "
            "moonlit fog, glowing faint eyes, rain falling heavily, dark mist undulating around the figure, "
            "slow suspenseful camera creep forward."
        ),
    },
    {
        "id": "ep1_05_whisper",
        "image": "mirror_cliffhanger.png",
        "audio": "ep1_05_whisper.wav",
        "seconds": 5,
        "motion_prompt": (
            "2D Indian anime horror animation, suspenseful close-up of bus rear-view mirror vibrating, "
            "lightning flash illuminating the dark rainy night inside the mirror, eerie shadow shifting "
            "briefly, rapid dramatic tension."
        ),
    },
]


def load_api_keys() -> list[str]:
    keys = []
    primary = os.environ.get("AGNES_API_KEY", "").strip()
    if primary:
        keys.append(primary)
    i = 2
    while True:
        k = os.environ.get(f"AGNES_API_KEY_{i}", "").strip()
        if not k:
            break
        keys.append(k)
        i += 1
    if not keys:
        raise RuntimeError(
            "AGNES_API_KEY is missing! Add it to GitHub Repository Secrets and pass it under env:."
        )
    return keys


def image_to_data_uri(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def http_json(url: str, api_key: str, payload: dict | None = None, timeout: int = 60) -> tuple[int, dict]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return e.code, body


def extract_video_url(data: dict) -> str | None:
    if not isinstance(data, dict):
        return None
    for key in ("video_url", "url", "output_url"):
        val = data.get(key)
        if isinstance(val, str) and val.startswith("http"):
            return val
    for nested_key in ("data", "metadata", "result"):
        nested = data.get(nested_key)
        if isinstance(nested, dict):
            found = extract_video_url(nested)
            if found:
                return found
    return None


def submit_i2v(image_path: Path, prompt: str, seconds: int, api_keys: list[str], key_idx: int) -> tuple[str, int]:
    """Submits Image-to-Video task to Agnes AI. Retries on 429/503 with key rotation."""
    data_uri = image_to_data_uri(image_path)
    payload = {
        "model": AGNES_MODEL,
        "mode": "img2video",
        "prompt": prompt,
        "image": data_uri,
        "seconds": seconds,
        "aspect_ratio": "3:4",  # Safe ratio to avoid 2.5-series 9:16 rotation defect
        "size": "720P",
    }
    url = f"{AGNES_BASE}/v1/videos"

    for attempt in range(1, 13):
        api_key = api_keys[key_idx % len(api_keys)]
        status, body = http_json(url, api_key, payload=payload, timeout=90)
        print(f"[Agnes] POST /v1/videos attempt={attempt} status={status} model={AGNES_MODEL}")

        if 200 <= status < 300:
            vid = body.get("video_id") or (body.get("data") or {}).get("video_id")
            if vid:
                return str(vid), key_idx
            raise RuntimeError(f"Agnes returned 2xx without video_id: {json.dumps(body)[:500]}")

        if status in (429, 503):
            print(f"[Agnes] Busy/Rate-limited ({status}): {json.dumps(body)[:240]}. Waiting 20s and rotating key...")
            key_idx += 1
            time.sleep(20)
            continue

        # Hard failure (400/401/403/404/etc.) — NEVER silently fall back to static image!
        raise RuntimeError(
            f"Agnes API FAILED with HTTP {status}: {json.dumps(body, ensure_ascii=False)[:600]}"
        )

    raise RuntimeError("Agnes queue stayed busy/rate-limited across all 12 retries.")


def poll_and_download(video_id: str, api_key: str, out_mp4: Path, timeout_sec: int = 900) -> None:
    poll_url = f"{AGNES_BASE}/agnesapi?{urllib.parse.urlencode({'video_id': video_id})}"
    start = time.time()
    while time.time() - start < timeout_sec:
        status, body = http_json(poll_url, api_key, payload=None, timeout=60)
        elapsed = int(time.time() - start)
        state = str(body.get("status") or (body.get("data") or {}).get("status") or "").lower()
        print(f"[Agnes] poll video_id={video_id} elapsed={elapsed}s http={status} state={state}")

        video_url = extract_video_url(body)
        if video_url:
            print(f"[Agnes] Downloading animated clip -> {out_mp4}")
            urllib.request.urlretrieve(video_url, out_mp4)
            if out_mp4.stat().st_size < 10_000:
                raise RuntimeError(f"Downloaded video looks corrupt/empty: {out_mp4}")
            return

        if state in ("failed", "error", "cancelled"):
            raise RuntimeError(f"Agnes video job failed: {json.dumps(body, ensure_ascii=False)[:600]}")

        time.sleep(15)

    raise TimeoutError(f"Timed out waiting for Agnes video_id={video_id} after {timeout_sec}s.")


def audio_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def build_shot_segment(raw_mp4: Path, audio_wav: Path, seg_mp4: Path) -> None:
    """Loops/trims animated clip to match Marathi audio duration and scales/crops 3:4 -> 9:16."""
    dur = audio_duration(audio_wav)
    cmd = [
        "ffmpeg", "-y",
        "-stream_loop", "-1",
        "-i", str(raw_mp4),
        "-i", str(audio_wav),
        "-t", f"{dur:.2f}",
        "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=24",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-shortest",
        str(seg_mp4),
    ]
    subprocess.run(cmd, check=True)


def concat_segments(segments: list[Path], final_mp4: Path) -> None:
    list_file = final_mp4.parent / "concat_list.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in segments), encoding="utf-8")
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True)


def mix_optional_bgm(video_mp4: Path, final_out: Path) -> None:
    bgms = sorted(list(BGM_DIR.glob("*.mp3")) + list(BGM_DIR.glob("*.wav")))
    if not bgms:
        video_mp4.replace(final_out)
        return
    bgm = bgms[0]
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_mp4),
        "-stream_loop", "-1", "-i", str(bgm),
        "-filter_complex", "[1:a]volume=0.14[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        str(final_out),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=1)
    parser.add_argument("--only-shot", type=str, default="", help="Optional shot id for 1-clip test")
    args = parser.parse_args()

    if args.episode != 1:
        print(
            f"Episode {args.episode}: audio generation via gemini-3.8-flash-tts should be run first "
            "using series/last_st_bus/characters.json and episodes_plan.json."
        )
        sys.exit(1)

    api_keys = load_api_keys()
    ep_out = OUT_DIR / f"ep{args.episode:02d}"
    raw_dir = ep_out / "raw_clips"
    seg_dir = ep_out / "segments"
    raw_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    shots = [s for s in EP1_SHOTS if not args.only_shot or s["id"] == args.only_shot]
    if not shots:
        raise ValueError(f"Shot id not found: {args.only_shot}")

    segments: list[Path] = []
    key_idx = 0

    for shot in shots:
        img_path = REFS_DIR / shot["image"]
        aud_path = AUDIO_EP1_DIR / shot["audio"]
        if not img_path.exists():
            raise FileNotFoundError(f"Missing reference image: {img_path}")
        if not aud_path.exists():
            raise FileNotFoundError(f"Missing audio file: {aud_path}")

        raw_mp4 = raw_dir / f"{shot['id']}_raw.mp4"
        seg_mp4 = seg_dir / f"{shot['id']}_seg.mp4"

        if not raw_mp4.exists():
            vid, used_idx = submit_i2v(img_path, shot["motion_prompt"], shot["seconds"], api_keys, key_idx)
            poll_and_download(vid, api_keys[used_idx % len(api_keys)], raw_mp4)
            key_idx = used_idx + 1
        else:
            print(f"[Cache] Using existing animated clip: {raw_mp4}")

        build_shot_segment(raw_mp4, aud_path, seg_mp4)
        segments.append(seg_mp4)

    if args.only_shot:
        print(f"TEST CLIP READY: {segments[0]}")
        return

    merged = ep_out / f"last_st_bus_ep{args.episode:02d}_nomusic.mp4"
    final_mp4 = ep_out / f"last_st_bus_ep{args.episode:02d}_final.mp4"
    concat_segments(segments, merged)
    mix_optional_bgm(merged, final_mp4)

    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        state["last_completed_episode"] = args.episode
        state["next_episode"] = args.episode + 1
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"FINAL ANIMATED EPISODE READY: {final_mp4}")


if __name__ == "__main__":
    main()