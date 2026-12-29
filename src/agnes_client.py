"""Lightweight client for Agnes Video Generator (lcy362/agnes-video-generator).

Implements the verified v2.5 protocol against Agnes AI's free cloud API:
- Image hosting (when no upload endpoint exists): POST /v1/images/generations
- Video submission: POST /v1/videos  (mode: keyframe | reference | text, seconds: "4".."12")
- Dual-track polling: GET /agnesapi?video_id=... & GET /v1/videos/{id}
- Portrait rotation guard for the known 2.5-series sideways output defect (transpose=2)
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

DOMAIN_ROOTS = {
    "com": "https://apihub.agnes-ai.com",
    "cn": "https://api.agnes-ai.cn",
    "cn_bak": "https://apihub.agnes-ai.cn",
}
POLL_STYLE_LEGACY = "agnesapi"
POLL_STYLE_REST = "v1"
_TASK_NOT_FOUND_CODES = {"task_not_exist", "task_not_found"}
_QUEUE_FULL_CODES = {"video_queue_full", "queue_full", "rate_limit_exceeded", "server_busy"}
_URL_CACHE_MAX_AGE = 3600


def _resolve_root_url(domain: str = "com", base_url: str = "") -> str:
    custom = (base_url or "").strip().rstrip("/")
    if custom:
        return custom[:-3] if custom.endswith("/v1") else custom
    return DOMAIN_ROOTS.get((domain or "com").strip().lower(), DOMAIN_ROOTS["com"])


def _media_upload_size(width: int, height: int, max_side: int = 1280) -> str:
    """Compute aspect-preserving WxH (multiples of 32) so keyframe hosting never squashes portrait images."""
    if width <= 0 or height <= 0:
        return "704x1248"
    scale = min(1.0, max_side / max(width, height))
    out_w = max(64, int(round(width * scale / 32)) * 32)
    out_h = max(64, int(round(height * scale / 32)) * 32)
    return f"{out_w}x{out_h}"


def _width_height_to_aspect_ratio(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "9:16"
    ratio = width / height
    candidates = [
        ("21:9", 21 / 9),
        ("16:9", 16 / 9),
        ("4:3", 4 / 3),
        ("1:1", 1.0),
        ("3:4", 3 / 4),
        ("9:16", 9 / 16),
    ]
    return min(candidates, key=lambda item: abs(item[1] - ratio))[0]


def _path_to_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_error(body_or_resp: Any) -> tuple[str, str]:
    data = body_or_resp
    if hasattr(body_or_resp, "json"):
        try:
            data = body_or_resp.json()
        except Exception:
            return "", (getattr(body_or_resp, "text", "") or "").strip()[:200]
    if isinstance(data, dict):
        code = str(data.get("code") or "")
        msg = str(data.get("message") or "")
        err = data.get("error")
        if isinstance(err, dict):
            code = code or str(err.get("code") or "")
            if not msg:
                msg = str(err.get("message") or "")
        return code, msg
    return "", str(data or "")[:200]


def _is_busy_signal(status_code: int, code: str) -> bool:
    if status_code in {429, 503}:
        return True
    return code.strip().lower() in _QUEUE_FULL_CODES


def _is_task_not_found(resp: requests.Response) -> bool:
    if resp.status_code == 404:
        return True
    if resp.status_code != 400:
        return False
    code, _ = _extract_error(resp)
    return code.strip().lower() in _TASK_NOT_FOUND_CODES


def _extract_video_url(payload: dict[str, Any]) -> str:
    for k in ("remixed_from_video_id", "video_url", "url"):
        val = payload.get(k)
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    for container_key in ("data", "metadata"):
        sub = payload.get(container_key)
        if isinstance(sub, dict):
            for k in ("video_url", "url"):
                val = sub.get(k)
                if isinstance(val, str) and val.startswith(("http://", "https://")):
                    return val
    return ""


def _adaptive_poll_interval(base_interval: float, poll_count: int) -> float:
    if base_interval < 20:
        return base_interval
    return min(max(base_interval, 60.0), 20.0 + (poll_count // 5) * 5.0)


def _needs_portrait_rotation_fix(perf_w: Any, perf_h: Any, cont_w: Any, cont_h: Any) -> bool:
    try:
        pw, ph, cw, ch = int(perf_w), int(perf_h), int(cont_w), int(cont_h)
    except (TypeError, ValueError):
        return False
    if pw <= 0 or ph <= 0 or cw <= 0 or ch <= 0:
        return False
    return pw > ph and ch > cw


def _probe_video_size(path: Path) -> tuple[int | None, int | None]:
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if res.returncode != 0:
            return None, None
        streams = json.loads(res.stdout).get("streams") or []
        if not streams:
            return None, None
        return streams[0].get("width"), streams[0].get("height")
    except Exception:
        return None, None


class AgnesVideoClient:
    """Multi-shot video generator client backed by Agnes AI's v2.5 REST API."""

    def __init__(self, agnes_cfg: dict[str, Any] | None = None, api_key: str | None = None):
        cfg = agnes_cfg or {}
        self.api_key = (api_key if api_key is not None else os.getenv("AGNES_API_KEY", "")).strip()
        self.domain = str(cfg.get("domain", "com")).strip().lower()
        self.root_url = _resolve_root_url(self.domain, str(cfg.get("base_url", "")))
        self.model = str(cfg.get("model", "agnes-video-2.5-flash")).strip()
        self.image_host_model = str(cfg.get("image_host_model", "agnes-image-2.5-flash")).strip()
        self.mode = str(cfg.get("mode", "keyframe")).strip().lower()
        self.size = str(cfg.get("size", "720P")).strip()
        self.clip_duration_sec = int(max(4, min(5, int(cfg.get("clip_duration_sec", 5)))))
        self.max_shots = int(cfg.get("max_shots", 0))
        self.min_submit_interval_sec = float(cfg.get("min_submit_interval_sec", 62.0))
        self.poll_interval_sec = float(cfg.get("poll_interval_sec", 20.0))
        self.poll_timeout_sec = float(cfg.get("poll_timeout_sec", 600.0))
        self.busy_retry_attempts = int(cfg.get("busy_retry_attempts", 4))
        self.busy_retry_delay_sec = float(cfg.get("busy_retry_delay_sec", 30.0))
        self.fix_portrait_rotation = bool(cfg.get("fix_portrait_rotation", True))
        self.fallback_to_local_render = bool(cfg.get("fallback_to_local_render", False))
        self._last_submit_ts: float = 0.0
        self._shots_generated: int = 0
        self._enabled_setting = cfg.get("enabled", "auto")

    @property
    def is_enabled(self) -> bool:
        setting = self._enabled_setting
        if isinstance(setting, bool):
            return setting and bool(self.api_key)
        s = str(setting).strip().lower()
        if s in {"false", "0", "no", "off"}:
            return False
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _wait_submit_slot(self) -> None:
        if self._last_submit_ts <= 0:
            return
        elapsed = time.monotonic() - self._last_submit_ts
        remaining = self.min_submit_interval_sec - elapsed
        if remaining > 0:
            print(f"[agnes] Waiting {remaining:.1f}s for Agnes 1-req/min video submit window...", flush=True)
            time.sleep(remaining)

    def _poll_url(self, video_id: str, style: str) -> str:
        if style == POLL_STYLE_REST:
            return f"{self.root_url}/v1/videos/{video_id}"
        return f"{self.root_url}/agnesapi?video_id={video_id}&model={self.model}"

    def upload_keyframe_image(self, image_path: Path, width: int, height: int) -> str:
        """Host a local keyframe image via /v1/images/generations (with 1h size-checked cache)."""
        size = _media_upload_size(width, height)
        cache_path = image_path.with_name(f"{image_path.name}.agnes.url.json")
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                age = time.time() - float(cached.get("ts", 0))
                if cached.get("url") and cached.get("size") == size and age < _URL_CACHE_MAX_AGE:
                    return str(cached["url"])
            except Exception:
                pass

        data_uri = _path_to_data_uri(image_path)
        payload = {
            "model": self.image_host_model,
            "prompt": "Keep the image exactly as it is",
            "n": 1,
            "size": size,
            "extra_body": {
                "response_format": "url",
                "image": data_uri,
            },
        }
        url = f"{self.root_url}/v1/images/generations"
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=self._headers(), json=payload, timeout=(30, 120))
                if resp.status_code in {401, 403}:
                    code, msg = _extract_error(resp)
                    raise RuntimeError(f"Agnes auth failed ({resp.status_code}): {code} {msg}")
                code, msg = _extract_error(resp)
                if _is_busy_signal(resp.status_code, code) and attempt < 2:
                    time.sleep(self.busy_retry_delay_sec)
                    continue
                resp.raise_for_status()
                items = (resp.json() or {}).get("data") or []
                hosted = str(items[0].get("url") or "").strip() if items else ""
                if hosted.startswith(("http://", "https://")):
                    cache_path.write_text(
                        json.dumps({"url": hosted, "ts": time.time(), "size": size}),
                        encoding="utf-8",
                    )
                    print(f"[agnes] Hosted keyframe ({size}) -> {hosted[:72]}...", flush=True)
                    return hosted
            except RuntimeError:
                raise
            except Exception as exc:
                print(f"[agnes] Keyframe host attempt {attempt + 1}/3 failed: {str(exc)[:140]}", flush=True)
                if attempt < 2:
                    time.sleep(5.0 * (attempt + 1))

        print("[agnes] Falling back to inline data URI for keyframe submission.", flush=True)
        return data_uri

    def build_submit_payload(
        self,
        prompt: str,
        duration_sec: int,
        width: int,
        height: int,
        first_frame_ref: str = "",
        reference_image_refs: list[str] | None = None,
        mode: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Build verified Agnes v2.5 payload (omits aspect_ratio in keyframe mode to prevent HTTP 400)."""
        secs = str(max(4, min(12, int(duration_sec))))
        req_mode = (mode or self.mode or "keyframe").lower()
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "seconds": secs,
            "size": "720P" if self.model.endswith("-flash") else self.size,
        }
        if seed is not None:
            payload["seed"] = int(seed)

        if req_mode == "keyframe" and first_frame_ref:
            payload["mode"] = "keyframe"
            payload["first_frame"] = first_frame_ref
            # Upstream rejects aspect_ratio in keyframe mode (HTTP 400 invalid_request).
        elif req_mode == "reference" and reference_image_refs:
            payload["mode"] = "reference"
            payload["images"] = list(reference_image_refs[:5])
            payload["aspect_ratio"] = _width_height_to_aspect_ratio(width, height)
        elif first_frame_ref and req_mode == "reference":
            payload["mode"] = "reference"
            payload["images"] = [first_frame_ref]
            payload["aspect_ratio"] = _width_height_to_aspect_ratio(width, height)
        else:
            payload["mode"] = "text"
            payload["aspect_ratio"] = _width_height_to_aspect_ratio(width, height)
        return payload

    def submit_video_shot(self, payload: dict[str, Any]) -> str:
        """Submit one shot to POST /v1/videos with raw HTTP logging and busy-track retry on 429/503."""
        url = f"{self.root_url}/v1/videos"
        busy_retries = 0
        for attempt in range(max(1, self.busy_retry_attempts + 2)):
            self._wait_submit_slot()
            self._last_submit_ts = time.monotonic()
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=(15, 60))
            raw_body = (resp.text or "").strip()[:1000]
            print(f"[agnes] POST {url} -> HTTP {resp.status_code} | body={raw_body}", flush=True)
            if resp.status_code == 200:
                body = resp.json() or {}
                video_id = body.get("video_id") or body.get("task_id") or body.get("id")
                if video_id:
                    return str(video_id)
                raise RuntimeError(f"Agnes submit returned HTTP 200 without video_id: {raw_body}")

            code, msg = _extract_error(resp)
            if resp.status_code in {401, 403}:
                raise RuntimeError(f"Agnes auth error (HTTP {resp.status_code}): {raw_body}")
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise RuntimeError(f"Agnes submit rejected (HTTP {resp.status_code}): {raw_body}")

            if _is_busy_signal(resp.status_code, code):
                busy_retries += 1
                if busy_retries > self.busy_retry_attempts:
                    raise RuntimeError(
                        f"Agnes queue busy after {busy_retries} tries (HTTP {resp.status_code}): {raw_body}"
                    )
                wait_s = max(self.busy_retry_delay_sec, 10.0)
                print(
                    f"[agnes] Queue busy (HTTP {resp.status_code} {code}), retry {busy_retries}/{self.busy_retry_attempts} in {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue

            if attempt < 2:
                time.sleep(15.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Agnes submit failed (HTTP {resp.status_code}): {raw_body}")

        raise RuntimeError("Agnes submit exhausted all retries.")

    def poll_video_task(self, video_id: str) -> dict[str, Any]:
        """Dual-track poll (/agnesapi and /v1/videos/{id}) until completed or failed."""
        started = time.monotonic()
        poll_count = 0
        confirmed_style: str | None = None
        last_status = ""
        consecutive_errs = 0

        while True:
            elapsed = time.monotonic() - started
            if elapsed > self.poll_timeout_sec:
                raise TimeoutError(f"Agnes video {video_id[:16]} timed out after {elapsed:.0f}s")

            styles = [confirmed_style] if confirmed_style else [POLL_STYLE_LEGACY, POLL_STYLE_REST]
            resp: requests.Response | None = None
            try:
                for idx, style in enumerate(styles):
                    url = self._poll_url(video_id, style)
                    r = requests.get(url, headers=self._headers(), timeout=(15, 45))
                    resp = r
                    if r.status_code == 401:
                        code, msg = _extract_error(r)
                        raise RuntimeError(f"Agnes poll auth failed (401): {code} {msg}")
                    if r.status_code == 200:
                        confirmed_style = style
                        break
                    if _is_task_not_found(r) and idx < len(styles) - 1:
                        continue
                    break

                assert resp is not None
                if _is_task_not_found(resp):
                    confirmed_style = None
                    poll_count += 1
                    time.sleep(_adaptive_poll_interval(self.poll_interval_sec, poll_count))
                    continue

                resp.raise_for_status()
                result = resp.json() or {}
                status = str(result.get("status") or "")
                progress = result.get("progress", 0)
                poll_count += 1
                consecutive_errs = 0

                if status != last_status:
                    print(f"[agnes] Task {video_id[:14]}... status={status} progress={progress}% ({elapsed:.0f}s)", flush=True)
                    last_status = status

                if status.lower() == "completed":
                    return result
                if status.lower() == "failed":
                    code, msg = _extract_error(result)
                    raise RuntimeError(f"Agnes generation failed: {msg or 'unknown'} (code={code})")
            except RuntimeError:
                raise
            except requests.RequestException as exc:
                consecutive_errs += 1
                if consecutive_errs >= 5:
                    raise RuntimeError(f"Agnes polling failed after 5 consecutive errors: {exc}") from exc

            time.sleep(_adaptive_poll_interval(self.poll_interval_sec, poll_count))

    def download_and_fix_clip(self, result: dict[str, Any], out_path: Path) -> Path:
        """Download completed MP4 and fix upstream 2.5 portrait rotation if detected."""
        video_url = _extract_video_url(result)
        if not video_url:
            raise RuntimeError(f"Agnes completed task missing video URL: {str(result)[:240]}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".download.mp4")
        with requests.get(video_url, stream=True, timeout=(20, 180)) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, out_path)

        if self.fix_portrait_rotation and "2.5" in self.model:
            perf = result.get("perf_params") or {}
            cont_w, cont_h = _probe_video_size(out_path)
            if _needs_portrait_rotation_fix(perf.get("width"), perf.get("height"), cont_w, cont_h):
                rotated = out_path.with_suffix(".rotated.mp4")
                cmd = [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(out_path),
                    "-vf", "transpose=2", "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                    "-an", str(rotated),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
                if proc.returncode == 0 and rotated.exists():
                    os.replace(rotated, out_path)
                    print(f"[agnes] Fixed sideways portrait clip via transpose=2: {out_path.name}", flush=True)
                elif rotated.exists():
                    rotated.unlink()
        return out_path

    def generate_shot(
        self,
        prompt: str,
        out_path: Path,
        width: int = 720,
        height: int = 1280,
        duration_sec: int | None = None,
        keyframe_path: Path | None = None,
        reference_image_paths: list[Path] | None = None,
        seed: int | None = None,
    ) -> Path | None:
        """Generate a single Agnes AI video shot from a locked keyframe image."""
        if not self.is_enabled:
            return None
        if self.max_shots > 0 and self._shots_generated >= self.max_shots:
            return None

        dur = int(duration_sec if duration_sec is not None else self.clip_duration_sec)
        first_ref = ""
        ref_urls: list[str] = []

        if self.mode == "keyframe" and keyframe_path and keyframe_path.exists():
            first_ref = self.upload_keyframe_image(keyframe_path, width, height)
        elif self.mode == "reference" and reference_image_paths:
            for p in reference_image_paths[:5]:
                if p.exists():
                    ref_urls.append(self.upload_keyframe_image(p, width, height))
        elif self.mode == "reference" and keyframe_path and keyframe_path.exists():
            ref_urls.append(self.upload_keyframe_image(keyframe_path, width, height))

        payload = self.build_submit_payload(
            prompt=prompt,
            duration_sec=dur,
            width=width,
            height=height,
            first_frame_ref=first_ref,
            reference_image_refs=ref_urls,
            seed=seed,
        )
        print(
            f"[agnes] Submitting shot ({self.model}, mode={payload['mode']}, {payload['seconds']}s): {out_path.name}",
            flush=True,
        )
        video_id = self.submit_video_shot(payload)
        result = self.poll_video_task(video_id)
        clip = self.download_and_fix_clip(result, out_path)
        self._shots_generated += 1
        print(f"[agnes] Saved moving clip: {clip.name} ({clip.stat().st_size / 1024:.0f} KB)", flush=True)
        return clip
