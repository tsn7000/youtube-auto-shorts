"""Multi-part viral YouTube Shorts series planner using Gemini API (with Groq fallback)."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid
from typing import Any

import requests
from google import genai
from google.genai import types

from .config import (
    HISTORY_PATH,
    QUEUE_PATH,
    get_language_label,
    load_json,
    save_json,
)
from .trends import get_trending_signals

VALID_MOTIONS = {
    "zoom_in_fast",
    "zoom_in_slow",
    "zoom_out",
    "pan_left",
    "pan_right",
    "diag_zoom",
}
VALID_SFX = {"boom", "whoosh", "riser", "pop", "none"}
VALID_MOODS = {"motivational", "emotional", "suspense"}


def _extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _build_prompt(
    cfg: dict[str, Any],
    trending_signals: list[str],
    past_topics: list[str],
) -> str:
    ch = cfg["channel"]
    lang_code = ch["language"]
    lang_label = get_language_label(lang_code)
    niche = ch["niche"]
    style = ch["visual_style"]
    min_scenes = ch.get("min_scenes", 12)
    max_scenes = ch.get("max_scenes", 15)
    target_sec = ch.get("target_duration_seconds", 90)
    min_words = int(target_sec * 2.35)
    max_words = int(target_sec * 2.75)

    trends_block = "\n".join(f"- {t}" for t in trending_signals[:12]) or "- Timeless emotional underdog comeback story"
    past_block = "\n".join(f"- {t}" for t in past_topics[-15:]) or "- (none yet)"

    return f"""You are an elite viral YouTube Shorts showrunner and 3D animation director.

Goal: Plan the next HIGH-RETENTION animated YouTube Short series in the niche: "{niche}".
Narration language: {lang_label} (language code: {lang_code}).
Visual style (for EVERY image prompt): {style}

Live trending inspiration signals (adapt the emotion/theme creatively into a timeless story—never report dry news):
{trends_block}

Already used topics (DO NOT repeat these):
{past_block}

Decide autonomously:
1. Choose ONE concept with the highest viral watch-through and share potential.
2. Decide `total_parts`: either 1 (standalone twist story) or 2 or 3 (cliffhanger series). Prefer 2 or 3 parts when the story builds strong suspense/emotion!
3. Define a strict `character_bible` in English describing the main character's exact visual appearance (age, hair, clothes, colors, facial features) so EVERY scene keeps the exact same 3D character!
4. For EACH part:
   - Target duration: ~{target_sec} seconds (around {min_words}–{max_words} spoken words total across all scenes).
   - Include {min_scenes} to {max_scenes} fast-paced scenes (each scene narration = 1–2 punchy sentences, ~5–7 seconds spoken!).
   - Scene 1 MUST be a scroll-stopping HOOK in the first 3 seconds (conflict, mystery, or bold statement) with sfx="boom" and motion="zoom_in_fast".
   - Middle scenes alternate camera motions smoothly so it NEVER feels static or boring.
   - If part_number < total_parts: end with a sharp CLIFFHANGER asking viewers to subscribe/follow for the next part (sfx="riser" or "pop").
   - If part_number == total_parts: deliver a deeply satisfying emotional payoff / moral twist!
   - Every `image_prompt` MUST be in vivid English, include the exact `character_bible` look, describe lighting, camera angle, emotion, and setting, and NEVER ask for text/letters inside the image.
   - Hashtag & SEO strategy (YouTube Shorts best practices, NO spam stuffing):
     - `title`: Strong emotional curiosity hook + `#Shorts` (only 1 hashtag in title, under 90 chars).
     - `description`: 1–2 engaging lines + clear Subscribe/Comment CTA + EXACTLY 6–7 targeted hashtags mixing format (`#Shorts`, `#YouTubeShorts`), style (`#3DAnimation`, `#AnimatedStory`), language (`#HindiStories` / `#MarathiStories`), and emotion/niche (`#Motivation`, `#SuccessStory`, `#PlotTwist`, `#LifeLessons`, `#MoralStory`, `#Suspense`).
     - `tags`: 12–15 searchable phrases (no `#` symbol) mixing Hinglish, English, and native queries viewers actually type in India (e.g., "hindi animated story", "3d animation shorts", "motivational story in hindi", "emotional story", "youtube shorts india").

Return ONLY valid JSON with this exact schema:
{{
  "topic": "Short English topic name for deduplication",
  "mood": "motivational | emotional | suspense",
  "total_parts": 2,
  "character_bible": "Exact visual description of the protagonist in English",
  "why_viral": "1 sentence explaining the hook/emotion",
  "parts": [
    {{
      "part_number": 1,
      "title": "Catchy clickable YouTube title under 90 chars with #Shorts",
      "description": "Engaging hook + CTA + exactly 6-7 targeted hashtags including #Shorts #3DAnimation #HindiStories",
      "tags": ["hindi animated story", "3d animation shorts", "motivational story in hindi", "youtube shorts india", "shorts"],
      "scenes": [
        {{
          "narration": "Short punchy spoken line in {lang_label}",
          "image_prompt": "Vivid English 3D Pixar-style vertical portrait scene prompt using character_bible",
          "motion": "zoom_in_fast | zoom_in_slow | zoom_out | pan_left | pan_right | diag_zoom",
          "sfx": "boom | whoosh | riser | pop | none"
        }}
      ]
    }}
  ]
}}"""


def _call_gemini(prompt: str, cfg: dict[str, Any]) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    models = cfg.get("gemini", {}).get("models", ["gemini-3.8-flash", "gemini-3.5-flash-lite"])
    last_err: Exception | None = None

    for model_name in models:
        try:
            print(f"[planner] Calling Gemini model: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.85,
                ),
            )
            if not response.text:
                raise RuntimeError(f"Empty response from {model_name}")
            return _extract_json(response.text)
        except Exception as exc:
            last_err = exc
            print(f"[planner] Model {model_name} failed ({exc}); trying fallback...")

    raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")


def _call_groq(prompt: str) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    print("[planner] Falling back to Groq API (llama-3.3-70b-versatile)")
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "temperature": 0.85,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You return only strict valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _extract_json(content)


def _normalize_plan(plan: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    mood = str(plan.get("mood", "motivational")).lower()
    if mood not in VALID_MOODS:
        mood = "motivational"

    style = cfg["channel"]["visual_style"]
    char_bible = str(plan.get("character_bible", "")).strip()
    parts_raw = plan.get("parts") or []
    if not parts_raw:
        raise ValueError("Plan contains no parts.")

    total_parts = len(parts_raw)
    series_id = f"series_{dt.date.today().strftime('%Y%m%d')}_{uuid.uuid4().hex[:6]}"
    today = dt.date.today()

    entries: list[dict[str, Any]] = []
    for idx, part in enumerate(parts_raw, start=1):
        scenes_out: list[dict[str, Any]] = []
        raw_scenes = part.get("scenes") or []
        for s_idx, sc in enumerate(raw_scenes):
            narration = str(sc.get("narration", "")).strip()
            if not narration:
                continue
            img_prompt = str(sc.get("image_prompt", "")).strip()
            if char_bible and char_bible.lower()[:25] not in img_prompt.lower():
                img_prompt = f"{img_prompt}. Main character: {char_bible}"
            if "3d" not in img_prompt.lower():
                img_prompt = f"{style}, {img_prompt}"
            elif "no text" not in img_prompt.lower():
                img_prompt = f"{img_prompt}, no text, no watermark, vertical 9:16"

            motion = str(sc.get("motion", "zoom_in_slow")).strip().lower()
            if motion not in VALID_MOTIONS:
                motion = ["zoom_in_fast", "pan_right", "zoom_out", "pan_left", "diag_zoom"][s_idx % 5]
            if s_idx == 0:
                motion = "zoom_in_fast"

            sfx = str(sc.get("sfx", "whoosh")).strip().lower()
            if sfx not in VALID_SFX:
                sfx = "boom" if s_idx == 0 else "whoosh"

            scenes_out.append(
                {
                    "narration": narration,
                    "image_prompt": img_prompt,
                    "motion": motion,
                    "sfx": sfx,
                }
            )

        if len(scenes_out) < 3:
            raise ValueError(f"Part {idx} has too few valid scenes ({len(scenes_out)}).")

        title = str(part.get("title", f"{plan.get('topic', 'Story')} Part {idx} #Shorts")).strip()
        if "#shorts" not in title.lower() and len(title) <= 91:
            title = f"{title} #Shorts"

        lang_code = cfg["channel"]["language"]
        lang_hashtag = {"hi": "#HindiStories", "mr": "#MarathiStories"}.get(lang_code, "#AnimatedStories")
        mood_hashtag = {
            "motivational": "#Motivation",
            "emotional": "#EmotionalStory",
            "suspense": "#PlotTwist",
        }.get(mood, "#Motivation")
        must_have_hashtags = ["#Shorts", "#3DAnimation", lang_hashtag, mood_hashtag, "#AnimatedStory", "#YouTubeShorts"]

        raw_desc = str(part.get("description", "")).strip()
        found_tags = re.findall(r"#[A-Za-z0-9_]+", raw_desc)
        # Strip inline hashtags block and rebuild a clean 6-7 hashtag footer
        desc_body = re.sub(r"(?:\s*#[A-Za-z0-9_]+)+\s*$", "", raw_desc).strip()
        merged_hash: list[str] = []
        seen_lower: set[str] = set()
        for h in must_have_hashtags + found_tags:
            hl = h.lower()
            if hl not in seen_lower:
                merged_hash.append(h)
                seen_lower.add(hl)
            if len(merged_hash) >= 7:
                break
        final_desc = f"{desc_body}\n\n{' '.join(merged_hash)}" if desc_body else " ".join(merged_hash)

        raw_tags = part.get("tags") or []
        if not isinstance(raw_tags, list):
            raw_tags = []
        default_seo_tags = (
            [
                "hindi animated story",
                "3d animation shorts",
                "motivational story in hindi",
                "emotional story hindi",
                "youtube shorts india",
                "pixar style animation",
                "life lessons",
                "shorts",
            ]
            if lang_code == "hi"
            else [
                "animated story",
                "3d animation shorts",
                "motivational story",
                "youtube shorts india",
                "pixar style animation",
                "shorts",
            ]
        )
        final_tags: list[str] = []
        seen_t: set[str] = set()
        for t in raw_tags + default_seo_tags:
            clean_t = str(t).strip().lstrip("#")
            if clean_t and clean_t.lower() not in seen_t:
                final_tags.append(clean_t[:30])
                seen_t.add(clean_t.lower())
            if len(final_tags) >= 15:
                break

        entries.append(
            {
                "series_id": series_id,
                "topic": str(plan.get("topic", "Untitled Story")).strip(),
                "why_viral": str(plan.get("why_viral", "")).strip(),
                "character_bible": char_bible,
                "language": lang_code,
                "mood": mood,
                "total_parts": total_parts,
                "part_number": int(part.get("part_number", idx)),
                "status": "pending",
                "scheduled_date": (today + dt.timedelta(days=idx - 1)).isoformat(),
                "title": title[:100],
                "description": final_desc,
                "tags": final_tags,
                "scenes": scenes_out,
            }
        )
    return entries


def create_new_series(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    history = load_json(HISTORY_PATH, [])
    past_topics = [h.get("topic", "") for h in history if h.get("topic")]
    geo = cfg["channel"].get("country_code", "IN")
    trends = get_trending_signals(geo=geo)
    print(f"[planner] Fetched {len(trends)} trending signals for {geo}.")

    prompt = _build_prompt(cfg, trends, past_topics)
    try:
        raw_plan = _call_gemini(prompt, cfg)
    except Exception as gemini_err:
        print(f"[planner] Gemini unavailable: {gemini_err}")
        if os.getenv("GROQ_API_KEY", "").strip():
            raw_plan = _call_groq(prompt)
        else:
            raise

    entries = _normalize_plan(raw_plan, cfg)
    queue = load_json(QUEUE_PATH, [])
    queue.extend(entries)
    save_json(QUEUE_PATH, queue)
    print(f"[planner] Queued new {len(entries)}-part series: {entries[0]['topic']}")
    return entries


def get_next_pending_item(cfg: dict[str, Any], force_new: bool = False) -> dict[str, Any]:
    queue = load_json(QUEUE_PATH, [])
    if not force_new:
        pending = [item for item in queue if item.get("status") == "pending"]
        if pending:
            # Respect series order first, then scheduled date
            pending.sort(key=lambda x: (x.get("scheduled_date", "9999-99-99"), x.get("part_number", 1)))
            return pending[0]

    # Queue is empty (or force_new requested) -> plan a fresh viral series
    created = create_new_series(cfg)
    return created[0]


def mark_item_uploaded(series_id: str, part_number: int, video_id: str) -> None:
    queue = load_json(QUEUE_PATH, [])
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    topic = None
    for item in queue:
        if item.get("series_id") == series_id and int(item.get("part_number", 0)) == int(part_number):
            item["status"] = "uploaded"
            item["video_id"] = video_id
            item["youtube_url"] = f"https://youtube.com/shorts/{video_id}"
            item["uploaded_at"] = now_iso
            topic = item.get("topic")
    save_json(QUEUE_PATH, queue)

    # Once every part of a series is uploaded, log it in history.json so topics never repeat
    series_items = [x for x in queue if x.get("series_id") == series_id]
    if series_items and all(x.get("status") == "uploaded" for x in series_items):
        history = load_json(HISTORY_PATH, [])
        if not any(h.get("series_id") == series_id for h in history):
            history.append(
                {
                    "series_id": series_id,
                    "topic": topic or series_items[0].get("topic", ""),
                    "total_parts": len(series_items),
                    "completed_at": now_iso,
                }
            )
            save_json(HISTORY_PATH, history)
