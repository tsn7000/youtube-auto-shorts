"""Fetch live trending topics from Google Trends RSS and Reddit JSON."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

HEADERS = {
    "User-Agent": "youtube-auto-shorts/1.0 (automated topic research; non-commercial)"
}


def fetch_google_trends(geo: str = "IN", limit: int = 12) -> list[str]:
    url = f"https://trends.google.com/trending/rss?geo={geo}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items: list[str] = []
        for item in root.findall(".//item/title"):
            title = (item.text or "").strip()
            if title and title not in items:
                items.append(title)
            if len(items) >= limit:
                break
        return items
    except Exception:
        return []


def fetch_reddit_topics(subreddits: tuple[str, ...] = ("GetMotivated", "todayilearned", "india"), limit: int = 12) -> list[str]:
    topics: list[str] = []
    for sub in subreddits:
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit=8"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            children = resp.json().get("data", {}).get("children", [])
            for child in children:
                data = child.get("data", {})
                if data.get("stickied") or data.get("over_18"):
                    continue
                title = (data.get("title") or "").strip()
                if 15 <= len(title) <= 140 and title not in topics:
                    topics.append(title)
                if len(topics) >= limit:
                    return topics
        except Exception:
            continue
    return topics


def get_trending_signals(geo: str = "IN") -> list[str]:
    trends = fetch_google_trends(geo=geo, limit=10)
    reddit = fetch_reddit_topics(limit=10)
    combined: list[str] = []
    for t in trends + reddit:
        if t not in combined:
            combined.append(t)
    return combined[:18]
