#!/usr/bin/env python3
"""One-time local helper to generate YT_TOKEN_JSON for GitHub Actions Secrets.

Steps:
1. Go to https://console.cloud.google.com/ -> create a free project.
2. Enable "YouTube Data API v3".
3. Create OAuth 2.0 Client ID -> Application type: Desktop app -> Download JSON as client_secrets.json.
4. Put client_secrets.json next to this script and run: python get_token.py
5. Copy the entire printed JSON (from token.json) into GitHub repo Secret named YT_TOKEN_JSON.
"""
from __future__ import annotations

import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def main() -> int:
    secrets_path = Path("client_secrets.json")
    if not secrets_path.exists():
        print("Error: client_secrets.json not found in this folder.")
        print("Download your OAuth Desktop App JSON from Google Cloud Console and save it as client_secrets.json.")
        return 1

    flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    token_json = creds.to_json()
    Path("token.json").write_text(token_json, encoding="utf-8")
    print("\nSuccess! Saved token.json.")
    print("Now copy the contents of token.json into GitHub -> Settings -> Secrets and variables -> Actions -> YT_TOKEN_JSON.")
    print("IMPORTANT: Do NOT commit client_secrets.json or token.json to GitHub (already in .gitignore).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
