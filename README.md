# youtube-auto-shorts 🚀

**₹0 (100% Free) Fully Automated AI YouTube Shorts 3D-Style Animation Channel**

He repository tumchya sathi darroj automatic **1 high-retention 3D-style animated YouTube Short** banavte aani upload karte:
- **Autonomous Brain (`src/planner.py`):** Live trending topics (Google Trends RSS + Reddit) fetch karun **Gemini API** (free tier) / optional **Groq API** dwara decide karte ki standalone story banvaychi ka **2–3 Part cliffhanger series**, ani `content_queue.json` + `history.json` madhe memory save thevte.
- **Consistent 3D Visuals (`src/visuals.py`):** Pratyek series sathi fixed `character_bible` vaprun Pollinations.ai (ani optional HuggingFace FLUX fallback) madhun **vertical 9:16 3D Pixar-style scenes** generate karte.
- **Dynamic Camera & FX (`src/renderer.py`):** Zero MoviePy! Direct Pillow/NumPy + FFmpeg rendering — **6 smooth sub-pixel camera motion presets** (`zoom_in_fast`, `zoom_in_slow`, `zoom_out`, `pan_left`, `pan_right`, `diag_zoom`), micro hook shake, glowing drifting bokeh particles, vignette, warm flash hits, aani **smooth `xfade` crossfades**.
- **Voiceover + SFX + Ducked BGM (`src/tts.py`, `src/audio_assets.py`):** `edge-tts` v7 exact `WordBoundary` timing sobat natural Hindi/Marathi/English voice, bundled **100% copyright-free** SFX (`boom`, `whoosh`, `riser`, `pop`) + mood-matched BGM (`motivational`, `emotional`, `suspense`) with **FFmpeg sidechain auto-ducking**.
- **Viral Devanagari Subtitles (`src/subtitles.py`):** `libass` + HarfBuzz shaping vaprun `Noto Sans Devanagari Bold` word-by-word yellow pop-highlight captions (YouTube Shorts UI safe zone madhe!) + `PART 1 / 3` badge.
- **Auto Upload & Memory (`src/upload.py`, `.github/workflows/daily_short.yml`):** Darroj sakali **9:00 AM IST** la run houn YouTube Data API v3 var upload karte aani `content_queue.json` auto-commit karte.

> **Ready on Day 1:** `content_queue.json` madhe ek **3-part Hindi 3D motivational series** aadhipasun pre-seeded aahe! Tyaनंतर system apoaap navin viral series plan kart rahil.

---

## ⚡ Setup (Fakt 1da — ~5 Minutes)

### Step 1: Preview Test (Secrets shivay pan chaltat!)
1. GitHub repo madhe **Actions** tab ughada.
2. **Daily 3D AI YouTube Short** select kara → **Run workflow** var click kara.
3. **`dry_run`: ✅ true** kara aani run kara.
4. Run complete zalyavar khali **Artifacts** madhun `final.mp4` download karun tumcha pahila AI 3D Short bagha!

### Step 2: 2 Free Secrets Add Kara
Repo madhe **Settings → Secrets and variables → Actions → New repository secret**:

| Secret Name | Kutun Milto (Free) |
| --- | --- |
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) varun free API key copy kara (Part 3 nantar navin viral series plan karnyasathi). |
| `YT_TOKEN_JSON` | Google Cloud Console madhe free project banva → **YouTube Data API v3** enable kara → **OAuth 2.0 Client ID (Desktop app)** download kara (`client_secrets.json`) → local PC var `pip install google-auth-oauthlib && python get_token.py` run kara → `token.json` madhla purn JSON ithe paste kara. |
| `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` | **Recommended ₹0 Free 3D Images!** [Cloudflare Dashboard](https://dash.cloudflare.com/) → Workers AI free tier (10,000 neurons/day = darroj 10+ crisp FLUX 3D Pixar images, forever free!). |

**Optional free backup secrets:**
- `POLLINATIONS_API_KEY` — [enter.pollinations.ai](https://enter.pollinations.ai/) varun API key (note: legacy anonymous `image.pollinations.ai` aata HTTP 402 / strict rate-limit dete!).
- `GROQ_API_KEY` — Gemini quota samplyas Llama 3.3 fallback sathi.
- `HF_TOKEN` — HuggingFace Inference API fallback sathi.

> ⚠️ `client_secrets.json` ani `token.json` kadhiच commit karu naka (he `.gitignore` madhe aadhipasun excluded aahet).

### Step 3: Go Public (Ekda Test Zalyavar!)
By default uploads **`unlisted`** jatat (safe testing sathi). Quality आवडली ki:
- Repo **Settings → Secrets and variables → Actions → Variables** madhe **`PRIVACY_STATUS`** = `public` set kara!

---

## 🎛️ Customize Language / Niche / Voice

`config.json` edit kara (kiwa GitHub **Actions → Variables** madhe set kara):

| Variable | Examples |
| --- | --- |
| `VIDEO_LANGUAGE` | `hi` (Hindi), `mr` (Marathi), `en` (English) |
| `VIDEO_NICHE` | `horror suspense stories`, `amazing psychology facts`, `moral Panchatantra stories` |
| `PRIVACY_STATUS` | `unlisted` → `public` |
| `ENABLE_HF_VIDEO` | `true` (optional HuggingFace `vinthony/SadTalker` audio-driven lip-sync hook hero scene sathi — free Space busy aslyas auto-fallback hoto; note: `gradio_client` optional) |

**Supported Built-in Natural Voices (`edge-tts`):**
- Hindi Male: `hi-IN-MadhurNeural` (default)
- Hindi Female: `hi-IN-SwaraNeural`
- Marathi Female: `mr-IN-AarohiNeural`
- Marathi Male: `mr-IN-ManoharNeural`
- English (India) Male: `en-IN-PrabhatNeural`
- English (India) Female Expressive: `en-IN-NeerjaExpressiveNeural`

---

## 🛠️ Local Testing

```bash
pip install -r requirements.txt
# Ubuntu/Debian: sudo apt-get install -y ffmpeg fonts-noto-core
python run.py --dry-run
```

Generated outputs:
- `final.mp4` — Final 1080×1920 30fps Short
- `thumbnail.jpg` — Hero cover frame
- `metadata.json` — Title, description, tags, duration, visual backend used

---

## 📁 Project Structure

```text
├── .github/workflows/daily_short.yml   # Daily 9 AM IST automation + preview artifacts
├── assets/
│   ├── bgm/                            # Original synthesized copyright-free BGM tracks
│   └── sfx/                            # Original synthesized SFX (boom, whoosh, riser, pop)
├── config.json                         # Language, voice, niche, models, video tuning
├── content_queue.json                  # Series memory (pending / uploaded parts)
├── history.json                        # Completed topics (prevents repeats)
├── get_token.py                        # 1-time YouTube OAuth token helper
├── run.py                              # Main pipeline entrypoint
└── src/
    ├── audio_assets.py                 # Procedural SFX & BGM generator
    ├── config.py                       # Config loader & env overrides
    ├── planner.py                      # Autonomous multi-part series planner (Gemini/Groq)
    ├── renderer.py                     # Smooth motion + bokeh + xfade + ducked audio + ASS burn
    ├── subtitles.py                    # Hormozi-style Devanagari/Latin ASS generator
    ├── trends.py                       # Google Trends RSS + Reddit signal fetcher
    ├── tts.py                          # edge-tts v7 WordBoundary synthesis
    ├── upload.py                       # YouTube Data API v3 resumable uploader
    └── visuals.py                      # Pollinations + HF fallback + procedural backdrop
```
