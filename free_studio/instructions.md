# Free AI Video Studio Pipeline (`free_studio/`)

A modular, **100% FREE, open-source**, zero-paid-API **9:16 vertical (1080x1920)** YouTube Shorts automation pipeline in Python.

## Strict Audio-First Architecture

1. **Script -> `scenes.json`**: Break the script into short 1-sentence scenes with:
   - `scene_id` (e.g., `"scene_01"`)
   - `narration_text` (short punchy spoken line in Hindi/English/Marathi)
   - `visual_prompt` (vivid 3D/anime scene description)
   - `animation_type` (`"talking"`, `"action"`, or `"broll"`)
   - `sfx_tag` (`"boom"`, `"whoosh"`, `"rain"`, `"notification"`, `"riser"`, `"pop"`, or `"none"`)
2. **Generate Audio FIRST (`generate_audio.py`)**:
   - Uses **ONE fixed voice ID** across the entire video (default: `rany2/edge-tts` `hi-IN-MadhurNeural`).
   - Trims dead air > `0.35s` via `WyattBlue/auto-editor` (if installed) or FFmpeg `silenceremove`.
   - Measures each clip's **exact** duration via `ffprobe` (never hardcoded!).
3. **Optional BGM & SFX (`generate_sfx_hook.py`)**:
   - Uses local copyright-free files in `../assets/sfx/` and `../assets/bgm/` by default.
   - Optional GPU hook for `facebookresearch/audiocraft` (MusicGen/AudioGen) when installed.
4. **Match Visuals Strictly to Audio (`animate_hook.py`)**:
   - If a GPU-rendered clip exists at `clips/<scene_id>.mp4` (from `Wan-Video/Wan2.1`, `Lightricks/LTX-Video`, `THUDM/CogVideo`, `TMElyralab/MuseTalk`, `KwaiVGI/LivePortrait`, or `Zejun-Yang/AniPortrait`), trims or loops it to **exact** `scene_audio_duration`.
   - When running on CPU (no GPU), renders dynamic multi-cut parallax zoom/pan, subtle camera shake, animated rain/dust bokeh overlays, and smooth crossfades (never plain static slideshows).
5. **Audio Mixing (`mix_audio.py`)**:
   - Primary Voiceover: **`0 dB`** (normalized, 100% clear)
   - BGM: **`-20 dB`** (10% volume, emotional/motivational/suspense, gently sidechain-ducked)
   - SFX: **`-15 dB` to `-20 dB`** triggered at exact scene timestamps
   - Outputs `work/mixed_audio.wav` (44.1 kHz stereo).
6. **Viral Subtitles (`render_subtitles.py`)**:
   - Uses exact word-level timestamps from `edge-tts` `WordBoundary`, or optional `m-bain/whisperX` / `faster-whisper` when installed.
   - Burns `.ass` subtitles at `1080x1920`, max **2–4 bold words/line**, lower-third centered, active word highlighted in **YELLOW (`#FFD700`)** with pop-in scale and crisp black outline.
7. **Final Merge & Sync Verification (`main.py`)**:
   - `ffmpeg -y -i temp_video.mp4 -i mixed_audio.wav -c:v libx264 -pix_fmt yuv420p -c:a aac -b:a 192k -shortest final_short.mp4`
   - Automated Python sync check verifies `abs(video_duration - audio_duration) <= 0.1` and prints `PASS` / `FAIL`.

## Open-Source Stack Reference

| Task | CPU Default (Free) | Optional GPU / Colab Upgrade |
| --- | --- | --- |
| TTS / Voice Cloning | `rany2/edge-tts` (single fixed voice ID) | `SWivid/F5-TTS`, `hexgrad/kokoro` |
| BGM & SFX | Bundled `../assets/bgm`, `../assets/sfx` | `facebookresearch/audiocraft` (MusicGen/AudioGen) |
| Image-to-Video Motion | Multi-cut parallax + rain/dust + shake (`FFmpeg` + Pillow/NumPy) | `Wan-Video/Wan2.1`, `Lightricks/LTX-Video`, `THUDM/CogVideo` |
| Talking Lip-Sync | Optional `remotion-dev/remotion` / FFmpeg | `TMElyralab/MuseTalk`, `KwaiVGI/LivePortrait`, `Zejun-Yang/AniPortrait` |
| Silence Removal | FFmpeg `silenceremove` / `WyattBlue/auto-editor` | `WyattBlue/auto-editor` |
| Word Timestamps | `edge-tts` `WordBoundary` | `m-bain/whisperX` / `faster-whisper` |
| Scene Splitting | — | `Breakthrough/PySceneDetect` |
| Final Assembly | `FFmpeg` + Python | `FFmpeg` + Python |

## Quick Start (Local CPU, Free)

```bash
cd free_studio
pip install -r requirements.txt
# System deps: ffmpeg, ffprobe, fonts-noto-core (Devanagari)
python main.py --voice hi-IN-MadhurNeural --mood motivational
```

Output: `free_studio/final_short.mp4` + automated sync check (`PASS`/`FAIL`).

## GPU Workflow (Google Colab T4 Free Tier)

1. Open `colab_gpu_studio.ipynb` in Google Colab (Runtime -> Change runtime type -> **T4 GPU**).
2. Upload your `scenes.json`, voiceover MP3s, and base character images.
3. Run the cells to generate real moving/talking clips (`Wan2.1`, `LivePortrait`, `MuseTalk`, and optional `F5-TTS` voice cloning).
4. Download the generated `clips/*.mp4` into `free_studio/clips/` and run `python main.py` — it automatically picks up your real GPU clips and matches every clip strictly to its exact audio length!
