# Moving Character Clips (Google Flow / Colab Hybrid Folder)

Drop moving `.mp4` clips here (downloaded from **Google Flow** `https://flow.google.com/` or **Google Colab T4** `free_studio/colab_gpu_studio.ipynb`):

```
clips/
  one_unlucky_boy/
    part_01/
      scene_01.mp4
      scene_02.mp4
      ...
      scene_10.mp4
    part_02/
      scene_01.mp4
      ...
```

When `run.py` runs for a scene:
- If `scene_XX.mp4` exists, it **automatically**:
  1. Scales/crops it cleanly to `1080x1920` (9:16), `30 fps`, muted
  2. Loops or trims it to match the scene's **exact emotional Hindi voiceover duration** (`ffprobe` sync `PASS`)
  3. Mixes BGM + SFX + burns `#FFD700` Devanagari captions + uploads to YouTube (`Kritelabs`)
- Any scene without an `.mp4` file automatically falls back to the 3D animated camera engine.
