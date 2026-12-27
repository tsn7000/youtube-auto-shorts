"""Generate original, 100% copyright-free cinematic SFX and BGM MP3 assets."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from .config import BGM_DIR, SFX_DIR

SAMPLE_RATE = 44100


def _write_mp3(samples: np.ndarray, out_path: Path, bitrate: str = "128k") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        samples = np.stack([samples, samples], axis=1)
    peak = float(np.max(np.abs(samples)))
    if peak > 0.98:
        samples = samples * (0.95 / peak)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)

    wav_path = out_path.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                str(out_path),
            ],
            check=True,
        )
    finally:
        if wav_path.exists():
            wav_path.unlink()


def _lowpass(sig: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Fast FFT low-pass filter so we don't need scipy."""
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(sig)
    gain = 1.0 / (1.0 + (freqs / max(cutoff_hz, 20.0)) ** 4)
    return np.fft.irfft(spec * gain, n=len(sig))


def _bandpass(sig: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(sig)
    low_g = 1.0 - 1.0 / (1.0 + (freqs / max(low_hz, 20.0)) ** 4)
    high_g = 1.0 / (1.0 + (freqs / max(high_hz, 40.0)) ** 4)
    return np.fft.irfft(spec * low_g * high_g, n=len(sig))


def _make_boom(out_path: Path) -> None:
    dur = 1.35
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    # Pitch drop sub-bass hit (130Hz -> 36Hz)
    freq = 36.0 + 94.0 * np.exp(-t * 9.0)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    sub = np.sin(phase) * np.exp(-t * 2.8)
    # Subtle punch transient
    rng = np.random.default_rng(7)
    punch = _lowpass(rng.normal(0, 1, len(t)), 900.0) * np.exp(-t * 18.0) * 0.45
    # Warm harmonic tail
    tail = 0.25 * np.sin(2 * np.pi * 72.0 * t) * np.exp(-t * 2.1)
    mono = np.tanh((sub * 1.15 + punch + tail) * 1.4) * 0.88
    fade_out = np.clip((dur - t) / 0.15, 0.0, 1.0)
    _write_mp3(mono * fade_out, out_path)


def _make_whoosh(out_path: Path) -> None:
    dur = 0.55
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    rng = np.random.default_rng(19)
    noise = rng.normal(0, 1, len(t))
    # Split into low/mid/high layers swept sequentially for stereo motion
    low = _bandpass(noise, 180, 700)
    mid = _bandpass(noise, 550, 2200)
    high = _bandpass(noise, 1600, 5200)
    p = t / dur
    env = np.sin(np.pi * p) ** 1.6
    w_low = np.clip(1.0 - np.abs(p - 0.28) * 3.0, 0.0, 1.0)
    w_mid = np.clip(1.0 - np.abs(p - 0.52) * 3.0, 0.0, 1.0)
    w_high = np.clip(1.0 - np.abs(p - 0.72) * 3.0, 0.0, 1.0)
    core = (low * w_low * 1.1 + mid * w_mid * 1.0 + high * w_high * 0.75) * env
    # Subtle left->right pan
    pan = np.linspace(-0.45, 0.45, len(t))
    left = core * (0.75 - pan * 0.45) * 1.1
    right = core * (0.75 + pan * 0.45) * 1.1
    _write_mp3(np.stack([left, right], axis=1), out_path)


def _make_riser(out_path: Path) -> None:
    dur = 2.0
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    p = t / dur
    # Rising tonal sweep + airy noise build
    f1 = 110.0 * (2.0 ** (p * 2.2))
    f2 = 165.0 * (2.0 ** (p * 2.2))
    tone = (
        0.5 * np.sin(2 * np.pi * np.cumsum(f1) / SAMPLE_RATE)
        + 0.35 * np.sin(2 * np.pi * np.cumsum(f2) / SAMPLE_RATE)
    )
    rng = np.random.default_rng(31)
    air = _bandpass(rng.normal(0, 1, len(t)), 700, 5000) * 0.45
    env = (p ** 2.1) * np.clip((dur - t) / 0.08, 0.0, 1.0)
    mono = (tone + air) * env * 0.72
    _write_mp3(mono, out_path)


def _make_pop(out_path: Path) -> None:
    dur = 0.16
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    freq = 620.0 + 360.0 * np.exp(-t * 45.0)
    sig = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * np.exp(-t * 28.0)
    click = np.sin(2 * np.pi * 1650.0 * t) * np.exp(-t * 95.0) * 0.25
    _write_mp3((sig + click) * 0.8, out_path)


def _make_bgm_pad(
    out_path: Path,
    chords_hz: list[list[float]],
    duration_per_chord: float = 4.0,
    pulse_hz: float = 0.0,
    arpeggio: bool = False,
    cutoff_hz: float = 1100.0,
    seed: int = 1,
) -> None:
    n_chord = int(SAMPLE_RATE * duration_per_chord)
    total_n = n_chord * len(chords_hz)
    left = np.zeros(total_n, dtype=np.float32)
    right = np.zeros(total_n, dtype=np.float32)
    t_all = np.arange(total_n, dtype=np.float32) / SAMPLE_RATE

    for idx, chord in enumerate(chords_hz):
        start = idx * n_chord
        end = start + n_chord
        t = np.linspace(0, duration_per_chord, n_chord, endpoint=False)
        # Smooth crossfade envelope per chord
        fade = int(SAMPLE_RATE * 0.55)
        env = np.ones(n_chord, dtype=np.float32)
        env[:fade] = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
        env[-fade:] = np.cos(np.linspace(0, np.pi / 2, fade)) ** 2

        cl = np.zeros(n_chord, dtype=np.float32)
        cr = np.zeros(n_chord, dtype=np.float32)
        for j, f in enumerate(chord):
            detune = 1.003 if j % 2 == 0 else 0.997
            s_l = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2 * t)
            s_r = np.sin(2 * np.pi * f * detune * t) + 0.3 * np.sin(2 * np.pi * f * 2 * detune * t)
            weight = 0.36 if j == 0 else 0.20
            cl += s_l * weight
            cr += s_r * weight

        if arpeggio:
            step_n = int(SAMPLE_RATE * 0.5)
            for s in range(0, n_chord, step_n):
                note_f = chord[(s // step_n) % len(chord)] * 2.0
                nt = np.linspace(0, 0.5, min(step_n, n_chord - s), endpoint=False)
                pluck = np.sin(2 * np.pi * note_f * nt) * np.exp(-nt * 5.2) * 0.14
                cl[s : s + len(pluck)] += pluck * (0.8 if (s // step_n) % 2 == 0 else 1.0)
                cr[s : s + len(pluck)] += pluck * (1.0 if (s // step_n) % 2 == 0 else 0.8)

        left[start:end] += cl * env
        right[start:end] += cr * env

    left = _lowpass(left, cutoff_hz)
    right = _lowpass(right, cutoff_hz)

    if pulse_hz > 0:
        pulse = 0.72 + 0.28 * np.sin(2 * np.pi * pulse_hz * t_all)
        # Subtle deep heartbeat kick on beat
        beat_period = 1.0 / max(pulse_hz, 0.5)
        beat_t = np.mod(t_all, beat_period)
        kick = np.sin(2 * np.pi * (48.0 + 40.0 * np.exp(-beat_t * 14.0)) * beat_t) * np.exp(-beat_t * 6.5) * 0.22
        left = left * pulse + kick
        right = right * pulse + kick

    # Subtle gentle master fade so looping sounds seamless
    fade_edge = int(SAMPLE_RATE * 0.35)
    edge = np.linspace(0.0, 1.0, fade_edge)
    left[:fade_edge] *= edge
    right[:fade_edge] *= edge
    left[-fade_edge:] *= edge[::-1]
    right[-fade_edge:] *= edge[::-1]

    stereo = np.stack([left, right], axis=1)
    stereo = stereo / max(float(np.max(np.abs(stereo))), 1e-6) * 0.65
    _write_mp3(stereo, out_path, bitrate="128k")


def _make_rain(out_path: Path) -> None:
    """Soft stereo monsoon rain ambience loop (4.5s)."""
    dur = 4.5
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    rng_l = np.random.default_rng(101)
    rng_r = np.random.default_rng(202)
    # Pink-ish filtered rain hiss + gentle mid-body
    base_l = _bandpass(rng_l.normal(0, 1, n), 450, 5200) * 0.55 + _lowpass(rng_l.normal(0, 1, n), 1200) * 0.25
    base_r = _bandpass(rng_r.normal(0, 1, n), 450, 5200) * 0.55 + _lowpass(rng_r.normal(0, 1, n), 1200) * 0.25
    # Subtle soft droplets
    for _ in range(28):
        pos = int(rng_l.integers(0, max(1, n - 1800)))
        dt = np.linspace(0, 0.04, 1800, endpoint=False)
        drop = np.sin(2 * np.pi * rng_l.uniform(1600, 3400) * dt) * np.exp(-dt * 95.0) * 0.16
        if rng_l.random() > 0.5:
            base_l[pos : pos + 1800] += drop
        else:
            base_r[pos : pos + 1800] += drop
    fade = np.minimum(np.clip(t / 0.25, 0.0, 1.0), np.clip((dur - t) / 0.35, 0.0, 1.0))
    stereo = np.stack([base_l * fade, base_r * fade], axis=1)
    stereo = stereo / max(float(np.max(np.abs(stereo))), 1e-6) * 0.55
    _write_mp3(stereo, out_path)


def _make_notification(out_path: Path) -> None:
    """Crisp bright two-note smartphone email/message chime."""
    dur = 0.72
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    # E6 -> B6 warm bell chime
    env1 = np.exp(-t * 7.5) * np.clip(t / 0.008, 0.0, 1.0)
    note1 = (np.sin(2 * np.pi * 1318.5 * t) + 0.3 * np.sin(2 * np.pi * 2637.0 * t)) * env1
    t2 = np.maximum(0.0, t - 0.11)
    env2 = np.where(t >= 0.11, np.exp(-t2 * 6.0) * np.clip(t2 / 0.008, 0.0, 1.0), 0.0)
    note2 = (np.sin(2 * np.pi * 1975.5 * t2) + 0.25 * np.sin(2 * np.pi * 3951.0 * t2)) * env2
    sig = (note1 * 0.55 + note2 * 0.75) * np.clip((dur - t) / 0.08, 0.0, 1.0)
    _write_mp3(sig * 0.85, out_path)


def ensure_assets() -> None:
    sfx_builders = {
        SFX_DIR / "boom.mp3": _make_boom,
        SFX_DIR / "whoosh.mp3": _make_whoosh,
        SFX_DIR / "riser.mp3": _make_riser,
        SFX_DIR / "pop.mp3": _make_pop,
        SFX_DIR / "rain.mp3": _make_rain,
        SFX_DIR / "notification.mp3": _make_notification,
    }
    for path, builder in sfx_builders.items():
        if not path.exists():
            builder(path)

    bgm_specs = {
        BGM_DIR / "motivational.mp3": {
            # Cmaj7 - Am7 - Fmaj7 - Gadd9 (uplifting cinematic progression)
            "chords_hz": [
                [130.81, 196.00, 246.94, 329.63],
                [110.00, 164.81, 220.00, 261.63],
                [87.31, 130.81, 174.61, 220.00],
                [98.00, 146.83, 196.00, 293.66],
            ],
            "duration_per_chord": 4.0,
            "pulse_hz": 1.0,
            "arpeggio": True,
            "cutoff_hz": 1500.0,
        },
        BGM_DIR / "emotional.mp3": {
            # Dm - Bb - F - C (warm emotional storytelling)
            "chords_hz": [
                [73.42, 146.83, 174.61, 220.00],
                [58.27, 116.54, 174.61, 233.08],
                [87.31, 130.81, 174.61, 220.00],
                [65.41, 130.81, 164.81, 196.00],
            ],
            "duration_per_chord": 4.5,
            "pulse_hz": 0.0,
            "arpeggio": False,
            "cutoff_hz": 980.0,
        },
        BGM_DIR / "suspense.mp3": {
            # Am - F - Dm - E (moody mystery / cliffhanger)
            "chords_hz": [
                [55.00, 110.00, 130.81, 164.81],
                [43.65, 87.31, 130.81, 174.61],
                [73.42, 110.00, 146.83, 174.61],
                [41.20, 82.41, 123.47, 164.81],
            ],
            "duration_per_chord": 4.0,
            "pulse_hz": 1.25,
            "arpeggio": False,
            "cutoff_hz": 720.0,
        },
    }
    for path, spec in bgm_specs.items():
        if not path.exists():
            _make_bgm_pad(path, **spec)


if __name__ == "__main__":
    ensure_assets()
    print("Generated all SFX and BGM assets successfully.")
