#!/usr/bin/env python3
"""
Static painting + bottom-right audio pulse, drawn entirely in code.

The pulse matches the reference proportions:
  - about 88 thin vertical bars
  - strip width  = 25% of frame width
  - right margin = 4.5% of frame width
  - baseline     = 6.5% of frame height above the bottom
  - max bar      = about 3% of frame height
  - off-white bars + faint baseline dots, no box / pill / neon glow

Bar heights come from the actual audio spectrum (log-frequency bands,
attack/release smoothing), so the pulse follows Henry's real track.
With no --audio, a gentle synthetic piano-like demo tone is generated
only to prove the animation.
"""

import argparse
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SR = 48000
FPS = 30
BARS = 88


def synth_demo_audio(seconds: float) -> np.ndarray:
    """Gentle piano-like arpeggio (harmonics + exponential decay), stereo float."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    # Slow classical-feeling progression: Am - F - C - G, arpeggiated.
    chords = [
        [220.00, 261.63, 329.63, 440.00],
        [174.61, 220.00, 261.63, 349.23],
        [196.00, 261.63, 329.63, 392.00],
        [196.00, 246.94, 293.66, 392.00],
    ]
    step = 0.62  # seconds between notes
    k = 0
    start = 0.15
    while start < seconds - 0.2:
        freq = chords[(k // 4) % len(chords)][k % 4]
        i0 = int(start * SR)
        dur = min(2.4, seconds - start)
        m = int(dur * SR)
        tt = np.arange(m) / SR
        env = np.exp(-2.6 * tt) * (1 - np.exp(-90 * tt))
        tone = (
            np.sin(2 * np.pi * freq * tt)
            + 0.45 * np.sin(2 * np.pi * freq * 2 * tt) * np.exp(-1.5 * tt)
            + 0.18 * np.sin(2 * np.pi * freq * 3 * tt) * np.exp(-3.0 * tt)
            + 0.10 * np.sin(2 * np.pi * freq * 4 * tt) * np.exp(-3.6 * tt)
            + 0.06 * np.sin(2 * np.pi * freq * 6 * tt) * np.exp(-4.5 * tt)
        ) * env * 0.30
        pan = 0.5 + 0.22 * math.sin(k * 1.7)
        out[i0:i0 + m, 0] += tone * (1 - pan * 0.5)
        out[i0:i0 + m, 1] += tone * (0.5 + pan * 0.5)
        # soft low root under each chord change
        if k % 4 == 0:
            root = chords[(k // 4) % len(chords)][0] / 2
            low = np.sin(2 * np.pi * root * tt) * np.exp(-1.1 * tt) * env * 0.16
            out[i0:i0 + m, 0] += low
            out[i0:i0 + m, 1] += low
        start += step
        k += 1
    # gentle fade in/out, peak-normalise to -3 dBFS
    fade = int(0.4 * SR)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    peak = np.max(np.abs(out)) or 1.0
    return out / peak * 0.71


def load_audio(path: Path, seconds: float | None) -> np.ndarray:
    """Decode any audio file to stereo float via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(path)]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-ac", "2", "-ar", str(SR), "-f", "wav", str(tmp_path)]
    subprocess.run(cmd, check=True)
    with wave.open(str(tmp_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        ch, width = wf.getnchannels(), wf.getsampwidth()
    tmp_path.unlink(missing_ok=True)
    dtype = {2: np.int16, 4: np.int32}[width]
    data = np.frombuffer(frames, dtype=dtype).astype(np.float64)
    data = data.reshape(-1, ch) / float(np.iinfo(dtype).max)
    if ch == 1:
        data = np.repeat(data, 2, axis=1)
    return data[:, :2]


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = np.clip(audio, -1, 1)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def spectrum_bars(audio: np.ndarray, frames: int) -> np.ndarray:
    """Per-frame bar heights in 0..1 from log-frequency FFT bands."""
    mono = audio.mean(axis=1)
    hop = SR // FPS
    win = 4096
    window = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / SR)
    # Cap the top band near where piano/strings still carry energy, so the
    # right half of the strip lives instead of sitting as flat dots.
    edges = np.geomspace(50, 3200, BARS + 1)
    band_idx = [
        np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
        for i in range(BARS)
    ]
    raw = np.zeros((frames, BARS))
    padded = np.concatenate([np.zeros(win // 2), mono, np.zeros(win)])
    for f in range(frames):
        center = f * hop + win // 2
        seg = padded[center - win // 2:center + win // 2]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        mag = np.abs(np.fft.rfft(seg * window))
        for i, idx in enumerate(band_idx):
            raw[f, i] = mag[idx].mean() if len(idx) else 0.0
    # dB-ish compression + normalise by a high percentile (not the peak,
    # so one loud note does not flatten everything else)
    vals = np.log1p(raw * 40)
    # Spectral-tilt compensation: high bands are naturally quieter in
    # classical music, so lift them progressively toward the right.
    vals = vals * np.linspace(0.85, 2.1, BARS)[None, :]
    scale = np.percentile(vals, 98.5) or 1.0
    vals = np.clip(vals / scale, 0, 1) ** 1.25
    # spatial smoothing so neighbouring bars form soft hills, not spikes
    kernel = np.array([0.22, 0.56, 0.22])
    vals = np.apply_along_axis(
        lambda row: np.convolve(np.pad(row, 1, mode="edge"), kernel, mode="valid"),
        1, vals,
    )
    # temporal attack/release: rise fast, fall gently (classical, not EDM)
    smooth = np.zeros_like(vals)
    prev = np.zeros(BARS)
    for f in range(frames):
        rise = vals[f] > prev
        prev = np.where(rise, prev * 0.35 + vals[f] * 0.65,
                        prev * 0.78 + vals[f] * 0.22)
        smooth[f] = prev
    return smooth


def draw_pulse(base: Image.Image, heights: np.ndarray) -> Image.Image:
    w, h = base.size
    strip_w = int(w * 0.25)
    right_margin = int(w * 0.045)
    x0 = w - right_margin - strip_w
    baseline = int(h * (1 - 0.065))
    max_bar = h * 0.031
    spacing = strip_w / BARS

    # Draw only the strip region (fast enough for a 60-minute render).
    pad = 12
    rx0, ry0 = x0 - pad, int(baseline - max_bar - pad)
    rx1, ry1 = x0 + strip_w + pad, baseline + pad
    overlay = Image.new("RGBA", (rx1 - rx0, ry1 - ry0), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    local_base = baseline - ry0
    for i in range(BARS):
        x = pad + (i + 0.5) * spacing
        # faint baseline dot, always present
        d.ellipse([x - 1.1, local_base - 1.1, x + 1.1, local_base + 1.1],
                  fill=(235, 232, 222, 85))
        bh = 2.0 + heights[i] * max_bar
        alpha = int(120 + 115 * min(1.0, heights[i] * 1.6))
        d.line([x, local_base, x, local_base - bh],
               fill=(242, 239, 230, alpha), width=2)
    # very soft halo only (reference has no strong glow)
    glow = overlay.filter(ImageFilter.GaussianBlur(2.2))
    frame = base.convert("RGBA")
    frame.alpha_composite(glow, (rx0, ry0))
    frame.alpha_composite(overlay, (rx0, ry0))
    return frame.convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--audio", help="Henry's real track; omit for demo tone")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    if args.audio:
        audio = load_audio(Path(args.audio), args.seconds)
    else:
        audio = synth_demo_audio(args.seconds)
    seconds = len(audio) / SR
    frames = int(seconds * FPS)
    audio = audio[:frames * (SR // FPS)]

    base = Image.open(args.image).convert("RGB")
    base = base.resize((args.width, args.height), Image.LANCZOS)
    heights = spectrum_bars(audio, frames)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    write_wav(wav_path, audio)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
        "-shortest", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in range(frames):
            proc.stdin.write(draw_pulse(base, heights[f]).tobytes())
    finally:
        proc.stdin.close()
    proc.wait()
    wav_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        print("ffmpeg failed", file=sys.stderr)
        return proc.returncode
    print(f"wrote {out}  {args.width}x{args.height}  {frames} frames  {seconds:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
