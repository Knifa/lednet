#!/usr/bin/env python3
"""Analyze a raw mic recording using the same DSP pipeline as the ESP32 firmware.

Usage:
    ./mic-analyze.py <recording.raw> [--mark START-END ...] [--gain GAIN]

Reads int32 samples at 8kHz mono (as captured by mic-record.py).
Replicates the firmware's peak-detector drone detection pipeline and plots:
  1. Waveform
  2. Smoothed loudness + trough tracker + floor
  3. Peak prominence (peak/trough ratio)
  4. Detection events

Optional --mark arguments highlight time regions (e.g. --mark 2.5-4.0 --mark 7-9).
"""

import argparse
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Match firmware constants
SAMPLE_RATE = 8000
BUFFER_SIZE = 64
FFT_SIZE = 256
MIC_GAIN = 10
MAX_24BIT = (1 << 23) - 1
MIN_24BIT = -(1 << 23)

# Peak-detector tunables (keep in sync with mic.cpp)
SMOOTH_ALPHA = 90
MIN_LOUDNESS = 100_000
PROMINENCE = 1.5  # = PROMINENCE_NUM / PROMINENCE_DEN = 3/2
TROUGH_ALPHA = 98
COOLDOWN_FRAMES = 60

# Frame period
FRAME_S = FFT_SIZE / SAMPLE_RATE


def load_raw(path, gain):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    samples = np.frombuffer(data[:n * 4], dtype=np.int32).copy()
    if gain != MIC_GAIN:
        samples = samples // MIC_GAIN
        samples = np.clip(samples * gain, MIN_24BIT, MAX_24BIT).astype(np.int32)
    return samples


def analyze(samples):
    n_frames = len(samples) // FFT_SIZE
    if n_frames == 0:
        print("Recording too short for analysis", file=sys.stderr)
        sys.exit(1)

    times = np.zeros(n_frames)
    loud_raw_arr = np.zeros(n_frames, dtype=np.int64)
    loud_smooth_arr = np.zeros(n_frames, dtype=np.int64)
    trough_arr = np.zeros(n_frames, dtype=np.int64)
    ratio_arr = np.zeros(n_frames)
    events = []  # list of frame indices where trigger fires

    loud_smooth = 0
    loud_prev = 0
    trough = 0
    frames_since = 1000

    for fi in range(n_frames):
        start = fi * FFT_SIZE
        frame = samples[start:start + FFT_SIZE]
        times[fi] = fi * FRAME_S

        loud_raw = int(np.sum(np.abs(frame.astype(np.int64)))) // FFT_SIZE
        loud_raw_arr[fi] = loud_raw
        loud_smooth = (loud_smooth * SMOOTH_ALPHA + loud_raw * (100 - SMOOTH_ALPHA)) // 100
        loud_smooth_arr[fi] = loud_smooth

        if loud_smooth < trough or trough == 0:
            trough = loud_smooth
        else:
            trough = (trough * TROUGH_ALPHA + loud_smooth * (100 - TROUGH_ALPHA)) // 100
        trough_arr[fi] = trough

        ratio = loud_smooth / trough if trough > 0 else 0
        ratio_arr[fi] = ratio

        frames_since += 1

        # Peak detection
        if loud_smooth < loud_prev and loud_prev > 0:
            peak = loud_prev
            prom = peak / trough if trough > 0 else 0
            if (peak >= MIN_LOUDNESS
                    and prom >= PROMINENCE
                    and frames_since >= COOLDOWN_FRAMES):
                events.append(fi)
                frames_since = 0

        loud_prev = loud_smooth

    return times, loud_raw_arr, loud_smooth_arr, trough_arr, ratio_arr, events


def plot(samples, times, loud_raw, loud_smooth, trough, ratio, events, marks):
    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    fig.suptitle("Drone Detection Analysis (Peak Detector)", fontsize=14)

    sample_times = np.arange(len(samples)) / SAMPLE_RATE

    for ax in axes:
        for (t0, t1) in marks:
            ax.axvspan(t0, t1, alpha=0.15, color="red")

    # Panel 1: Waveform
    ax = axes[0]
    ax.plot(sample_times, samples, linewidth=0.3, color="steelblue")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    ax.set_ylim(-MAX_24BIT, MAX_24BIT)

    # Panel 2: Loudness + trough + floor
    ax = axes[1]
    ax.plot(times, loud_smooth, label="smoothed loudness", color="orange", linewidth=1)
    ax.plot(times, trough, label="trough", color="blue", linewidth=1, alpha=0.7)
    ax.axhline(MIN_LOUDNESS, color="red", linestyle="--", linewidth=1,
               label=f"floor ({MIN_LOUDNESS//1000}k)")
    # Mark trigger events
    for fi in events:
        ax.axvline(times[fi], color="red", linewidth=1.5, alpha=0.7)
    ax.set_ylabel("Loudness")
    ax.set_title("Smoothed Loudness + Trough Tracker")
    ax.legend(loc="upper right", fontsize=8)

    # Panel 3: Prominence ratio
    ax = axes[2]
    ax.plot(times, ratio, color="green", linewidth=1)
    ax.axhline(PROMINENCE, color="red", linestyle="--", linewidth=1,
               label=f"prominence threshold ({PROMINENCE}x)")
    for fi in events:
        ax.axvline(times[fi], color="red", linewidth=1.5, alpha=0.7)
    ax.set_ylabel("Peak/Trough ratio")
    ax.set_title("Prominence (instantaneous loudness / trough)")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Analyze mic recording for drone detection")
    parser.add_argument("recording", help="Raw PCM file (int32, 8kHz, mono)")
    parser.add_argument("--mark", action="append", default=[],
                        help="Mark a time region as drone, e.g. --mark 2.5-4.0")
    parser.add_argument("--gain", type=int, default=MIC_GAIN,
                        help=f"Mic gain override (default: {MIC_GAIN}, matching firmware)")
    args = parser.parse_args()

    marks = []
    for m in args.mark:
        parts = m.split("-")
        if len(parts) == 2:
            marks.append((float(parts[0]), float(parts[1])))
        else:
            print(f"Invalid mark format: {m} (expected START-END)", file=sys.stderr)
            sys.exit(1)

    samples = load_raw(args.recording, args.gain)
    duration = len(samples) / SAMPLE_RATE
    print(f"Loaded {len(samples)} samples ({duration:.1f}s)", file=sys.stderr)

    times, loud_raw, loud_smooth, trough, ratio, events = analyze(samples)
    print(f"Detected {len(events)} events", file=sys.stderr)
    for fi in events:
        print(f"  {times[fi]:.2f}s  loud={loud_smooth[fi]}  trough={trough[fi]}  "
              f"ratio={ratio[fi]:.2f}", file=sys.stderr)

    plot(samples, times, loud_raw, loud_smooth, trough, ratio, events, marks)


if __name__ == "__main__":
    main()
