#!/usr/bin/env python3
"""Diagnostic: compute per-frame features for both recordings and compare
feature distributions at marked drone passes vs ambient.

Shows us what actually separates drone from non-drone frames.
"""

import math
import sys
import os
import numpy as np

SAMPLE_RATE = 8000
FFT_SIZE = 256
FFT_BINS = FFT_SIZE // 2
FRAME_US = FFT_SIZE * 1_000_000 // SAMPLE_RATE

LO_START, LO_END = 4, 32     # 125Hz - 1kHz
HI_START, HI_END = 32, FFT_BINS  # 1kHz - 4kHz

DRONE_REGIONS = [
    (38.89, 39.59), (55.63, 56.63), (58.73, 59.33), (60.44, 61.04),
    (62.84, 64.14), (78.78, 79.58), (81.28, 82.79), (83.69, 84.79),
    (106.34, 107.34), (109.25, 110.15), (112.05, 112.75), (113.76, 114.56),
    (120.47, 122.48), (131.20, 132.40), (140.42, 141.32), (149.04, 150.34),
    (166.28, 166.68), (167.18, 167.28), (167.98, 168.48), (168.98, 169.68),
    (197.75, 199.15), (227.21, 228.01), (234.93, 236.53),
]


def load_raw(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return np.frombuffer(data[:n * 4], dtype=np.int32).copy()


def process_fft_frame(samples_256):
    s16 = (samples_256 >> 8).astype(np.int16)
    spectrum = np.fft.rfft(s16.astype(np.float64), n=FFT_SIZE)
    mags = np.zeros(FFT_BINS, dtype=np.int32)
    for i in range(FFT_BINS):
        r, im = int(spectrum[i].real), int(spectrum[i].imag)
        mags[i] = int(math.sqrt(r * r + im * im))
    return mags


def compute_features(samples):
    """Compute per-frame features. Returns arrays of frame-level metrics."""
    n_frames = len(samples) // FFT_SIZE
    times = np.zeros(n_frames)
    loud_raw_arr = np.zeros(n_frames, dtype=np.int64)
    loud_fast_arr = np.zeros(n_frames, dtype=np.int64)
    loud_slow_arr = np.zeros(n_frames, dtype=np.int64)
    band_ratio_arr = np.zeros(n_frames)
    loud_ratio_arr = np.zeros(n_frames)

    bins_smoothed = np.zeros(FFT_BINS, dtype=np.int64)
    loud_fast = 0
    loud_slow = 0

    for fi in range(n_frames):
        start = fi * FFT_SIZE
        frame = samples[start:start + FFT_SIZE]
        times[fi] = fi * FFT_SIZE / SAMPLE_RATE

        bins_raw = process_fft_frame(frame)
        for i in range(FFT_BINS):
            bins_smoothed[i] = (bins_smoothed[i] * 75 + int(bins_raw[i]) * 25) // 100

        lo = int(np.sum(bins_smoothed[LO_START:LO_END]))
        hi = int(np.sum(bins_smoothed[HI_START:HI_END]))
        total = lo + hi
        band_ratio_arr[fi] = (hi * 100 / total) if total > 0 else 0

        loud_raw = int(np.sum(np.abs(frame.astype(np.int64)))) // FFT_SIZE
        loud_raw_arr[fi] = loud_raw
        loud_fast = (loud_fast * 75 + loud_raw * 25) // 100
        loud_slow = (loud_slow * 990 + loud_raw * 10) // 1000
        loud_fast_arr[fi] = loud_fast
        loud_slow_arr[fi] = loud_slow
        loud_ratio_arr[fi] = loud_fast / loud_slow if loud_slow > 0 else 0

    return times, loud_raw_arr, loud_fast_arr, loud_slow_arr, band_ratio_arr, loud_ratio_arr


def frame_in_region(t, regions):
    for rs, re in regions:
        if rs <= t <= re:
            return True
    return False


def percentiles(arr, label):
    pcts = [5, 25, 50, 75, 95]
    vals = np.percentile(arr, pcts)
    parts = [f"p{p}={v:.1f}" for p, v in zip(pcts, vals)]
    return f"  {label}: {', '.join(parts)}"


def main():
    samples_dir = os.path.join(os.path.dirname(__file__), "..", "samples")
    ambient = load_raw(os.path.join(samples_dir, "ambient.dat"))
    drone = load_raw(os.path.join(samples_dir, "drone1.dat"))

    print("Computing features for ambient...", file=sys.stderr)
    a_times, a_loud_raw, a_loud_fast, a_loud_slow, a_band, a_ratio = compute_features(ambient)

    print("Computing features for drone...", file=sys.stderr)
    d_times, d_loud_raw, d_loud_fast, d_loud_slow, d_band, d_ratio = compute_features(drone)

    # Split drone frames into "pass" and "non-pass"
    # Use a wider window (+/- 1s) for pass frames to capture the rise/fall
    is_pass = np.array([frame_in_region(t, [(rs-1, re+1) for rs, re in DRONE_REGIONS])
                        for t in d_times])
    d_pass_band = d_band[is_pass]
    d_pass_ratio = d_ratio[is_pass]
    d_pass_loud_fast = d_loud_fast[is_pass]
    d_nopass_band = d_band[~is_pass]
    d_nopass_ratio = d_ratio[~is_pass]
    d_nopass_loud_fast = d_loud_fast[~is_pass]

    # Skip first 5s for EMA warmup
    warmup = int(5.0 / (FFT_SIZE / SAMPLE_RATE))
    a_band_w = a_band[warmup:]
    a_ratio_w = a_ratio[warmup:]

    print(f"\n{'='*70}")
    print(f"FEATURE DISTRIBUTIONS (after 5s warmup)")
    print(f"{'='*70}")

    print(f"\nBand ratio (hi_energy*100/total, higher=more broadband):")
    print(percentiles(a_band_w, "ambient     "))
    print(percentiles(d_nopass_band, "drone quiet "))
    print(percentiles(d_pass_band, "drone PASS  "))

    print(f"\nLoudness ratio (fast/slow, higher=louder than baseline):")
    print(percentiles(a_ratio_w, "ambient     "))
    print(percentiles(d_nopass_ratio, "drone quiet "))
    print(percentiles(d_pass_ratio, "drone PASS  "))

    print(f"\nRaw loudness:")
    print(percentiles(a_loud_fast[warmup:], "ambient     "))
    print(percentiles(d_loud_fast[~is_pass], "drone quiet "))
    print(percentiles(d_loud_fast[is_pass], "drone PASS  "))

    # What thresholds would separate pass from non-pass?
    print(f"\n{'='*70}")
    print(f"THRESHOLD ANALYSIS")
    print(f"{'='*70}")

    for thresh_name, pass_vals, quiet_vals, ambient_vals in [
        ("band_ratio", d_pass_band, d_nopass_band, a_band_w),
        ("loud_ratio", d_pass_ratio, d_nopass_ratio, a_ratio_w),
    ]:
        print(f"\n{thresh_name}:")
        for t in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 10.0] if "loud" in thresh_name else [25, 30, 35, 40, 45, 50, 55, 60]:
            pass_above = np.mean(pass_vals >= t) * 100
            quiet_above = np.mean(quiet_vals >= t) * 100
            amb_above = np.mean(ambient_vals >= t) * 100
            print(f"  >={t:5.1f}: pass={pass_above:5.1f}%  quiet={quiet_above:5.1f}%  ambient={amb_above:5.1f}%")

    # Combined conditions
    print(f"\n{'='*70}")
    print(f"COMBINED CONDITIONS (band_ratio AND loud_ratio)")
    print(f"{'='*70}")
    for br_t in [0, 30, 40, 50]:
        for lr_t in [2.0, 3.0, 5.0, 8.0]:
            pass_pct = np.mean((d_pass_band >= br_t) & (d_pass_ratio >= lr_t)) * 100
            quiet_pct = np.mean((d_nopass_band >= br_t) & (d_nopass_ratio >= lr_t)) * 100
            amb_pct = np.mean((a_band_w >= br_t) & (a_ratio_w >= lr_t)) * 100
            if pass_pct > 10 or quiet_pct > 1 or amb_pct > 1:
                print(f"  br>={br_t:2d} lr>={lr_t:.1f}: pass={pass_pct:5.1f}%  quiet={quiet_pct:5.1f}%  ambient={amb_pct:5.1f}%")


if __name__ == "__main__":
    main()
