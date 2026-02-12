#!/usr/bin/env python3
"""Automated parameter tuning for drone detection.

Two-phase sweep with multiprocessing.
New approach: peak detection on smoothed loudness signal.
  - Smooth the loudness with a configurable EMA
  - Detect peaks (rising → falling transition)
  - Require peak loudness above absolute floor
  - Require peak prominence (peak / recent trough) above ratio
  - Optional band ratio gate to reject non-broadband peaks

Usage:
    ./tune.py
"""

import math
import sys
import os
import itertools
from multiprocessing import Pool, cpu_count

import numpy as np

SAMPLE_RATE = 8000
FFT_SIZE = 256
FFT_BINS = FFT_SIZE // 2
FRAME_US = FFT_SIZE * 1_000_000 // SAMPLE_RATE  # 32ms

LO_START, LO_END = 4, 32
HI_START, HI_END = 32, FFT_BINS

DRONE_REGIONS = [
    (38.89, 39.59), (55.63, 56.63), (58.73, 59.33), (60.44, 61.04),
    (62.84, 64.14), (78.78, 79.58), (81.28, 82.79), (83.69, 84.79),
    (106.34, 107.34), (109.25, 110.15), (112.05, 112.75), (113.76, 114.56),
    (120.47, 122.48), (131.20, 132.40), (140.42, 141.32), (149.04, 150.34),
    (166.28, 166.68), (167.18, 167.28), (167.98, 168.48), (168.98, 169.68),
    (197.75, 199.15), (227.21, 228.01), (234.93, 236.53),
]

SNIPPET_PAD = 15.0

_snippets = None
_drone = None
_ambient = None


def load_raw(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return np.frombuffer(data[:n * 4], dtype=np.int32).copy()


def extract_snippets(samples, regions, pad):
    snippets = []
    for rs, re in regions:
        s0 = max(0, int((rs - pad) * SAMPLE_RATE))
        s1 = min(len(samples), int((re + pad) * SAMPLE_RATE))
        s0 = (s0 // FFT_SIZE) * FFT_SIZE
        s1 = min(((s1 + FFT_SIZE - 1) // FFT_SIZE) * FFT_SIZE, len(samples))
        snippets.append((samples[s0:s1], (rs - s0 / SAMPLE_RATE, re - s0 / SAMPLE_RATE)))
    return snippets


def process_fft_frame(samples_256):
    s16 = (samples_256 >> 8).astype(np.int16)
    spectrum = np.fft.rfft(s16.astype(np.float64), n=FFT_SIZE)
    mags = np.zeros(FFT_BINS, dtype=np.int32)
    for i in range(FFT_BINS):
        r, im = int(spectrum[i].real), int(spectrum[i].imag)
        mags[i] = int(math.sqrt(r * r + im * im))
    return mags


def run_detection(samples, params):
    smooth_alpha = params["smooth_alpha"]      # loudness smoothing (out of 100)
    min_loudness = params["min_loudness"]       # absolute floor
    prominence = params["prominence"]           # peak / trough ratio
    trough_alpha = params["trough_alpha"]       # trough tracker speed (out of 100)
    cooldown_frames = params["cooldown_frames"]  # min frames between detections
    band_ratio_thresh = params.get("band_ratio_thresh", 0)  # 0 = disabled

    n_frames = len(samples) // FFT_SIZE
    bins_smoothed = np.zeros(FFT_BINS, dtype=np.int64)
    loud_smooth = 0
    loud_prev = 0
    trough = 0
    last_trigger_frame = -1000
    events = []

    for fi in range(n_frames):
        start = fi * FFT_SIZE
        frame = samples[start:start + FFT_SIZE]

        # Optional FFT for band ratio
        if band_ratio_thresh > 0:
            bins_raw = process_fft_frame(frame)
            for i in range(FFT_BINS):
                bins_smoothed[i] = (bins_smoothed[i] * 75 + int(bins_raw[i]) * 25) // 100
            lo = int(np.sum(bins_smoothed[LO_START:LO_END]))
            hi = int(np.sum(bins_smoothed[HI_START:HI_END]))
            total = lo + hi
            band_ok = total > 0 and (hi * 100) // total >= band_ratio_thresh
        else:
            band_ok = True

        # Loudness
        loud_raw = int(np.sum(np.abs(frame.astype(np.int64)))) // FFT_SIZE
        loud_smooth = (loud_smooth * smooth_alpha + loud_raw * (100 - smooth_alpha)) // 100

        # Track trough (running minimum with slow rise)
        if loud_smooth < trough or trough == 0:
            trough = loud_smooth
        else:
            trough = (trough * trough_alpha + loud_smooth * (100 - trough_alpha)) // 100

        # Peak detection: was rising, now falling
        if loud_smooth < loud_prev and loud_prev > 0:
            peak = loud_prev
            prom = peak / trough if trough > 0 else 0
            if (peak >= min_loudness
                    and prom >= prominence
                    and band_ok
                    and fi - last_trigger_frame >= cooldown_frames):
                t = fi * FFT_SIZE / SAMPLE_RATE
                events.append((t - 0.5, t + 0.5))  # nominal 1s event window
                last_trigger_frame = fi

        loud_prev = loud_smooth

    return events


def overlaps(es, ee, rs, re, tol=0.5):
    return es <= re + tol and ee >= rs - tol


def _init_worker(snippets, drone, ambient):
    global _snippets, _drone, _ambient
    _snippets, _drone, _ambient = snippets, drone, ambient


def _eval_phase1(params):
    hits = 0
    for samp, (rs, re) in _snippets:
        for es, ee in run_detection(samp, params):
            if overlaps(es, ee, rs, re):
                hits += 1
                break
    return (params, hits)


def _eval_phase2(params):
    drone_events = run_detection(_drone, params)
    ambient_events = run_detection(_ambient, params)

    region_hit = [False] * len(DRONE_REGIONS)
    drone_tp = 0
    for es, ee in drone_events:
        matched = False
        for ri, (rs, re) in enumerate(DRONE_REGIONS):
            if overlaps(es, ee, rs, re):
                region_hit[ri] = True
                matched = True
        if matched:
            drone_tp += 1

    return {
        "params": params,
        "regions_detected": sum(region_hit),
        "drone_fp": len(drone_events) - drone_tp,
        "ambient_fp": len(ambient_events),
        "total_fp": (len(drone_events) - drone_tp) + len(ambient_events),
    }


def main():
    samples_dir = os.path.join(os.path.dirname(__file__), "..", "samples")
    ambient = load_raw(os.path.join(samples_dir, "ambient.dat"))
    drone = load_raw(os.path.join(samples_dir, "drone1.dat"))
    print(f"Loaded: ambient {len(ambient)/SAMPLE_RATE:.0f}s, drone {len(drone)/SAMPLE_RATE:.0f}s, "
          f"{len(DRONE_REGIONS)} marks", file=sys.stderr)

    snippets = extract_snippets(drone, DRONE_REGIONS, SNIPPET_PAD)
    snippet_s = sum(len(s[0]) for s in snippets) / SAMPLE_RATE
    print(f"Snippets: {len(snippets)} clips, {snippet_s:.0f}s total", file=sys.stderr)

    configs = [
        {"smooth_alpha": sa, "min_loudness": ml, "prominence": pr,
         "trough_alpha": ta, "cooldown_frames": cd, "band_ratio_thresh": br}
        for sa, ml, pr, ta, cd, br in itertools.product(
            [88, 90, 92, 95],                        # loudness smoothing
            [100_000, 130_000, 160_000, 200_000, 250_000],  # absolute floor
            [1.3, 1.5, 1.8, 2.0, 2.5],              # peak / trough ratio
            [96, 97, 98, 99],                        # trough tracker speed
            [30, 45, 60, 90],                        # cooldown (~1s to 3s)
            [0, 50, 65],                             # band ratio gate (0=off)
        )
    ]

    nproc = cpu_count()
    print(f"\nPhase 1: {len(configs)} configs, {nproc} workers...", file=sys.stderr)

    with Pool(nproc, _init_worker, (snippets, drone, ambient)) as pool:
        phase1 = pool.map(_eval_phase1, configs, chunksize=64)

    n_snip = len(snippets)
    survivors = [(p, h) for p, h in phase1 if h >= n_snip - 5]
    survivors.sort(key=lambda x: -x[1])
    print(f"  {len(survivors)} survive (>= {n_snip-5}/{n_snip} hits)", file=sys.stderr)

    if not survivors:
        survivors = [(p, h) for p, h in phase1 if h >= n_snip // 2]
        survivors.sort(key=lambda x: -x[1])
        print(f"  fallback: {len(survivors)} (>= 50%)", file=sys.stderr)

    if not survivors:
        print("No viable configs found.", file=sys.stderr)
        phase1.sort(key=lambda x: -x[1])
        print("\nBest snippet results:", file=sys.stderr)
        for p, h in phase1[:15]:
            print(f"  {h}/{n_snip}  smooth={p['smooth_alpha']}  floor={p['min_loudness']//1000}k  "
                  f"prom>={p['prominence']}  trough={p['trough_alpha']}  "
                  f"cd={p['cooldown_frames']}  br>={p['band_ratio_thresh']}",
                  file=sys.stderr)
        sys.exit(1)

    print(f"\nPhase 2: {len(survivors)} on full recordings...", file=sys.stderr)

    with Pool(nproc, _init_worker, (snippets, drone, ambient)) as pool:
        results = pool.map(_eval_phase2, [p for p, _ in survivors], chunksize=16)

    n_r = len(DRONE_REGIONS)
    zero_fp = sorted([r for r in results if r["total_fp"] == 0 and r["regions_detected"] > 0],
                     key=lambda r: -r["regions_detected"])
    low_fp = sorted([r for r in results if 0 < r["total_fp"] <= 3 and r["regions_detected"] > 0],
                    key=lambda r: (-r["regions_detected"], r["total_fp"]))
    any_fp = sorted([r for r in results if r["regions_detected"] > 0],
                    key=lambda r: (-r["regions_detected"], r["total_fp"]))

    print(f"\n{'='*120}")
    print(f"RESULTS ({n_r} marked passes)")
    print(f"{'='*120}")

    def fmt(r):
        p = r["params"]
        return (f"  TP={r['regions_detected']:2d}/{n_r}  FP={r['total_fp']:2d} (d={r['drone_fp']} a={r['ambient_fp']})  "
                f"smooth={p['smooth_alpha']}  floor={p['min_loudness']//1000}k  "
                f"prom>={p['prominence']}  trough={p['trough_alpha']}  "
                f"cd={p['cooldown_frames']}  br>={p['band_ratio_thresh']}")

    print(f"\n--- Zero FP ({len(zero_fp)}) ---")
    for r in zero_fp[:15]:
        print(fmt(r))

    print(f"\n--- Low FP <=3 ({len(low_fp)}) ---")
    for r in low_fp[:15]:
        print(fmt(r))

    print(f"\n--- Best overall ({min(15, len(any_fp))}) ---")
    for r in any_fp[:15]:
        print(fmt(r))

    best = (zero_fp[0] if zero_fp else low_fp[0] if low_fp else any_fp[0] if any_fp else None)
    if best:
        p = best["params"]
        print(f"\n{'='*120}")
        print(f"RECOMMENDED: {best['regions_detected']}/{n_r} TP, {best['total_fp']} FP")
        print(f"{'='*120}")
        for k, v in p.items():
            print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
