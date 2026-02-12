#!/usr/bin/env python3
"""Train a Conv1D model for drone pass detection and export as TFLite model.

Usage:
    ./train.py              # train + export + validate
    ./train.py --plot       # also show score trace plots
    ./train.py --epochs 500 # more training epochs

Reads all samples/*.dat files, computes log-spaced FFT band energies per frame
(replicating firmware int16 FFT), trains a Conv1D model on a sliding window of
64 frames x N bands, exports as TFLite for esp-tflite-micro.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
except ImportError:
    print("TensorFlow required: pip install tensorflow", file=sys.stderr)
    sys.exit(1)

# ── Constants matching firmware (mic.cpp) ────────────────────────────────────

SAMPLE_RATE = 8000
FRAME_MS = 32
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 256
FRAME_S = FRAME_MS / 1000.0

FFT_BINS = FRAME_SAMPLES // 2   # 128
MIC_GAIN = 10  # settings::MIC_GAIN

# Log-spaced frequency bands (more low-freq resolution where drone motors sit)
NUM_BANDS_REQUESTED = 25
_edges = np.logspace(np.log10(1), np.log10(FFT_BINS), NUM_BANDS_REQUESTED + 1).astype(int)
BAND_EDGES = np.unique(np.clip(_edges, 0, FFT_BINS))
NUM_BANDS = len(BAND_EDGES) - 1

# Center-focused labeling: only label ±PASS_RADIUS seconds around the center
# of each marked region (the actual overhead flyover moment)
PASS_RADIUS = 0.5  # seconds from center → 1.0s total label width

# ── NN architecture ──────────────────────────────────────────────────────────

WINDOW = 64   # frames (~2.048s)

# ── DSP: replicate firmware FFT exactly ──────────────────────────────────────


def load_raw(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return np.frombuffer(data[:n * 4], dtype=np.int32).copy()


def load_regions(path):
    """Load DRONE_REGIONS from a .regions.py file."""
    ns = {}
    exec(Path(path).read_text(), ns)
    return ns.get("DRONE_REGIONS", [])


def compute_band_features(samples):
    """Replicate firmware DSP: int16 FFT -> log-spaced band energies per frame.

    Matches mic.cpp: (sample >> 8) * MIC_GAIN, clamp to 24-bit, then >> 8 for
    int16 FFT input. |re| + |im| magnitude approximation, summed per
    log-spaced band, log1p to compress dynamic range.
    """
    n_frames = len(samples) // FRAME_SAMPLES
    bands_arr = np.zeros((n_frames, NUM_BANDS), dtype=np.float32)

    for fi in range(n_frames):
        start = fi * FRAME_SAMPLES
        frame = samples[start:start + FRAME_SAMPLES].astype(np.int64)

        # Replicate firmware gain + shift
        frame = np.clip((frame >> 8) * MIC_GAIN, -(1 << 23), (1 << 23) - 1)
        frame_i16 = np.clip(frame >> 8, -32768, 32767).astype(np.int16)

        # FFT (replicate int16 FFT behavior using numpy)
        fft_out = np.fft.rfft(frame_i16.astype(np.float64), n=FRAME_SAMPLES)
        # Magnitude approximation: |re| + |im| (matches firmware)
        magnitudes = np.abs(fft_out.real) + np.abs(fft_out.imag)

        # Group into log-spaced bands
        for b in range(NUM_BANDS):
            bands_arr[fi, b] = np.log1p(
                np.sum(magnitudes[BAND_EDGES[b]:BAND_EDGES[b + 1]])
            )

    return bands_arr


def frame_labels(n_frames, regions, pass_radius=PASS_RADIUS):
    """Return per-frame binary labels, labeling only the center of each region.

    Each marked region covers approach + flyover + exit, but the actual overhead
    pass is a brief moment at the center. We label ±pass_radius seconds around
    the center of each region. For very short regions (< 2*pass_radius), we use
    the full region.
    """
    labels = np.zeros(n_frames, dtype=np.float32)
    for rs, re in regions:
        center = (rs + re) / 2.0
        half = min(pass_radius, (re - rs) / 2.0)
        fs = int((center - half) / FRAME_S)
        fe = int((center + half) / FRAME_S) + 1
        labels[max(0, fs):min(n_frames, fe)] = 1.0
    return labels


# ── Dataset construction ─────────────────────────────────────────────────────


def make_windows(bands_arr, label_arr, window=WINDOW):
    """Create sliding window (X, y) pairs from band features.

    Returns X with shape (n_windows, WINDOW, num_bands) for Conv1D input.
    """
    n = len(bands_arr)
    num_bands = bands_arr.shape[1]
    if n < window:
        return np.zeros((0, window, num_bands), dtype=np.float32), np.zeros(0, dtype=np.float32)

    windows = np.lib.stride_tricks.sliding_window_view(bands_arr, window, axis=0)
    # windows shape: (n_windows, NUM_BANDS, window) → transpose to (n_windows, window, NUM_BANDS)
    X = windows.transpose(0, 2, 1)
    y = label_arr[window - 1:]
    return X.copy().astype(np.float32), y.copy()


# ── Training ─────────────────────────────────────────────────────────────────


def build_model(num_bands=NUM_BANDS):
    """Conv1D model: learns spectral-temporal patterns with far fewer params.

    Conv1D scans a kernel over the time axis, learning frequency-band patterns.
    GlobalMaxPooling detects if drone appears anywhere in the window.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(16, kernel_size=8, activation="relu",
                               input_shape=(WINDOW, num_bands)),
        tf.keras.layers.Conv1D(16, kernel_size=4, activation="relu"),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    return model


def train_model(X_train, y_train, X_val, y_val, epochs=300):
    model = build_model()

    # Class weights to handle imbalance
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    class_weight = {0: 1.0, 1: neg_count / max(pos_count, 1)}

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=30, restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=256,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=2,
    )

    return model


# ── TFLite conversion ────────────────────────────────────────────────────────


def convert_to_tflite(model, X_cal):
    """Convert Keras model to int8 quantized TFLite model (float I/O)."""

    def representative_dataset():
        indices = np.random.choice(len(X_cal), min(len(X_cal), 1000), replace=False)
        for i in indices:
            yield [X_cal[i:i+1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset

    return converter.convert()


def tflite_inference_trace(tflite_model, bands_arr):
    """Run TFLite inference over a full band feature trace. Returns per-frame scores."""
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    n_frames = len(bands_arr)
    num_bands = bands_arr.shape[1]
    scores = np.zeros(n_frames, dtype=np.float32)
    ring_buf = np.zeros((WINDOW, num_bands), dtype=np.float32)
    pos = 0
    full = False

    for fi in range(n_frames):
        ring_buf[pos] = bands_arr[fi]
        pos = (pos + 1) % WINDOW
        if not full and pos == 0:
            full = True
        if not full:
            continue

        # Build input in chronological order from ring buffer
        inp = np.zeros((1, WINDOW, num_bands), dtype=np.float32)
        for i in range(WINDOW):
            idx = (pos + i) % WINDOW
            inp[0, i] = ring_buf[idx]

        interpreter.set_tensor(input_detail["index"], inp)
        interpreter.invoke()
        scores[fi] = interpreter.get_tensor(output_detail["index"])[0][0]

    return scores


# ── Validation ───────────────────────────────────────────────────────────────


def evaluate(scores, n_frames, regions, cooldown=60):
    """Sweep thresholds and report TP/FP at each."""
    thresholds = np.arange(0.1, 0.95, 0.05)
    results = []

    for thresh in thresholds:
        triggers = []
        since = 1000
        prev_above = False
        for fi in range(n_frames):
            above = scores[fi] > thresh
            if above and not prev_above and since >= cooldown:
                triggers.append(fi)
                since = 0
            since += 1
            prev_above = above

        n_regions = len(regions)
        region_hit = [False] * n_regions
        tp_triggers = 0
        for fi in triggers:
            t = fi * FRAME_S
            for ri, (rs, re) in enumerate(regions):
                if rs - 1.0 <= t <= re + 1.0:
                    region_hit[ri] = True
                    tp_triggers += 1
                    break

        tp = sum(region_hit)
        fp = len(triggers) - tp_triggers
        results.append((float(thresh), tp, fp, len(triggers)))

    return results


def print_results(results, n_regions, label=""):
    print(f"\n{'='*80}", file=sys.stderr)
    print(f"VALIDATION {label} ({n_regions} marked passes)", file=sys.stderr)
    print(f"{'='*80}", file=sys.stderr)
    print(f"  {'Thresh':>7s}  {'TP':>4s}/{n_regions}  {'FP':>4s}  {'Total':>5s}", file=sys.stderr)
    for thresh, tp, fp, total in results:
        marker = " <--" if tp >= n_regions - 1 and fp <= 3 else ""
        print(f"  {thresh:7.2f}  {tp:4d}/{n_regions}  {fp:4d}  {total:5d}{marker}", file=sys.stderr)


# ── C array export ───────────────────────────────────────────────────────────


def export_model_c_array(tflite_model, path):
    """Export TFLite model as a C header with the model bytes and band config."""
    lines = [
        "// Auto-generated by tools/train.py -- do not edit",
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"constexpr int DRONE_MODEL_NUM_BANDS = {NUM_BANDS};",
        "",
        f"// Log-spaced FFT bin edges for {NUM_BANDS} bands",
        f"constexpr int DRONE_MODEL_BAND_EDGES[{NUM_BANDS + 1}] = {{",
        f"  {', '.join(str(e) for e in BAND_EDGES)}",
        "};",
        "",
        f"alignas(8) const uint8_t drone_model_data[] = {{",
    ]

    data = list(tflite_model)
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        hex_str = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"  {hex_str},")

    lines.append("};")
    lines.append(f"const size_t drone_model_size = sizeof(drone_model_data);")
    lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Exported {path} ({len(tflite_model)} bytes, {NUM_BANDS} bands)", file=sys.stderr)


# ── Data loading ─────────────────────────────────────────────────────────────


def discover_data(samples_dir):
    """Find all .dat files and their .regions.py files.

    Returns list of (path, regions_or_none) tuples. Files with regions are
    "drone" recordings; files without are "ambient".
    """
    samples_dir = Path(samples_dir)
    entries = []
    for dat in sorted(samples_dir.glob("*.dat")):
        regions_file = dat.with_suffix(".regions.py")
        if regions_file.exists():
            regions = load_regions(regions_file)
            entries.append((str(dat), regions))
        else:
            entries.append((str(dat), None))
    return entries


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train drone pass NN detector")
    parser.add_argument("--plot", action="store_true", help="Show validation plots")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--runs", type=int, default=5, help="Train N times, keep best")
    args = parser.parse_args()

    base_dir = os.path.join(os.path.dirname(__file__), "..")
    samples_dir = os.path.join(base_dir, "samples")
    model_header_path = os.path.join(base_dir, "main", "drone_model.hpp")
    tflite_path = os.path.join(base_dir, "main", "drone_model.tflite")

    # Discover data files
    entries = discover_data(samples_dir)
    if not entries:
        print("No .dat files found in samples/", file=sys.stderr)
        sys.exit(1)

    # Print band config
    print(f"\nBand config: {NUM_BANDS} log-spaced bands from {FFT_BINS} FFT bins",
          file=sys.stderr)
    print(f"  Edges: {list(BAND_EDGES)}", file=sys.stderr)
    hz_per_bin = SAMPLE_RATE / 2 / FFT_BINS
    for b in range(NUM_BANDS):
        lo_hz = BAND_EDGES[b] * hz_per_bin
        hi_hz = BAND_EDGES[b + 1] * hz_per_bin
        print(f"  Band {b:2d}: bins [{BAND_EDGES[b]:3d}, {BAND_EDGES[b+1]:3d})  "
              f"= {lo_hz:.0f}-{hi_hz:.0f} Hz", file=sys.stderr)
    print(f"  Label pass_radius: ±{PASS_RADIUS:.1f}s from region center\n",
          file=sys.stderr)

    # Load and process all files
    print("Loading and processing recordings...", file=sys.stderr)
    drone_data = []   # list of (bands, labels, regions, name)
    ambient_data = []  # list of (bands, labels, name)

    for path, regions in entries:
        name = Path(path).name
        samples = load_raw(path)
        dur = len(samples) / SAMPLE_RATE
        bands = compute_band_features(samples)

        if regions is not None:
            labels = frame_labels(len(bands), regions)
            n_pos = int(labels.sum())
            print(f"  {name}: {dur:.0f}s, {len(bands)} frames, "
                  f"{len(regions)} regions, {n_pos} positive frames", file=sys.stderr)
            drone_data.append((bands, labels, regions, name))
        else:
            labels = np.zeros(len(bands), dtype=np.float32)
            print(f"  {name}: {dur:.0f}s, {len(bands)} frames (ambient)", file=sys.stderr)
            ambient_data.append((bands, labels, name))

    # Build sliding window datasets
    print("\nBuilding datasets...", file=sys.stderr)
    X_parts_train, y_parts_train = [], []
    X_parts_val, y_parts_val = [], []

    for bands, labels, regions, name in drone_data:
        X, y = make_windows(bands, labels)
        split = int(len(X) * 0.8)
        X_parts_train.append(X[:split])
        y_parts_train.append(y[:split])
        X_parts_val.append(X[split:])
        y_parts_val.append(y[split:])
        print(f"  {name}: {len(X)} windows ({int(y.sum())} pos) → "
              f"train {split}, val {len(X)-split}", file=sys.stderr)

    for bands, labels, name in ambient_data:
        X, y = make_windows(bands, labels)
        split = int(len(X) * 0.8)
        X_parts_train.append(X[:split])
        y_parts_train.append(y[:split])
        X_parts_val.append(X[split:])
        y_parts_val.append(y[split:])
        print(f"  {name}: {len(X)} windows (ambient) → "
              f"train {split}, val {len(X)-split}", file=sys.stderr)

    X_train = np.concatenate(X_parts_train)
    y_train = np.concatenate(y_parts_train)
    X_val = np.concatenate(X_parts_val)
    y_val = np.concatenate(y_parts_val)

    print(f"\n  Total train: {len(X_train)} ({int(y_train.sum())} pos)  "
          f"val: {len(X_val)} ({int(y_val.sum())} pos)", file=sys.stderr)

    # Train multiple runs, keep the best model
    n_runs = args.runs
    best_run_score = (-1, -1000)
    best_tflite = None
    best_run_idx = -1
    total_regions = sum(len(r) for _, _, r, _ in drone_data)

    for run in range(n_runs):
        print(f"\n{'─'*80}", file=sys.stderr)
        print(f"Run {run + 1}/{n_runs}", file=sys.stderr)
        print(f"{'─'*80}", file=sys.stderr)

        # Re-shuffle each run
        perm = np.random.permutation(len(X_train))
        X_shuf, y_shuf = X_train[perm], y_train[perm]

        model = train_model(X_shuf, y_shuf, X_val, y_val, epochs=args.epochs)
        if run == 0:
            model.summary(print_fn=lambda s: print(s, file=sys.stderr))

        tflite_model = convert_to_tflite(model, X_shuf)

        # Quick validation to score this run
        thresholds = np.arange(0.1, 0.95, 0.05)
        run_tp_at_thresh = np.zeros(len(thresholds), dtype=int)
        run_fp_at_thresh = np.zeros(len(thresholds), dtype=int)

        for bands, labels, regions, name in drone_data:
            scores = tflite_inference_trace(tflite_model, bands)
            results = evaluate(scores, len(bands), regions)
            for ti, (_, tp, fp, _) in enumerate(results):
                run_tp_at_thresh[ti] += tp
                run_fp_at_thresh[ti] += fp

        for bands, labels, name in ambient_data:
            scores = tflite_inference_trace(tflite_model, bands)
            results = evaluate(scores, len(bands), [])
            for ti, (_, _, fp, _) in enumerate(results):
                run_fp_at_thresh[ti] += fp

        # Pick best threshold for this run (maximize TP, minimize FP)
        run_best_score = (-1, -1000)
        run_best_ti = 0
        for ti in range(len(thresholds)):
            s = (int(run_tp_at_thresh[ti]), -int(run_fp_at_thresh[ti]))
            if s > run_best_score:
                run_best_score = s
                run_best_ti = ti

        tp, fp = run_best_score[0], -run_best_score[1]
        print(f"  Run {run + 1}: TP={tp}/{total_regions}  FP={fp}  "
              f"(thresh={thresholds[run_best_ti]:.2f})", file=sys.stderr)

        if run_best_score > best_run_score:
            best_run_score = run_best_score
            best_tflite = tflite_model
            best_run_idx = run + 1

    tflite_model = best_tflite
    print(f"\nBest: run {best_run_idx}  "
          f"TP={best_run_score[0]}/{total_regions}  FP={-best_run_score[1]}",
          file=sys.stderr)

    # Save best model
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"  TFLite model: {len(tflite_model)} bytes", file=sys.stderr)
    export_model_c_array(tflite_model, model_header_path)

    # Full validation of best model
    all_drone_results = []
    for bands, labels, regions, name in drone_data:
        print(f"\nRunning TFLite validation on {name}...", file=sys.stderr)
        scores = tflite_inference_trace(tflite_model, bands)
        results = evaluate(scores, len(bands), regions)
        print_results(results, len(regions), name)
        all_drone_results.append((name, bands, regions, scores, results))

    all_ambient_results = []
    for bands, labels, name in ambient_data:
        print(f"Running TFLite validation on {name}...", file=sys.stderr)
        scores = tflite_inference_trace(tflite_model, bands)
        results = evaluate(scores, len(bands), [])
        print_results(results, 0, f"{name} (expect 0 FP)")
        all_ambient_results.append((name, bands, scores, results))

    # Pick best threshold across all recordings
    thresholds = np.arange(0.1, 0.95, 0.05)
    best_thresh = 0.5
    best_score = (-1, 1000)

    for ti, thresh in enumerate(thresholds):
        tp_sum = sum(r[ti][1] for _, _, _, _, r in all_drone_results)
        fp_sum = sum(r[ti][2] for _, _, _, _, r in all_drone_results)
        fp_sum += sum(r[ti][2] for _, _, _, r in all_ambient_results)
        score = (tp_sum, -fp_sum)
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)

    print(f"\n{'='*80}", file=sys.stderr)
    print(f"RECOMMENDED THRESHOLD: {best_thresh:.2f}  "
          f"(TP={best_score[0]}/{total_regions}  FP={-best_score[1]})",
          file=sys.stderr)
    print(f"{'='*80}", file=sys.stderr)

    # Plot
    if args.plot:
        import matplotlib.pyplot as plt
        n_drone = len(all_drone_results)
        fig, axes = plt.subplots(n_drone * 2, 1, figsize=(16, 4 * n_drone),
                                 squeeze=False)
        fig.suptitle("NN Drone Pass Detection — FFT Band Features", fontsize=14)

        for di, (name, bands, regions, scores, results) in enumerate(all_drone_results):
            times = np.arange(len(bands)) * FRAME_S

            ax = axes[di * 2, 0]
            ax.imshow(bands.T, aspect="auto", origin="lower",
                      extent=[0, times[-1], 0, NUM_BANDS],
                      cmap="viridis", interpolation="nearest")
            for rs, re in regions:
                ax.axvspan(rs, re, alpha=0.2, color="red")
            ax.set_ylabel("Band")
            ax.set_title(f"{name} — FFT band energies")

            ax = axes[di * 2 + 1, 0]
            ax.plot(times, scores, linewidth=0.5, color="green")
            ax.axhline(best_thresh, color="red", linestyle="--", linewidth=1,
                        label=f"threshold ({best_thresh:.2f})")
            for rs, re in regions:
                ax.axvspan(rs, re, alpha=0.15, color="red")
            ax.set_ylabel("P(drone)")
            ax.set_xlabel("Time (s)")
            ax.set_title(f"{name} — NN output")
            ax.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
