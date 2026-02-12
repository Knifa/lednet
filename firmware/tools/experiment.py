#!/usr/bin/env python3
"""Quick experiment runner: try different feature configs and compare results.

Tests combinations of:
- Linear vs log-spaced frequency bands
- Different padding values
- Different band counts
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

SAMPLE_RATE = 8000
FRAME_MS = 32
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 256
FRAME_S = FRAME_MS / 1000.0
MIC_GAIN = 10
WINDOW = 64


def load_raw(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return np.frombuffer(data[:n * 4], dtype=np.int32).copy()


def load_regions(path):
    ns = {}
    exec(Path(path).read_text(), ns)
    return ns.get("DRONE_REGIONS", [])


def compute_fft_magnitudes(samples):
    """Compute per-frame FFT magnitudes (shared across all band configs)."""
    n_frames = len(samples) // FRAME_SAMPLES
    # rfft returns FRAME_SAMPLES//2 + 1 = 129 bins
    n_bins = FRAME_SAMPLES // 2 + 1
    mags = np.zeros((n_frames, n_bins), dtype=np.float32)

    for fi in range(n_frames):
        start = fi * FRAME_SAMPLES
        frame = samples[start:start + FRAME_SAMPLES].astype(np.int64)
        frame = np.clip((frame >> 8) * MIC_GAIN, -(1 << 23), (1 << 23) - 1)
        frame_i16 = np.clip(frame >> 8, -32768, 32767).astype(np.int16)
        fft_out = np.fft.rfft(frame_i16.astype(np.float64), n=FRAME_SAMPLES)
        mags[fi] = np.abs(fft_out.real) + np.abs(fft_out.imag)

    return mags


def linear_bands(mags, num_bands):
    """Group FFT bins into linearly-spaced bands."""
    n_bins = mags.shape[1] - 1  # exclude DC? No, include all
    n_bins = FRAME_SAMPLES // 2  # 128 usable bins (exclude Nyquist)
    bins_per_band = n_bins // num_bands
    bands = np.zeros((mags.shape[0], num_bands), dtype=np.float32)
    for b in range(num_bands):
        s = b * bins_per_band
        bands[:, b] = np.log1p(mags[:, s:s + bins_per_band].sum(axis=1))
    return bands


def log_bands(mags, num_bands):
    """Group FFT bins into log-spaced bands (more low-freq resolution)."""
    n_bins = FRAME_SAMPLES // 2  # 128
    # Log-spaced bin edges from bin 1 to n_bins
    edges = np.logspace(np.log10(1), np.log10(n_bins), num_bands + 1).astype(int)
    edges = np.unique(np.clip(edges, 0, n_bins))
    # Might get fewer bands if edges collapse; pad if needed
    actual_bands = len(edges) - 1
    bands = np.zeros((mags.shape[0], actual_bands), dtype=np.float32)
    for b in range(actual_bands):
        bands[:, b] = np.log1p(mags[:, edges[b]:edges[b + 1]].sum(axis=1))
    return bands, actual_bands


def mel_bands(mags, num_bands):
    """Group FFT bins into mel-spaced bands."""
    n_bins = FRAME_SAMPLES // 2  # 128
    max_freq = SAMPLE_RATE / 2  # 4000 Hz

    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mel_low = hz_to_mel(0)
    mel_high = hz_to_mel(max_freq)
    mel_points = np.linspace(mel_low, mel_high, num_bands + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = (hz_points / max_freq * n_bins).astype(int)
    bin_points = np.clip(bin_points, 0, n_bins)

    bands = np.zeros((mags.shape[0], num_bands), dtype=np.float32)
    for b in range(num_bands):
        lo, hi = bin_points[b + 1], bin_points[b + 2]
        if hi <= lo:
            hi = lo + 1
        bands[:, b] = np.log1p(mags[:, lo:hi].sum(axis=1))
    return bands


def frame_labels(n_frames, regions, pad):
    labels = np.zeros(n_frames, dtype=np.float32)
    for rs, re in regions:
        fs = int((rs - pad) / FRAME_S)
        fe = int((re + pad) / FRAME_S) + 1
        labels[max(0, fs):min(n_frames, fe)] = 1.0
    return labels


def make_windows(bands_arr, label_arr, window=WINDOW):
    n = len(bands_arr)
    num_bands = bands_arr.shape[1]
    if n < window:
        return np.zeros((0, window, num_bands), dtype=np.float32), np.zeros(0, dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(bands_arr, window, axis=0)
    X = windows.transpose(0, 2, 1)
    y = label_arr[window - 1:]
    return X.copy().astype(np.float32), y.copy()


def build_model(num_bands):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(16, kernel_size=8, activation="relu",
                               input_shape=(WINDOW, num_bands)),
        tf.keras.layers.Conv1D(16, kernel_size=4, activation="relu"),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    return model


def evaluate(scores, regions, cooldown=60, thresh=0.80):
    triggers = []
    since = 1000
    prev_above = False
    for fi in range(len(scores)):
        above = scores[fi] > thresh
        if above and not prev_above and since >= cooldown:
            triggers.append(fi)
            since = 0
        since += 1
        prev_above = above

    region_hit = [False] * len(regions)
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
    return tp, fp


def run_experiment(name, drone_data, ambient_data, num_bands, pad):
    """Train + evaluate one configuration."""
    # Build datasets
    X_train_parts, y_train_parts = [], []
    X_val_parts, y_val_parts = [], []

    for bands, regions, fname in drone_data:
        labels = frame_labels(len(bands), regions, pad)
        X, y = make_windows(bands, labels)
        split = int(len(X) * 0.8)
        X_train_parts.append(X[:split])
        y_train_parts.append(y[:split])
        X_val_parts.append(X[split:])
        y_val_parts.append(y[split:])

    for bands, fname in ambient_data:
        labels = np.zeros(len(bands), dtype=np.float32)
        X, y = make_windows(bands, labels)
        split = int(len(X) * 0.8)
        X_train_parts.append(X[:split])
        y_train_parts.append(y[:split])
        X_val_parts.append(X[split:])
        y_val_parts.append(y[split:])

    X_train = np.concatenate(X_train_parts)
    y_train = np.concatenate(y_train_parts)
    X_val = np.concatenate(X_val_parts)
    y_val = np.concatenate(y_val_parts)

    perm = np.random.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    pos = int(y_train.sum())
    neg = len(y_train) - pos

    # Train
    model = build_model(num_bands)
    class_weight = {0: 1.0, 1: neg / max(pos, 1)}
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=30, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=300, batch_size=256, class_weight=class_weight,
              callbacks=[early_stop], verbose=0)

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)

    # Quick Keras inference for validation
    total_tp, total_fp = 0, 0
    total_regions = 0

    for bands, regions, fname in drone_data:
        labels = frame_labels(len(bands), regions, pad)
        X, y = make_windows(bands, labels)
        preds = model.predict(X, verbose=0).flatten()
        scores = np.zeros(len(bands))
        scores[WINDOW - 1:] = preds
        tp, fp = evaluate(scores, regions)
        total_tp += tp
        total_fp += fp
        total_regions += len(regions)

    ambient_fp = 0
    for bands, fname in ambient_data:
        labels = np.zeros(len(bands), dtype=np.float32)
        X, y = make_windows(bands, labels)
        preds = model.predict(X, verbose=0).flatten()
        scores = np.zeros(len(bands))
        scores[WINDOW - 1:] = preds
        _, fp = evaluate(scores, [])
        ambient_fp += fp

    params = model.count_params()
    print(f"  {name:35s}  bands={num_bands:2d}  pad={pad:.1f}  "
          f"params={params:5d}  val_acc={val_acc:.3f}  "
          f"TP={total_tp:2d}/{total_regions}  FP_drone={total_fp:2d}  FP_ambient={ambient_fp:2d}  "
          f"total_FP={total_fp + ambient_fp:2d}")
    sys.stderr.flush()
    return total_tp, total_fp, ambient_fp


def main():
    base_dir = os.path.join(os.path.dirname(__file__), "..")
    samples_dir = os.path.join(base_dir, "samples")

    # Load raw audio and compute FFT magnitudes (shared)
    print("Loading audio and computing FFT...", file=sys.stderr)
    files = {}
    for dat in sorted(Path(samples_dir).glob("*.dat")):
        name = dat.name
        samples = load_raw(str(dat))
        mags = compute_fft_magnitudes(samples)
        regions_file = dat.with_suffix(".regions.py")
        regions = load_regions(str(regions_file)) if regions_file.exists() else None
        files[name] = (samples, mags, regions)
        dur = len(samples) / SAMPLE_RATE
        print(f"  {name}: {dur:.0f}s, {mags.shape[0]} frames"
              f"{f', {len(regions)} regions' if regions else ' (ambient)'}", file=sys.stderr)

    print(f"\n{'='*120}")
    print(f"  {'Config':35s}  {'bands':>5s}  {'pad':>4s}  "
          f"{'params':>6s}  {'val_acc':>7s}  "
          f"{'TP':>5s}  {'FP_drn':>6s}  {'FP_amb':>6s}  {'FP_tot':>6s}")
    print(f"{'='*120}")

    for band_type in ["linear", "log", "mel"]:
        for num_bands in [16, 24, 32]:
            for pad in [0.0, 0.5]:
                # Compute bands for this config
                drone_data = []
                ambient_data = []

                for name, (samples, mags, regions) in files.items():
                    if band_type == "linear":
                        bands = linear_bands(mags, num_bands)
                    elif band_type == "log":
                        bands, actual = log_bands(mags, num_bands)
                        num_bands_actual = actual
                    elif band_type == "mel":
                        bands = mel_bands(mags, num_bands)

                    nb = bands.shape[1]

                    if regions is not None:
                        drone_data.append((bands, regions, name))
                    else:
                        ambient_data.append((bands, name))

                config_name = f"{band_type}_{nb}bands_pad{pad:.1f}"
                run_experiment(config_name, drone_data, ambient_data, nb, pad)

    print(f"{'='*120}")


if __name__ == "__main__":
    main()
