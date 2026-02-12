#!/usr/bin/env python3
"""Find the time offset between a raw .dat recording and a video using a clap.

Shows both waveforms (video audio + .dat recording). Click the clap transient
in each to compute the offset for use with mark_regions.py.

Usage:
    ./sync_clap.py samples/drone1.dat drone1.mp4

Controls:
    Click on top waveform    : mark clap in video audio
    Click on bottom waveform : mark clap in .dat recording
    Scroll                   : zoom in/out
    R                        : reset zoom
    Q                        : quit

Prints the offset value to pass to mark_regions.py --offset.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

SAMPLE_RATE = 8000


def load_raw(path):
    data = Path(path).read_bytes()
    n = len(data) // 4
    return np.frombuffer(data[:n * 4], dtype=np.int32).copy()


def extract_video_audio(video_path):
    """Extract audio from video as 16-bit PCM using ffmpeg."""
    tmp = tempfile.NamedTemporaryFile(suffix=".raw", delete=False)
    tmp.close()
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "s16le", "-acodec", "pcm_s16le",
        tmp.name,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg error:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    data = Path(tmp.name).read_bytes()
    Path(tmp.name).unlink()
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    return samples


def find_clap_candidates(samples, sr, n=5):
    """Find the top N transient peaks (potential claps)."""
    # Short-term energy with very small window to catch transients
    win = int(sr * 0.005)  # 5ms
    energy = np.convolve(np.abs(samples.astype(np.float64)), np.ones(win) / win, mode="same")

    # Find peaks: local maxima above 90th percentile
    threshold = np.percentile(energy, 95)
    peaks = []
    min_gap = int(sr * 0.3)  # at least 300ms between candidates

    indices = np.where(energy > threshold)[0]
    if len(indices) == 0:
        return []

    # Cluster nearby indices
    clusters = []
    cluster_start = indices[0]
    prev = indices[0]
    for idx in indices[1:]:
        if idx - prev > min_gap:
            clusters.append((cluster_start, prev))
            cluster_start = idx
        prev = idx
    clusters.append((cluster_start, prev))

    # Peak of each cluster
    for start, end in clusters:
        peak_idx = start + np.argmax(energy[start:end + 1])
        peaks.append((peak_idx / sr, energy[peak_idx]))

    # Sort by energy (loudest first) and return top N
    peaks.sort(key=lambda x: -x[1])
    return peaks[:n]


class ClapSync:
    def __init__(self, dat_path, video_path):
        self.dat_path = dat_path
        self.video_path = video_path

        # Load both audio sources
        print(f"Loading {dat_path}...")
        self.dat_samples = load_raw(dat_path)
        self.dat_duration = len(self.dat_samples) / SAMPLE_RATE
        print(f"  .dat: {len(self.dat_samples)} samples, {self.dat_duration:.1f}s")

        print(f"Extracting audio from {video_path}...")
        self.vid_samples = extract_video_audio(video_path)
        self.vid_duration = len(self.vid_samples) / SAMPLE_RATE
        print(f"  video: {len(self.vid_samples)} samples, {self.vid_duration:.1f}s")

        # Find clap candidates
        print("Finding clap candidates...")
        self.dat_claps = find_clap_candidates(self.dat_samples, SAMPLE_RATE)
        self.vid_claps = find_clap_candidates(self.vid_samples, SAMPLE_RATE)
        print(f"  .dat candidates: {[f'{t:.2f}s' for t, _ in self.dat_claps]}")
        print(f"  video candidates: {[f'{t:.2f}s' for t, _ in self.vid_claps]}")

        # User-selected clap times
        self.vid_clap_time = None
        self.dat_clap_time = None
        self.vid_marker = None
        self.dat_marker = None

        self._build_ui()

    def _build_ui(self):
        self.fig, (self.ax_vid, self.ax_dat) = plt.subplots(
            2, 1, figsize=(16, 7), sharex=False)
        self.fig.subplots_adjust(hspace=0.35, left=0.06, right=0.98, top=0.93, bottom=0.07)

        # Downsample for display
        ds = max(1, len(self.vid_samples) // 50000)
        vid_ds = self.vid_samples[::ds]
        vid_t = np.arange(len(vid_ds)) * ds / SAMPLE_RATE
        self.ax_vid.plot(vid_t, vid_ds, linewidth=0.3, color="steelblue")
        self.ax_vid.set_title(f"Video audio — {Path(self.video_path).name}  (click the clap)")
        self.ax_vid.set_ylabel("Amplitude")

        ds2 = max(1, len(self.dat_samples) // 50000)
        dat_ds = self.dat_samples[::ds2]
        dat_t = np.arange(len(dat_ds)) * ds2 / SAMPLE_RATE
        self.ax_dat.plot(dat_t, dat_ds, linewidth=0.3, color="darkorange")
        self.ax_dat.set_title(f".dat recording — {Path(self.dat_path).name}  (click the clap)")
        self.ax_dat.set_xlabel("Time (s)")
        self.ax_dat.set_ylabel("Amplitude")

        # Mark clap candidates with light vertical lines
        for t, _ in self.vid_claps:
            self.ax_vid.axvline(t, color="red", alpha=0.2, linewidth=1, linestyle="--")
        for t, _ in self.dat_claps:
            self.ax_dat.axvline(t, color="red", alpha=0.2, linewidth=1, linestyle="--")

        # Result text
        self.result_text = self.fig.text(0.5, 0.97, "Click the clap in each waveform",
                                         ha="center", va="top", fontsize=13, color="gray")

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        plt.show()

    def _on_click(self, event):
        if event.button != 1 or event.xdata is None:
            return

        if event.inaxes == self.ax_vid:
            self.vid_clap_time = event.xdata
            if self.vid_marker:
                self.vid_marker.remove()
            self.vid_marker = self.ax_vid.axvline(event.xdata, color="red", linewidth=2)
            self.ax_vid.set_title(
                f"Video audio — clap at {event.xdata:.3f}s")

        elif event.inaxes == self.ax_dat:
            self.dat_clap_time = event.xdata
            if self.dat_marker:
                self.dat_marker.remove()
            self.dat_marker = self.ax_dat.axvline(event.xdata, color="red", linewidth=2)
            self.ax_dat.set_title(
                f".dat recording — clap at {event.xdata:.3f}s")

        if self.vid_clap_time is not None and self.dat_clap_time is not None:
            # offset: video_time = audio_time + offset
            # So: offset = vid_clap_time - dat_clap_time
            offset = self.vid_clap_time - self.dat_clap_time
            self.result_text.set_text(
                f"Offset: {offset:+.3f}s   "
                f"(video clap: {self.vid_clap_time:.3f}s, dat clap: {self.dat_clap_time:.3f}s)\n"
                f"Use:  mark_regions.py {self.dat_path} --video {self.video_path} --offset {offset:.3f}")
            self.result_text.set_color("black")
            print(f"\nOffset: {offset:+.3f}s")
            print(f"  mark_regions.py {self.dat_path} --video {self.video_path} --offset {offset:.3f}")

        self.fig.canvas.draw()

    def _on_scroll(self, event):
        ax = event.inaxes
        if ax is None:
            return
        xlim = ax.get_xlim()
        xrange = xlim[1] - xlim[0]
        center = event.xdata
        scale = 0.7 if event.button == "up" else 1.4
        new_range = max(0.5, xrange * scale)
        x0 = center - new_range * (center - xlim[0]) / xrange
        x1 = x0 + new_range
        dur = self.vid_duration if ax == self.ax_vid else self.dat_duration
        if x0 < 0:
            x0, x1 = 0, new_range
        if x1 > dur:
            x0, x1 = dur - new_range, dur
        ax.set_xlim(x0, x1)
        self.fig.canvas.draw()

    def _on_key(self, event):
        if event.key == "r":
            self.ax_vid.set_xlim(0, self.vid_duration)
            self.ax_dat.set_xlim(0, self.dat_duration)
            self.fig.canvas.draw()
        elif event.key == "q":
            plt.close(self.fig)


def main():
    parser = argparse.ArgumentParser(description="Sync video and .dat recording using a clap")
    parser.add_argument("audio", help="Path to raw PCM .dat file (int32, 8kHz)")
    parser.add_argument("video", help="Path to video file")
    args = parser.parse_args()

    ClapSync(args.audio, args.video)


if __name__ == "__main__":
    main()
