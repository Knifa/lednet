#!/usr/bin/env python3
"""Interactively mark drone regions on a recording's waveform.

Usage:
    ./mic-mark.py <recording.raw>

Click to place start/end of regions. Prints --mark flags to stdout when done.
  - Left click: place a boundary (alternates start/end)
  - Right click: undo last boundary
  - Close window: print results
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

SAMPLE_RATE = 8000
MAX_24BIT = (1 << 23) - 1

if len(sys.argv) < 2:
    print(f"usage: {sys.argv[0]} <recording.raw>", file=sys.stderr)
    sys.exit(1)

path = sys.argv[1]
with open(path, "rb") as f:
    data = f.read()
n = len(data) // 4
samples = np.frombuffer(data[:n * 4], dtype=np.int32)
times = np.arange(len(samples)) / SAMPLE_RATE
duration = len(samples) / SAMPLE_RATE

print(f"Loaded {len(samples)} samples ({duration:.1f}s)", file=sys.stderr)
print("Left-click to place start/end boundaries, right-click to undo.", file=sys.stderr)
print("Close the window when done.", file=sys.stderr)

fig, ax = plt.subplots(figsize=(18, 4))
ax.plot(times, samples, linewidth=0.3, color="steelblue")
ax.set_ylabel("Amplitude")
ax.set_xlabel("Time (s)")
ax.set_title(f"Click to mark drone regions — {path}")
ax.set_ylim(-MAX_24BIT, MAX_24BIT)
plt.tight_layout()

boundaries = []
lines = []
spans = []


def redraw():
    for s in spans:
        s.remove()
    spans.clear()
    # Draw completed pairs
    for i in range(0, len(boundaries) - 1, 2):
        s = ax.axvspan(boundaries[i], boundaries[i + 1], alpha=0.25, color="red")
        spans.append(s)
    fig.canvas.draw_idle()


def on_click(event):
    if event.inaxes != ax:
        return
    if event.button == 1:  # left click
        boundaries.append(event.xdata)
        l = ax.axvline(event.xdata, color="red", linewidth=1, linestyle="--")
        lines.append(l)
        n_bounds = len(boundaries)
        if n_bounds % 2 == 0:
            print(f"  region: {boundaries[-2]:.2f}s - {boundaries[-1]:.2f}s", file=sys.stderr)
        else:
            print(f"  start: {boundaries[-1]:.2f}s ...", file=sys.stderr)
        redraw()
    elif event.button == 3:  # right click — undo
        if boundaries:
            boundaries.pop()
            if lines:
                lines.pop().remove()
            print("  (undo)", file=sys.stderr)
            redraw()


fig.canvas.mpl_connect("button_press_event", on_click)
plt.show()

# Trim to complete pairs
if len(boundaries) % 2 != 0:
    boundaries.pop()

if not boundaries:
    print("No regions marked.", file=sys.stderr)
    sys.exit(0)

# Print marks
marks = []
for i in range(0, len(boundaries), 2):
    s, e = boundaries[i], boundaries[i + 1]
    if s > e:
        s, e = e, s
    marks.append(f"{s:.2f}-{e:.2f}")

print(f"\n{len(marks)} region(s) marked:", file=sys.stderr)
for m in marks:
    print(f"  --mark {m}", file=sys.stderr)

# Print as a single command-line string to stdout
print(" ".join(f"--mark {m}" for m in marks))
