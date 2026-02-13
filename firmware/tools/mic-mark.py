#!/usr/bin/env python3
"""Interactive region marking tool for drone pass detection training data.

Displays the audio waveform alongside a synced video. Click and drag on the
waveform to mark drone pass regions. Regions are saved as Python source that
can be pasted into train.py.

Usage:
    ./mark_regions.py samples/drone1.dat --video drone1.mp4
    ./mark_regions.py samples/drone1.dat --video drone1.mp4 --offset -2.5
    ./mark_regions.py samples/drone1.dat  # waveform only, no video

Controls:
    Click+drag on waveform  : mark a region
    Right-click a region    : delete it
    Scroll wheel            : zoom in/out on time axis
    Middle-click drag       : pan
    Space                   : play/pause video from current position
    Left/Right arrow        : step video ±1s
    S                       : save regions to file
    Q                       : quit

The --offset flag shifts the video relative to the audio (positive = video
starts later than audio, negative = video starts earlier).
"""

import argparse
import sys
import tkinter as tk
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle

# Optional video support
try:
    import cv2
    from PIL import Image, ImageTk
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

SAMPLE_RATE = 8000


def load_raw(path):
    data = Path(path).read_bytes()
    n = len(data) // 4
    return np.frombuffer(data[:n * 4], dtype=np.int32).copy()


def envelope(samples, window=800):
    """Compute a smoothed envelope for display (abs mean over window)."""
    n = len(samples) // window * window
    chunks = np.abs(samples[:n].astype(np.float64)).reshape(-1, window)
    return chunks.mean(axis=1)


class RegionMarker:
    def __init__(self, audio_path, video_path=None, offset=0.0, existing_regions=None):
        self.audio_path = audio_path
        self.video_path = video_path
        self.offset = offset  # video time = audio time + offset

        # Load audio
        self.samples = load_raw(audio_path)
        self.duration = len(self.samples) / SAMPLE_RATE
        print(f"Audio: {len(self.samples)} samples, {self.duration:.1f}s")

        # Compute envelope for display
        self.env_window = 800  # 100ms at 8kHz
        self.env = envelope(self.samples, self.env_window)
        self.env_times = (np.arange(len(self.env)) + 0.5) * self.env_window / SAMPLE_RATE

        # Regions: list of (start_s, end_s)
        self.regions = list(existing_regions) if existing_regions else []
        self.region_patches = []

        # Drag state
        self.drag_start = None
        self.drag_rect = None

        # Video state
        self.cap = None
        self.video_fps = 30
        self.video_playing = False
        self.current_time = 0.0  # audio time

        if video_path and HAS_CV2:
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                print(f"Warning: could not open video {video_path}")
                self.cap = None
            else:
                self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
                total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
                print(f"Video: {total_frames:.0f} frames, {self.video_fps:.1f} fps, "
                      f"{total_frames/self.video_fps:.1f}s, offset={offset:+.2f}s")
        elif video_path and not HAS_CV2:
            print("Warning: opencv-python not installed, video disabled. pip install opencv-python")

        self._build_ui()

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title(f"Region Marker — {Path(self.audio_path).name}")
        self.root.protocol("WM_DELETE_WINDOW", self._quit)

        # Main layout: video on left (if present), waveform spanning bottom
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Top row: video + info panel
        top_frame = tk.Frame(main_frame)
        top_frame.pack(fill=tk.BOTH, expand=True)

        if self.cap:
            self.video_frame = tk.Frame(top_frame, bg="black")
            self.video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self.video_frame.pack_propagate(False)
            self.video_label = tk.Label(self.video_frame, bg="black")
            self.video_label.pack(expand=True)

        # Info panel
        info_frame = tk.Frame(top_frame, width=300)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        info_frame.pack_propagate(False)

        tk.Label(info_frame, text="Drone Pass Regions", font=("", 14, "bold")).pack(anchor=tk.W)
        tk.Label(info_frame, text="Click+drag waveform to mark\nRight-click region to delete",
                 justify=tk.LEFT, fg="gray").pack(anchor=tk.W, pady=(5, 10))

        self.region_listbox = tk.Listbox(info_frame, font=("monospace", 11))
        self.region_listbox.pack(fill=tk.BOTH, expand=True)
        self.region_listbox.bind("<Double-Button-1>", self._on_list_dblclick)

        btn_frame = tk.Frame(info_frame)
        btn_frame.pack(fill=tk.X, pady=(5, 0))
        tk.Button(btn_frame, text="Save", command=self._save).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="Copy", command=self._copy_to_clipboard).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="Delete Selected", command=self._delete_selected).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value=f"Audio: {self.duration:.1f}s | 0 regions")
        tk.Label(info_frame, textvariable=self.status_var, fg="gray").pack(anchor=tk.W, pady=(5, 0))

        # Waveform (matplotlib at bottom)
        self.fig, self.ax = plt.subplots(figsize=(16, 3))
        self.fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.15)

        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas.get_tk_widget().pack(fill=tk.X, side=tk.BOTTOM)

        # Plot envelope
        self.ax.fill_between(self.env_times, self.env, alpha=0.6, color="steelblue")
        self.ax.set_xlim(0, self.duration)
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude")

        # Time cursor
        self.cursor_line = self.ax.axvline(0, color="red", linewidth=1, alpha=0.8)

        # Draw existing regions
        for r in self.regions:
            self._add_region_patch(r)
        self._refresh_listbox()

        # Matplotlib events
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)

        # Key bindings
        self.root.bind("<space>", self._toggle_play)
        self.root.bind("<Left>", lambda e: self._step(-1.0))
        self.root.bind("<Right>", lambda e: self._step(1.0))
        self.root.bind("<Shift-Left>", lambda e: self._step(-0.1))
        self.root.bind("<Shift-Right>", lambda e: self._step(0.1))
        self.root.bind("<bracketleft>", lambda e: self._nudge_offset(-0.05))
        self.root.bind("<bracketright>", lambda e: self._nudge_offset(0.05))
        self.root.bind("s", lambda e: self._save())
        self.root.bind("q", lambda e: self._quit())

        self.canvas.draw()

        # Show initial video frame
        self._show_video_frame()

    def _add_region_patch(self, region):
        start, end = region
        rect = Rectangle((start, 0), end - start, self.ax.get_ylim()[1] * 2,
                          alpha=0.3, color="red", picker=True)
        self.ax.add_patch(rect)
        self.region_patches.append((region, rect))

    def _remove_region_at(self, t):
        """Remove the region containing time t, if any."""
        for i, (region, rect) in enumerate(self.region_patches):
            if region[0] <= t <= region[1]:
                rect.remove()
                self.region_patches.pop(i)
                self.regions.remove(region)
                self._refresh_listbox()
                self.canvas.draw()
                return True
        return False

    def _refresh_listbox(self):
        self.region_listbox.delete(0, tk.END)
        self.regions.sort()
        for i, (s, e) in enumerate(self.regions):
            self.region_listbox.insert(tk.END, f"{i+1:2d}. {s:7.2f} — {e:7.2f}  ({e-s:.2f}s)")
        self.status_var.set(f"Audio: {self.duration:.1f}s | {len(self.regions)} regions")

    def _on_press(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return

        # Right-click: delete region
        if event.button == 3:
            self._remove_region_at(event.xdata)
            return

        # Left-click: start drag
        if event.button == 1:
            self.drag_start = event.xdata
            # Show preview rectangle
            self.drag_rect = Rectangle((event.xdata, 0), 0,
                                       self.ax.get_ylim()[1] * 2,
                                       alpha=0.2, color="orange")
            self.ax.add_patch(self.drag_rect)
            self.canvas.draw()

            # Also seek video to this position
            self.current_time = event.xdata
            self._show_video_frame()

    def _on_motion(self, event):
        if self.drag_start is not None and event.inaxes == self.ax and event.xdata is not None:
            x0 = min(self.drag_start, event.xdata)
            x1 = max(self.drag_start, event.xdata)
            self.drag_rect.set_x(x0)
            self.drag_rect.set_width(x1 - x0)
            self.canvas.draw()

    def _on_release(self, event):
        if self.drag_start is None:
            return

        if event.inaxes == self.ax and event.xdata is not None:
            x0 = min(self.drag_start, event.xdata)
            x1 = max(self.drag_start, event.xdata)

            # Only add if dragged a meaningful distance (>50ms)
            if x1 - x0 > 0.05:
                region = (round(x0, 2), round(x1, 2))
                self.regions.append(region)
                self._add_region_patch(region)
                self._refresh_listbox()

        # Remove preview rectangle
        if self.drag_rect:
            self.drag_rect.remove()
            self.drag_rect = None
        self.drag_start = None
        self.canvas.draw()

    def _on_scroll(self, event):
        """Zoom in/out centered on cursor."""
        if event.inaxes != self.ax:
            return
        xlim = self.ax.get_xlim()
        xrange = xlim[1] - xlim[0]
        center = event.xdata

        if event.button == "up":
            scale = 0.7
        else:
            scale = 1.4

        new_range = xrange * scale
        new_range = max(1.0, min(self.duration, new_range))  # clamp
        x0 = center - new_range * (center - xlim[0]) / xrange
        x1 = x0 + new_range
        # Keep within bounds
        if x0 < 0:
            x0, x1 = 0, new_range
        if x1 > self.duration:
            x0, x1 = self.duration - new_range, self.duration

        self.ax.set_xlim(x0, x1)
        self.canvas.draw()

    def _toggle_play(self, event=None):
        if not self.cap:
            return
        self.video_playing = not self.video_playing
        if self.video_playing:
            self._play_loop()

    def _play_loop(self):
        if not self.video_playing or not self.cap:
            return
        self.current_time += 3.0 / self.video_fps
        self._show_video_frame()
        self._update_cursor()
        self.root.after(int(1000 / self.video_fps), self._play_loop)

    def _nudge_offset(self, dt):
        self.offset += dt
        self.status_var.set(f"Video offset: {self.offset:+.3f}s")
        print(f"Video offset: {self.offset:+.3f}s")
        self._show_video_frame()

    def _step(self, dt):
        self.current_time = max(0, min(self.duration, self.current_time + dt))
        self.video_playing = False
        self._show_video_frame()
        self._update_cursor()

    def _update_cursor(self):
        self.cursor_line.set_xdata([self.current_time, self.current_time])
        self.canvas.draw_idle()

    def _show_video_frame(self):
        if not self.cap:
            return
        video_time = max(0.0, self.current_time + self.offset)

        self.cap.set(cv2.CAP_PROP_POS_MSEC, video_time * 1000.0)
        ret, frame = self.cap.read()
        if not ret:
            print(f"  video read failed at {video_time:.2f}s")
            return

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        label_w = self.video_frame.winfo_width()
        label_h = self.video_frame.winfo_height()
        if label_w > 1 and label_h > 1:
            scale = min(label_w / w, label_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h))

        img = Image.fromarray(frame)
        photo = ImageTk.PhotoImage(img)
        self.video_label.configure(image=photo)
        self.video_label._photo = photo  # prevent GC

    def _delete_selected(self):
        sel = self.region_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx < len(self.regions):
            region = self.regions[idx]
            # Find and remove patch
            for i, (r, rect) in enumerate(self.region_patches):
                if r == region:
                    rect.remove()
                    self.region_patches.pop(i)
                    break
            self.regions.remove(region)
            self._refresh_listbox()
            self.canvas.draw()

    def _on_list_dblclick(self, event):
        """Double-click a region in the list to navigate to it."""
        sel = self.region_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx < len(self.regions):
            region = self.regions[idx]
            mid = (region[0] + region[1]) / 2
            self.current_time = mid

            # Zoom to show region with 5s context
            pad = max(5.0, (region[1] - region[0]) * 3)
            self.ax.set_xlim(mid - pad, mid + pad)

            self._show_video_frame()
            self._update_cursor()
            self.canvas.draw()

    def _format_regions(self):
        self.regions.sort()
        lines = ["DRONE_REGIONS = ["]
        for i in range(0, len(self.regions), 4):
            chunk = self.regions[i:i+4]
            parts = [f"({s:.2f}, {e:.2f})" for s, e in chunk]
            lines.append("    " + ", ".join(parts) + ",")
        lines.append("]")
        return "\n".join(lines)

    def _save(self):
        out_path = Path(self.audio_path).with_suffix(".regions.py")
        text = self._format_regions()
        out_path.write_text(text + "\n")
        print(f"Saved {len(self.regions)} regions to {out_path}")
        print(text)
        self.status_var.set(f"Saved to {out_path.name}")

    def _copy_to_clipboard(self):
        text = self._format_regions()
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_var.set("Copied to clipboard!")
        print("Regions copied to clipboard")

    def _quit(self):
        if self.cap:
            self.cap.release()
        self.root.quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Mark drone pass regions on audio waveform + video")
    parser.add_argument("audio", help="Path to raw PCM .dat file (int32, 8kHz)")
    parser.add_argument("--video", "-v", help="Path to video file for side-by-side sync")
    parser.add_argument("--offset", "-o", type=float, default=0.0,
                        help="Video offset in seconds (video_time = audio_time + offset)")
    parser.add_argument("--load", "-l", help="Load existing regions from .regions.py file")
    args = parser.parse_args()

    existing = None
    if args.load:
        # Load regions from a file containing DRONE_REGIONS = [...]
        ns = {}
        exec(Path(args.load).read_text(), ns)
        existing = ns.get("DRONE_REGIONS", [])
        print(f"Loaded {len(existing)} existing regions")

    marker = RegionMarker(args.audio, args.video, args.offset, existing)
    marker.run()


if __name__ == "__main__":
    main()
