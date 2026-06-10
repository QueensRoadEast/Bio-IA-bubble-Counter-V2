"""Single-window Tkinter GUI for the bubble counter."""

import csv
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .detector import BubbleDetector
from .engine import PlaybackEngine
from .perf import hw_mode_string, setup_performance
from .video_reader import is_supported_video, list_videos_in_folder

POLL_MS = 16            # ~60 Hz UI refresh
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]


class BubbleCounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bubble Counter - IB Biology IA")
        self.root.geometry("1280x800")
        self.root.minsize(1040, 680)

        self.perf = setup_performance()
        self.detector = BubbleDetector(use_opencl=self.perf["opencl"])
        self.engine = PlaybackEngine(self.detector)
        self.engine.start()

        # Display/filter state
        self.conf_threshold = tk.DoubleVar(value=40.0)     # percent
        self.min_size = tk.DoubleVar(value=200.0)          # px^2
        self.speed_var = tk.StringVar(value="1.0x")
        self.cv_on = tk.BooleanVar(value=True)
        self.mark_mode = tk.BooleanVar(value=False)
        self.auto_advance = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Open a video or folder to begin.")
        self.hw_var = tk.StringVar(value="Acceleration: " + hw_mode_string(self.perf))
        self.count_var = tk.StringVar(value="Counted: 0   Shown: 0")

        self.detector.min_area = self.min_size.get()

        self._photo = None
        self._disp_scale = 1.0
        self._disp_off = (0, 0)
        self._last_drawn_index = -1
        self._dirty = True
        self._table_sig = None
        self._folder_videos = []
        self._scrubbing = False
        self._updating_scale = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(POLL_MS, self._poll)

    # ------------------------------------------------------------- layout

    def _build_ui(self):
        self._build_toolbar()

        main = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 4))

        left = ttk.Frame(main)
        right = ttk.Frame(main, width=380)
        main.add(left, weight=3)
        main.add(right, weight=1)

        self._build_preview(left)
        self._build_side(right)
        self._build_statusbar()

    def _build_toolbar(self):
        bar = ttk.Frame(self.root)
        bar.pack(fill=tk.X, padx=6, pady=6)

        ttk.Button(bar, text="Open Video", command=self._open_video).pack(side=tk.LEFT)
        ttk.Button(bar, text="Open Folder", command=self._open_folder).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Checkbutton(bar, text="CV Detection", variable=self.cv_on,
                        command=self._on_cv_toggle).pack(side=tk.LEFT)
        ttk.Checkbutton(bar, text="Mark bubble (+)", variable=self.mark_mode,
                        command=self._on_mark_toggle).pack(side=tk.LEFT, padx=(8, 12))

        ttk.Button(bar, text="Reset Learning", command=self._reset_learning).pack(side=tk.LEFT)
        ttk.Button(bar, text="Reset Data", command=self._reset_data).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Export CSV", command=self._export_csv).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Checkbutton(bar, text="Auto-advance folder",
                        variable=self.auto_advance).pack(side=tk.RIGHT)

    def _build_preview(self, parent):
        self.canvas = tk.Canvas(parent, bg="#101418", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Transport row: -1 frame | play | scrubber | +1 frame
        transport = ttk.Frame(parent)
        transport.pack(fill=tk.X, pady=(6, 0))
        transport.columnconfigure(2, weight=1)

        ttk.Button(transport, text="-1 frame", width=8,
                   command=lambda: self.engine.step(-1)).grid(row=0, column=0, padx=2)
        self.play_btn = ttk.Button(transport, text="Play", width=7, command=self._toggle_play)
        self.play_btn.grid(row=0, column=1, padx=2)

        self.scrub_var = tk.DoubleVar(value=0.0)
        self.scrubber = ttk.Scale(transport, from_=0, to=1, orient=tk.HORIZONTAL,
                                  variable=self.scrub_var, command=self._on_scrub)
        self.scrubber.grid(row=0, column=2, sticky="ew", padx=6)
        self.scrubber.bind("<ButtonPress-1>", self._on_scrub_press)
        self.scrubber.bind("<ButtonRelease-1>", self._on_scrub_release)

        ttk.Button(transport, text="+1 frame", width=8,
                   command=lambda: self.engine.step(1)).grid(row=0, column=3, padx=2)

        ttk.Label(transport, text="Speed").grid(row=0, column=4, padx=(10, 2))
        speed = ttk.Combobox(transport, textvariable=self.speed_var, width=6, state="readonly",
                             values=[f"{s}x" for s in SPEEDS])
        speed.grid(row=0, column=5, padx=2)
        speed.bind("<<ComboboxSelected>>", self._on_speed)

        # Sliders (wide, never squished): each on its own full-width row.
        sliders = ttk.LabelFrame(parent, text="Detection controls")
        sliders.pack(fill=tk.X, pady=(8, 0))
        sliders.columnconfigure(1, weight=1)

        ttk.Label(sliders, text="Confidence threshold").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Scale(sliders, from_=0, to=100, orient=tk.HORIZONTAL,
                  variable=self.conf_threshold, command=self._on_conf).grid(
                      row=0, column=1, sticky="ew", padx=6)
        self.conf_label = ttk.Label(sliders, text="40%", width=7)
        self.conf_label.grid(row=0, column=2, sticky="e", padx=6)

        ttk.Label(sliders, text="Minimum bubble size (area px\u00b2)").grid(
            row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Scale(sliders, from_=0, to=4000, orient=tk.HORIZONTAL,
                  variable=self.min_size, command=self._on_minsize).grid(
                      row=1, column=1, sticky="ew", padx=6)
        self.size_label = ttk.Label(sliders, text="200", width=7)
        self.size_label.grid(row=1, column=2, sticky="e", padx=6)

    def _build_side(self, parent):
        files_frame = ttk.LabelFrame(parent, text="Folder")
        files_frame.pack(fill=tk.BOTH, expand=False, pady=(0, 4))
        self.file_list = tk.Listbox(files_frame, height=8, activestyle="dotbox")
        self.file_list.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.file_list.bind("<Double-Button-1>", self._on_file_pick)
        self.file_list.bind("<Return>", self._on_file_pick)

        table_frame = ttk.LabelFrame(parent, text="Counted bubble events")
        table_frame.pack(fill=tk.BOTH, expand=True)
        cols = ("id", "video", "conf", "time", "frame", "rise")
        self.table = ttk.Treeview(table_frame, columns=cols, show="headings", height=12)
        headings = {
            "id": ("ID", 50), "video": ("Video", 110), "conf": ("Conf", 55),
            "time": ("Time(s)", 65), "frame": ("Frame", 60), "rise": ("Rise px", 60),
        }
        for c, (text, width) in headings.items():
            self.table.heading(c, text=text)
            self.table.column(c, width=width, anchor=tk.CENTER)
        vsb = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.table.yview)
        self.table.configure(yscrollcommand=vsb.set)
        self.table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0), pady=4)
        vsb.pack(side=tk.RIGHT, fill=tk.Y, pady=4)

    def _build_statusbar(self):
        bar = ttk.Frame(self.root)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(bar, textvariable=self.status_var, anchor="w").pack(side=tk.LEFT, padx=8)
        ttk.Label(bar, textvariable=self.hw_var, anchor="e").pack(side=tk.RIGHT, padx=8)
        ttk.Label(bar, textvariable=self.count_var, anchor="e").pack(side=tk.RIGHT, padx=8)

    # ------------------------------------------------------------- actions

    def _open_video(self):
        path = filedialog.askopenfilename(
            title="Open video",
            filetypes=[("Video files",
                        "*.mov *.mp4 *.m4v *.avi *.mkv *.webm *.wmv *.mpg *.mpeg *.mts *.m2ts"),
                       ("All files", "*.*")])
        if path:
            self.file_list.delete(0, tk.END)
            self._folder_videos = []
            self._load(path)

    def _open_folder(self):
        folder = filedialog.askdirectory(title="Open folder of videos")
        if not folder:
            return
        self._folder_videos = list_videos_in_folder(folder)
        self.file_list.delete(0, tk.END)
        for p in self._folder_videos:
            self.file_list.insert(tk.END, os.path.basename(p))
        if self._folder_videos:
            self.file_list.selection_set(0)
            self._load(self._folder_videos[0])
        else:
            messagebox.showinfo("Open Folder", "No supported videos found in that folder.")

    def _on_file_pick(self, _event=None):
        sel = self.file_list.curselection()
        if sel and self._folder_videos:
            self._load(self._folder_videos[sel[0]])

    def _load(self, path):
        self.status_var.set(f"Loading {os.path.basename(path)} ...")
        self._last_drawn_index = -1
        self._dirty = True
        self.engine.load(path)

    def _toggle_play(self):
        self.engine.toggle_play()

    def _on_speed(self, _event=None):
        self.engine.set_speed(float(self.speed_var.get().rstrip("x")))

    def _on_cv_toggle(self):
        self.engine.cv_enabled = self.cv_on.get()
        self._dirty = True

    def _on_mark_toggle(self):
        self.canvas.config(cursor="tcross" if self.mark_mode.get() else "")

    def _on_conf(self, _value=None):
        self.conf_label.config(text=f"{int(round(self.conf_threshold.get()))}%")
        self._dirty = True
        self._table_sig = None  # force table refilter

    def _on_minsize(self, _value=None):
        val = self.min_size.get()
        self.size_label.config(text=str(int(round(val))))
        self.detector.min_area = float(val)
        self._dirty = True

    def _reset_learning(self):
        self.detector.reset_learning()
        self.status_var.set("Manual-mark learning reset.")

    def _reset_data(self):
        self.detector.clear_events()
        self._table_sig = None
        self.status_var.set("Counted data cleared.")

    def _export_csv(self):
        events = self._filtered_events()
        if not events:
            messagebox.showinfo("Export CSV", "No bubble events to export at the current threshold.")
            return
        path = filedialog.asksaveasfilename(
            title="Export CSV", defaultextension=".csv",
            filetypes=[("CSV", "*.csv")], initialfile="bubble_events.csv")
        if not path:
            return
        fields = ["video", "id", "confidence", "time", "frame",
                  "rise_px", "frames_tracked", "manual"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for ev in events:
                writer.writerow({k: ev.get(k, "") for k in fields})
        self.status_var.set(f"Exported {len(events)} events to {os.path.basename(path)}")

    # ------------------------------------------------------------- scrubber

    def _on_scrub_press(self, _event):
        self._scrubbing = True

    def _on_scrub_release(self, _event):
        self._scrubbing = False
        self.engine.request_seek(int(round(self.scrub_var.get())))

    def _on_scrub(self, _value=None):
        if self._updating_scale:
            return
        # Dragging: seek live but off the UI thread (engine coalesces requests).
        self.engine.request_seek(int(round(self.scrub_var.get())))

    # ------------------------------------------------------------- click/mark

    def _on_canvas_click(self, event):
        if not self.mark_mode.get():
            return
        scale = self._disp_scale
        ox, oy = self._disp_off
        if scale <= 0:
            return
        fx = (event.x - ox) / scale
        fy = (event.y - oy) / scale
        ev = self.detector.mark_manual(fx, fy)
        if ev is not None:
            self.status_var.set(f"Marked bubble #{ev['id']} (manual).")
            self._table_sig = None
            self._dirty = True

    # ------------------------------------------------------------- poll loop

    def _filtered_events(self):
        thr = self.conf_threshold.get() / 100.0
        return [e for e in self.detector.get_events() if e["confidence"] >= thr]

    def _poll(self):
        try:
            self._update_view()
        finally:
            self.root.after(POLL_MS, self._poll)

    def _update_view(self):
        if self.engine.load_error:
            messagebox.showerror("Video error", self.engine.load_error)
            self.status_var.set("Failed to load video.")
            self.engine.load_error = None
            return

        self.play_btn.config(text="Pause" if self.engine.playing else "Play")

        snap = self.engine.snapshot()
        if snap is not None:
            self._update_scrubber(snap)
            if self._dirty or snap.frame_index != self._last_drawn_index:
                self._draw_frame(snap)
                self._last_drawn_index = snap.frame_index
                self._dirty = False
            tsec = snap.time
            self.status_var.set(
                f"{os.path.basename(self.engine.video_path or '')}  |  "
                f"frame {snap.frame_index + 1}/{snap.total_frames}  |  "
                f"t={tsec:5.2f}s  |  {'PLAY' if self.engine.playing else 'PAUSE'}")

        if self.engine.end_reached and self.auto_advance.get():
            self._advance_folder()

        self._refresh_table()

    def _update_scrubber(self, snap):
        total = max(1, snap.total_frames - 1)
        if float(self.scrubber.cget("to")) != float(total):
            self.scrubber.config(to=total)
        if not self._scrubbing:
            self._updating_scale = True
            self.scrub_var.set(snap.frame_index)
            self._updating_scale = False

    def _advance_folder(self):
        if not self._folder_videos:
            return
        cur = self.engine.video_path
        try:
            idx = self._folder_videos.index(cur)
        except ValueError:
            return
        if idx + 1 < len(self._folder_videos):
            self.file_list.selection_clear(0, tk.END)
            self.file_list.selection_set(idx + 1)
            self._load(self._folder_videos[idx + 1])
            self.engine.playing = True

    # ------------------------------------------------------------- rendering

    def _draw_frame(self, snap):
        frame = snap.frame
        thr = self.conf_threshold.get() / 100.0
        min_area = self.min_size.get()
        vis = frame.copy()

        shown = 0
        for det in snap.detections:
            if det["confidence"] < thr or det["area"] < min_area:
                continue
            x, y, w, h = det["bbox"]
            p1 = (int(x), int(y))
            p2 = (int(x + w), int(y + h))
            if det["counted"]:
                cv2.rectangle(vis, p1, p2, (0, 220, 0), 2)
                label = f"#{det['id']} {det['confidence']*100:.0f}%"
                cv2.putText(vis, label, (int(x), max(12, int(y) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
                shown += 1
            else:
                cv2.rectangle(vis, p1, p2, (0, 0, 230), 2)

        self.count_var.set(
            f"Counted: {len(self.detector.get_events())}   "
            f"Shown(\u2265thr): {len(self._filtered_events())}")

        self._blit(vis)

    def _blit(self, frame_bgr):
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        fh, fw = frame_bgr.shape[:2]
        scale = min(cw / fw, ch / fh)
        dw, dh = max(1, int(fw * scale)), max(1, int(fh * scale))
        resized = cv2.resize(frame_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self._disp_scale = scale
        self._disp_off = (ox, oy)
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._photo)

    def _refresh_table(self):
        events = self._filtered_events()
        sig = (len(events), round(self.conf_threshold.get(), 1))
        if sig == self._table_sig:
            return
        self._table_sig = sig
        self.table.delete(*self.table.get_children())
        for ev in events:
            self.table.insert("", tk.END, values=(
                ev["id"], ev["video"], f"{ev['confidence']*100:.0f}%",
                f"{ev['time']:.2f}", ev["frame"], ev["rise_px"]))

    def _on_close(self):
        self.engine.stop()
        self.root.after(60, self.root.destroy)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    BubbleCounterApp(root)
    root.mainloop()
