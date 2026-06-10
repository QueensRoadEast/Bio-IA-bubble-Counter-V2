"""Playback engine: decoding, detection, and seeking on a worker thread.

The Tk GUI never touches the video reader directly. It posts requests
(load / seek / play / pause) and polls `snapshot()` from its event loop, so
the UI stays responsive no matter how slow decoding or detection is.
"""

import os
import threading
import time

from .video_reader import open_video


class Snapshot:
    __slots__ = ("frame", "detections", "frame_index", "time", "total_frames")

    def __init__(self, frame, detections, frame_index, t, total_frames):
        self.frame = frame              # BGR ndarray
        self.detections = detections    # list of display dicts
        self.frame_index = frame_index
        self.time = t
        self.total_frames = total_frames


class PlaybackEngine(threading.Thread):
    def __init__(self, detector):
        super().__init__(daemon=True, name="PlaybackEngine")
        self.detector = detector
        self._lock = threading.Lock()

        self._reader = None
        self._load_request = None
        self._seek_request = None
        self._stop = False

        self.playing = False
        self.speed = 1.0
        self.cv_enabled = True

        self._snapshot = None
        self.video_path = None
        self.fps = 30.0
        self.total_frames = 0
        self.end_reached = False
        self.load_error = None

    # ------------------------------------------------------------- requests

    def load(self, path):
        with self._lock:
            self._load_request = path

    def request_seek(self, frame_index):
        with self._lock:
            self._seek_request = max(0, int(frame_index))

    def step(self, delta):
        snap = self.snapshot()
        if snap is None:
            return
        self.playing = False
        self.request_seek(snap.frame_index + delta)

    def toggle_play(self):
        if self._reader is not None:
            self.playing = not self.playing

    def set_speed(self, speed):
        self.speed = max(0.05, float(speed))

    def snapshot(self):
        with self._lock:
            return self._snapshot

    def stop(self):
        self._stop = True

    # ------------------------------------------------------------- worker

    def _do_load(self, path):
        if self._reader is not None:
            self._reader.release()
            self._reader = None
        self.load_error = None
        try:
            reader = open_video(path)
        except Exception as exc:  # noqa: BLE001 - surface any decode failure
            self.load_error = str(exc)
            self._reader = None
            return
        self._reader = reader
        self.video_path = path
        self.fps = reader.fps
        self.total_frames = reader.frame_count
        self.playing = False
        self.end_reached = False
        self.detector.set_video(os.path.basename(path))
        frame = reader.read()
        if frame is not None:
            self._render(frame, reader.pos - 1)

    def _do_seek(self, frame_index):
        if self._reader is None:
            return
        self.detector.reset_motion()
        self._reader.seek(frame_index)
        frame = self._reader.read()
        if frame is not None:
            self.end_reached = False
            self._render(frame, self._reader.pos - 1)

    def _render(self, frame, frame_index):
        t = frame_index / self.fps if self.fps else 0.0
        if self.cv_enabled:
            detections, _ = self.detector.process(frame, frame_index, t)
        else:
            detections = []
        total = self.total_frames or (frame_index + 1)
        with self._lock:
            self._snapshot = Snapshot(frame, detections, frame_index, t, total)

    def run(self):
        while not self._stop:
            with self._lock:
                load = self._load_request
                self._load_request = None
                seek = self._seek_request
                self._seek_request = None

            if load is not None:
                self._do_load(load)
                continue
            if seek is not None:
                self._do_seek(seek)
                continue

            if self._reader is None or not self.playing:
                time.sleep(0.005)
                continue

            frame_start = time.perf_counter()
            frame = self._reader.read()
            if frame is None:
                self.playing = False
                self.end_reached = True
                time.sleep(0.01)
                continue
            self._render(frame, self._reader.pos - 1)

            target_dt = 1.0 / (self.fps * self.speed) if self.fps else 0.016
            elapsed = time.perf_counter() - frame_start
            remaining = target_dt - elapsed
            if remaining > 0:
                time.sleep(remaining)
