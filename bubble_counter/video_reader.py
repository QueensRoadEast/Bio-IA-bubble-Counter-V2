"""Video reading: FFmpeg-backed OpenCV reader (primary) with an imageio-ffmpeg pipe fallback.

Both readers expose the same small interface:
    fps, frame_count, width, height, pos, backend_name
    read() -> BGR ndarray or None at end of stream
    seek(frame_index)
    release()
"""

import os

import cv2
import numpy as np

SUPPORTED_EXTS = {
    ".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm",
    ".wmv", ".mpg", ".mpeg", ".mts", ".m2ts",
}


def is_supported_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in SUPPORTED_EXTS


def list_videos_in_folder(folder: str) -> list:
    try:
        names = sorted(os.listdir(folder), key=str.lower)
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names
            if is_supported_video(os.path.join(folder, n))
            and os.path.isfile(os.path.join(folder, n))]


class OpenCVReader:
    """cv2.VideoCapture forced onto the FFmpeg backend (decodes H.265 .mov etc.)."""

    def __init__(self, path: str):
        self.path = path
        self.backend_name = "FFmpeg (OpenCV)"
        self.cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(path)
            self.backend_name = "OpenCV (default)"
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video: {path}")

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 and fps == fps else 30.0
        self.frame_count = max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.pos = 0

        # Probe one frame so a broken container falls through to the fallback reader.
        frame = self.read()
        if frame is None:
            self.release()
            raise IOError(f"FFmpeg backend cannot decode: {path}")
        self.seek(0)

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        self.pos += 1
        return frame

    def seek(self, frame_index: int):
        frame_index = max(0, frame_index)
        if self.frame_count > 0:
            frame_index = min(frame_index, self.frame_count - 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        self.pos = frame_index

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FFmpegPipeReader:
    """Raw-frame pipe from the imageio-ffmpeg binary. Seeks by respawning with -ss."""

    def __init__(self, path: str):
        import imageio_ffmpeg

        self._ffmpeg = imageio_ffmpeg
        self.path = path
        self.backend_name = "FFmpeg (pipe)"

        gen = imageio_ffmpeg.read_frames(path)
        meta = next(gen)
        gen.close()

        fps = float(meta.get("fps", 0) or 0)
        self.fps = fps if fps > 0 else 30.0
        w, h = meta.get("size", (0, 0))
        self.width, self.height = int(w), int(h)
        duration = float(meta.get("duration", 0) or 0)
        self.frame_count = int(duration * self.fps) if duration > 0 else 0
        self.pos = 0
        self._gen = None
        self._open_at(0)

    def _open_at(self, frame_index: int):
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
        input_params = []
        if frame_index > 0:
            input_params = ["-ss", f"{frame_index / self.fps:.6f}"]
        self._gen = self._ffmpeg.read_frames(self.path, input_params=input_params)
        next(self._gen)  # metadata
        self.pos = frame_index

    def read(self):
        try:
            data = next(self._gen)
        except (StopIteration, RuntimeError):
            return None
        frame = np.frombuffer(data, dtype=np.uint8)
        expected = self.height * self.width * 3
        if frame.size != expected:
            return None
        frame = frame.reshape((self.height, self.width, 3))
        self.pos += 1
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def seek(self, frame_index: int):
        frame_index = max(0, frame_index)
        if self.frame_count > 0:
            frame_index = min(frame_index, self.frame_count - 1)
        self._open_at(frame_index)

    def release(self):
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None


def open_video(path: str):
    """Open with the FFmpeg-backed reader, falling back to the raw pipe reader."""
    try:
        return OpenCVReader(path)
    except (IOError, cv2.error):
        return FFmpegPipeReader(path)
