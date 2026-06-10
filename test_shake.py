"""Synthetic sanity checks for shake rejection and ghost filtering."""
import math

import cv2
import numpy as np

from bubble_counter.detector import BubbleDetector

W, H = 1280, 720
rng = np.random.default_rng(7)

# Textured static background so phase correlation has something to lock onto.
base = rng.integers(40, 110, size=(H + 200, W + 200), dtype=np.uint8)
base = cv2.GaussianBlur(base, (0, 0), 3)
base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def frame_at(ox, oy, bubble_xy=None):
    f = base[100 + oy:100 + oy + H, 100 + ox:100 + ox + W].copy()
    if bubble_xy is not None:
        x, y = bubble_xy
        cv2.circle(f, (int(x), int(y)), 14, (230, 230, 230), -1)
        cv2.circle(f, (int(x), int(y)), 14, (20, 20, 20), 2)  # dark rim
    return f


def run(name, frames):
    det = BubbleDetector(use_opencl=False)
    det.set_video(name)
    for i, fr in enumerate(frames):
        det.process(fr, i, i / 30.0)
    return len(det.get_events())


# 1. Steady camera, one rising bubble -> expect exactly 1 event.
frames = [frame_at(0, 0, (600, 650 - 8 * i)) for i in range(40)]
n = run("steady_bubble", frames)
print(f"steady camera + rising bubble: {n} events (expect 1)")

# 2. Shaking camera, no bubbles -> expect 0 events.
frames = []
for i in range(60):
    ox = int(8 * math.sin(i * 1.7)) if i % 3 else 0
    oy = int(6 * math.cos(i * 2.3)) if i % 4 else 0
    frames.append(frame_at(ox, oy))
n = run("shake_only", frames)
print(f"shaking camera, no bubbles: {n} events (expect 0)")

# 3. Steady camera with a bright soft ghost drifting upward -> expect 0.
frames = []
for i in range(40):
    f = base[100:100 + H, 100:100 + W].copy()
    g = np.zeros((H, W), np.float32)
    cv2.circle(g, (400, 600 - 6 * i), 26, 1.0, -1)
    g = cv2.GaussianBlur(g, (0, 0), 9)
    f = np.clip(f.astype(np.float32) + (g * 150)[..., None], 0, 255).astype(np.uint8)
    frames.append(f)
n = run("ghost", frames)
print(f"steady camera + soft bright ghost: {n} events (expect 0)")

# 4. Mildly shaking camera with one rising bubble -> still expect 1 event.
frames = []
for i in range(50):
    ox = int(3 * math.sin(i * 1.3))
    oy = int(2 * math.cos(i * 1.9))
    frames.append(frame_at(ox, oy, (600, 650 - 7 * i)))
n = run("shake_plus_bubble", frames)
print(f"mild shake + rising bubble: {n} events (expect 1)")
