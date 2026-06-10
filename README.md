# Bubble Counter — IB Biology IA

Counts the **rate of photosynthesis** of an aquatic plant by counting rising
oxygen bubbles in video footage. The experiment varies the distance between the
light source and the plant; the measured quantity is **bubbles produced per
minute**.

The program does **not** count how many bubbles are visible in a frame. It
counts *bubble events*: each distinct rising bubble is counted **once**, at the
moment it first appears, and is then tracked so it is never re-counted while it
stays visible. Only **moving / rising** bubbles count — static bright spots,
reflections, and stationary objects are ignored.

## How it works

Footage is filmed on a fixed tripod, so motion is isolated with:

- **Background subtraction** (MOG2) **AND** **frame differencing** (previous vs.
  current frame). Requiring both rejects static bright spots by construction.
- Morphological cleanup, then contour filtering by **size / aspect**, with
  **circularity / extent / brightness / edge** features feeding a confidence
  score.
- **Centroid tracking** with an **upward-motion check**: a track is counted once
  it has been seen for a few frames and has risen, then never re-counted.

The motion/mask stage runs on the **Radeon 780M iGPU via OpenCL** (OpenCV
`UMat`) when available, with an automatic CPU fallback. OpenCV CPU optimizations
and all-core multithreading are enabled at startup. The active mode is shown in
the status bar.

## Install

```bash
pip install -r requirements.txt
```

(Python 3.10+; tested on Python 3.14. Tkinter ships with the standard CPython
installer.)

## Run

```bash
python -m bubble_counter
```

## Workflow

1. **Open Video** or **Open Folder** (folder mode lists clips; double-click or
   press Enter to load one; tick *Auto-advance folder* to chain them).
2. Press **Play** (60 fps target; pick a **speed** from 0.25x–4x).
3. Tune detection:
   - **Confidence threshold** — hides detections *and* table rows below it,
     live, in both the preview and the data table.
   - **Minimum bubble size (area px²)** — filters out small noise; defaults to a
     deliberately large value, generous range, left-to-right.
4. Boxes: **red** = detected moving candidate, **green (with ID)** = a counted
   rising bubble.
5. **Mark bubble (+)** — turn on, then click a bubble the detector missed. It is
   counted immediately, tracked in following frames, and its visual traits are
   **learned** so similar future bubbles get a confidence boost. **Reset
   Learning** clears what was learned.
6. **CV Detection** toggle — play with detection on or off (off = video plays,
   no new boxes/counts).
7. **Timeline / scrubber** under the preview to navigate; **-1 frame** /
   **+1 frame** step buttons flank it. Seeking happens off the UI thread, so the
   window never freezes.
8. **Export CSV** — one row per counted bubble event.

> Tip: for a clean count, play a clip through once from the start. Scrubbing
> backwards and replaying can re-count bubbles; use **Reset Data** to start a
> fresh count for a clip.

## CSV columns

`video, id, confidence, time, frame, rise_px, frames_tracked, manual`

To get **bubbles per minute** for a distance, count the rows for that clip and
divide by the clip length in minutes (or filter by the time column).

## Supported formats

H.265 `.mov` plus `mp4, m4v, avi, mkv, webm, wmv, mpg/mpeg, mts, m2ts`. Decoding
prefers OpenCV's bundled **FFmpeg** backend; an `imageio-ffmpeg` raw-pipe reader
is the fallback for containers OpenCV cannot open.

## Module layout

| Module | Responsibility |
| --- | --- |
| `bubble_counter/perf.py` | OpenCL + multithreading setup, HW mode string |
| `bubble_counter/video_reader.py` | FFmpeg-backed reader + pipe fallback, seeking |
| `bubble_counter/detector.py` | motion mask, contour filtering, tracking, counting, learning |
| `bubble_counter/engine.py` | off-thread decode / detect / seek playback engine |
| `bubble_counter/gui.py` | single-window Tkinter UI |
| `bubble_counter/__main__.py` | `python -m bubble_counter` entry point |
