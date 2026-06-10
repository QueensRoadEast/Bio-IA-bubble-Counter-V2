"""Bubble detection, tracking, event counting, and manual-mark online learning.

Pipeline per frame:
  1. Global camera-motion estimate (phase correlation). The previous frame is
     shift-aligned before differencing so camera shake does not light up the
     whole mask, and counting is suppressed for a few frames around a shake.
  2. Background subtraction (MOG2) AND frame differencing -> moving-pixel mask.
     The AND of both rejects static bright spots / reflections by construction.
  3. Morphological cleanup, contour extraction.
  4. Contour filtering by size / aspect; circularity, extent etc. feed a
     confidence score (optionally boosted by learned manual-mark prototypes).
     Bright near-uniform discs (lens ghosts / flare) are rejected outright.
  5. Centroid tracking. A track is *counted* once, when it has been seen for a
     few frames and has shown net upward motion *relative to the camera*
     (accumulated global motion is subtracted, so shake-induced apparent
     movement never satisfies the rise requirement). It is never re-counted
     while it remains tracked.

The mask stage runs on the GPU via OpenCL (cv2.UMat) when available, with an
automatic CPU fallback.
"""

import math
import threading

import cv2
import numpy as np

# Processing resolution cap (longest side). Detections are mapped back to
# full-resolution coordinates.
PROC_MAX_DIM = 960

# Feature vector: log10(area), aspect, circularity, extent, brightness,
# contrast, edge density.  Scales define "how different is different" per
# feature for prototype similarity.
FEATURE_SCALES = np.array([0.45, 0.6, 0.25, 0.25, 55.0, 28.0, 0.25])

# Global-motion (camera shake) threshold, in processing-resolution pixels.
# Below it, shift-aligned differencing + camera-compensated rise handle the
# wobble and counting continues. Above it, motion blur/drag makes the frame
# useless: all detections are discarded and counting pauses briefly.
SHAKE_HARD = 6.0
PHASE_MIN_RESPONSE = 0.05  # below this the shift estimate is untrustworthy

# Minimum Sobel gradient magnitude (97th percentile over the blob) for a
# detection to count as a hard-edged object. Bubble rims score in the
# hundreds; defocused lens ghosts / flare and motion-blur smears score lower.
GHOST_MIN_SHARPNESS = 90.0


class Track:
    def __init__(self, tid, det, frame_index, t, manual=False, cam_dy=0.0):
        self.id = tid
        self.centroid = det["centroid"]
        self.bbox = det["bbox"]
        self.first_y = det["centroid"][1]
        # Accumulated camera vertical shift at creation; used to compute rise
        # relative to the scene rather than the (possibly shaking) camera.
        self.cam_dy_origin = cam_dy
        self.confidence = det["confidence"]
        self.first_frame = frame_index
        self.first_time = t
        self.last_frame = frame_index
        self.hits = 1
        self.misses = 0
        self.counted = False
        self.manual = manual
        self.features = det.get("features")

    def update(self, det, frame_index):
        self.centroid = det["centroid"]
        self.bbox = det["bbox"]
        self.confidence = max(self.confidence, det["confidence"])
        self.features = det.get("features", self.features)
        self.last_frame = frame_index
        self.hits += 1
        self.misses = 0

    @property
    def rise(self):
        """Net upward displacement in pixels (positive = moved up)."""
        return self.first_y - self.centroid[1]


class BubbleDetector:
    def __init__(self, use_opencl=True):
        self.lock = threading.Lock()

        # Tunable parameters (written by the GUI thread).
        self.min_area = 150.0      # px^2 in full-resolution coordinates
        self.diff_thresh = 10      # frame-difference binarization threshold

        # Fixed detection constants.
        self.max_area_frac = 0.05  # blobs larger than 5% of the frame are not bubbles
        self.min_aspect, self.max_aspect = 0.25, 4.0
        self.min_hits = 2          # frames seen before a track can be counted
        self.min_rise = 4.0        # px of upward motion required to count
        self.max_misses = 8        # frames a track survives unseen
        self.match_dist = 70.0     # max centroid jump between frames (full-res px)
        self.warmup_frames = 3     # frames after (re)start with counting suppressed

        self.use_opencl = use_opencl
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        self.video_name = ""
        self.events = []           # all counted bubble events (dicts)
        self.prototypes = []       # learned feature vectors from manual marks

        self._next_id = 1
        self.reset_motion()

    # ------------------------------------------------------------- state

    def reset_motion(self):
        """Reset background model and tracks (used on load/seek)."""
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=True)
        self.prev_gray = None
        self._prev_f32 = None
        self._hann = None
        self.tracks = []
        self._warmup = self.warmup_frames
        self._shake_cooldown = 0
        self._cum_dx = 0.0   # accumulated camera shift, full-res px
        self._cum_dy = 0.0
        self._last_gray_full = None
        self._last_frame_index = 0
        self._last_time = 0.0

    def reset_learning(self):
        with self.lock:
            self.prototypes = []

    def clear_events(self):
        with self.lock:
            self.events = []
            self._next_id = 1

    def set_video(self, name):
        self.video_name = name
        self.reset_motion()

    # ------------------------------------------------------------- mask

    def _estimate_shift(self, gray):
        """Global camera translation (proc-px) between prev frame and this one."""
        cur_f32 = np.float32(gray) * (1.0 / 255.0)
        prev_f32 = self._prev_f32
        self._prev_f32 = cur_f32
        if prev_f32 is None or prev_f32.shape != cur_f32.shape:
            return (0.0, 0.0)
        if self._hann is None or self._hann.shape != gray.shape:
            self._hann = cv2.createHanningWindow(
                (gray.shape[1], gray.shape[0]), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(prev_f32, cur_f32, self._hann)
        if response < PHASE_MIN_RESPONSE or not (math.isfinite(dx) and math.isfinite(dy)):
            return (0.0, 0.0)
        return (dx, dy)

    def _motion_mask(self, gray, use_ocl, shift=(0.0, 0.0)):
        src = cv2.UMat(gray) if use_ocl else gray
        fg = self.bg.apply(src)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)  # drop shadows
        if self.prev_gray is not None:
            prev_np = self.prev_gray
            if abs(shift[0]) > 0.25 or abs(shift[1]) > 0.25:
                # Shift-align the previous frame so camera shake cancels out
                # in the difference image.
                m = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
                prev_np = cv2.warpAffine(
                    prev_np, m, (prev_np.shape[1], prev_np.shape[0]),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            prev = cv2.UMat(prev_np) if use_ocl else prev_np
            diff = cv2.absdiff(src, prev)
            _, diff = cv2.threshold(diff, self.diff_thresh, 255, cv2.THRESH_BINARY)
            diff = cv2.dilate(diff, self.k5)
            motion = cv2.bitwise_and(fg, diff)
        else:
            motion = fg
        motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, self.k3)
        motion = cv2.dilate(motion, self.k3)
        return motion.get() if use_ocl else motion

    # ------------------------------------------------------------- features

    @staticmethod
    def _feature_vector(d):
        return np.array([
            math.log10(d["area"] + 1.0),
            d["aspect"],
            d["circularity"],
            d["extent"],
            d["brightness"],
            d["contrast"],
            d["edge_density"],
        ])

    def _learned_similarity(self, vec):
        if not self.prototypes:
            return 0.0
        best = 0.0
        for proto in self.prototypes:
            dist2 = float(np.mean(((vec - proto) / FEATURE_SCALES) ** 2))
            best = max(best, math.exp(-dist2))
        return best

    def _roi_features(self, gray_full, x, y, w, h):
        x0, y0 = max(0, int(x)), max(0, int(y))
        roi = gray_full[y0:y0 + max(1, int(h)), x0:x0 + max(1, int(w))]
        if roi.size == 0:
            return 0.0, 0.0, 0.0
        brightness = float(roi.mean())
        contrast = float(roi.std())
        edges = cv2.Canny(roi, 50, 150)
        edge_density = float((edges > 0).mean())
        return brightness, contrast, edge_density

    def _is_soft_glow(self, gray, contour, x, y, w, h):
        """True if the blob has no sharp edge anywhere (soft glow).

        A real bubble always shows a crisp rim / specular highlight, so its
        region contains strong gradients. Lens ghosts and flare are defocused
        glows whose intensity ramps over many pixels, and motion-blur smears
        from camera drag are equally soft -- both lack any sharp edge.
        """
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(gray.shape[1], x + w + pad)
        y1 = min(gray.shape[0], y + h + pad)
        roi = gray[y0:y1, x0:x1]
        if roi.shape[0] < 8 or roi.shape[1] < 8:
            return False

        mask = np.zeros(roi.shape, np.uint8)
        cv2.drawContours(mask, [contour - np.array([[x0, y0]])], -1, 255, -1)
        region = cv2.dilate(mask, self.k3, iterations=2)
        if cv2.countNonZero(region) == 0:
            return False

        roi_f = roi.astype(np.float32)
        gx = cv2.Sobel(roi_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_f, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # 97th percentile instead of max so a couple of noisy pixels cannot
        # disguise a glow as a sharp-edged object.
        sharpness = float(np.percentile(mag[region > 0], 97))
        return sharpness < GHOST_MIN_SHARPNESS

    def _analyze_contour(self, contour, gray, gray_full, inv_scale, frame_area):
        area_p = cv2.contourArea(contour)
        if area_p <= 0:
            return None
        x, y, w, h = cv2.boundingRect(contour)
        area = area_p * inv_scale * inv_scale
        if area < self.min_area or area > frame_area * self.max_area_frac:
            return None
        aspect = w / float(h) if h > 0 else 0.0
        if not (self.min_aspect <= aspect <= self.max_aspect):
            return None

        perim = cv2.arcLength(contour, True)
        circularity = min(1.0, 4.0 * math.pi * area_p / (perim * perim)) if perim > 0 else 0.0
        extent = area_p / float(w * h) if w * h > 0 else 0.0

        fx, fy = x * inv_scale, y * inv_scale
        fw, fh = w * inv_scale, h * inv_scale
        brightness, contrast, edge_density = self._roi_features(gray_full, fx, fy, fw, fh)

        # Optical ghosting / lens flare: bright, near-uniform, soft-edged
        # round discs. Real bubbles have a defined rim (edges) and internal
        # contrast from refraction; ghosts are featureless glows.
        if (brightness > 160.0 and contrast < 22.0 and edge_density < 0.10
                and circularity > 0.5):
            return None
        if self._is_soft_glow(gray, contour, x, y, w, h):
            return None

        det = {
            "bbox": (fx, fy, fw, fh),
            "centroid": (fx + fw / 2.0, fy + fh / 2.0),
            "area": area,
            "aspect": aspect,
            "circularity": circularity,
            "extent": extent,
            "brightness": brightness,
            "contrast": contrast,
            "edge_density": edge_density,
        }

        aspect_score = max(0.0, 1.0 - abs(aspect - 1.0))
        base = 0.45 * circularity + 0.30 * extent + 0.25 * aspect_score
        vec = self._feature_vector(det)
        sim = self._learned_similarity(vec)
        det["confidence"] = min(1.0, base + (1.0 - base) * 0.6 * sim)
        det["features"] = vec
        return det

    # ------------------------------------------------------------- tracking

    def _track_rise(self, tr):
        """Net upward motion relative to the scene (camera shake removed)."""
        return tr.rise + (self._cum_dy - tr.cam_dy_origin)

    def _make_event(self, tr):
        return {
            "video": self.video_name,
            "id": tr.id,
            "confidence": tr.confidence,
            "time": tr.first_time,
            "frame": tr.first_frame,
            "rise_px": round(self._track_rise(tr), 1),
            "frames_tracked": tr.hits,
            "manual": tr.manual,
        }

    def _update_tracks(self, detections, frame_index, t, shift_full=(0.0, 0.0)):
        new_events = []
        matched = set()
        for det in detections:
            best, best_d = None, self.match_dist
            for tr in self.tracks:
                if id(tr) in matched:
                    continue
                # Predict the track position by the global camera shift so
                # matching survives a shaking camera.
                dx = tr.centroid[0] + shift_full[0] - det["centroid"][0]
                dy = tr.centroid[1] + shift_full[1] - det["centroid"][1]
                d = math.hypot(dx, dy)
                if d < best_d:
                    best, best_d = tr, d
            if best is not None:
                matched.add(id(best))
                best.update(det, frame_index)
            else:
                tr = Track(self._next_id, det, frame_index, t,
                           cam_dy=self._cum_dy)
                self._next_id += 1
                self.tracks.append(tr)
                matched.add(id(tr))

        for tr in self.tracks:
            if tr.last_frame != frame_index:
                tr.misses += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]

        if self._warmup > 0 or self._shake_cooldown > 0:
            self._warmup = max(0, self._warmup - 1)
            self._shake_cooldown = max(0, self._shake_cooldown - 1)
            return new_events

        for tr in self.tracks:
            if tr.counted or tr.misses > 0:
                continue
            if tr.manual or (tr.hits >= self.min_hits
                             and self._track_rise(tr) >= self.min_rise):
                tr.counted = True
                ev = self._make_event(tr)
                self.events.append(ev)
                new_events.append(ev)
        return new_events

    # ------------------------------------------------------------- API

    def process(self, frame_bgr, frame_index, t):
        """Run detection+tracking on one frame.

        Returns (display_list, new_events). display_list items:
        dict(bbox, confidence, counted, id, area).
        """
        with self.lock:
            h, w = frame_bgr.shape[:2]
            scale = min(1.0, PROC_MAX_DIM / float(max(w, h)))
            gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if scale < 1.0:
                gray = cv2.resize(gray_full, (int(w * scale), int(h * scale)),
                                  interpolation=cv2.INTER_AREA)
            else:
                gray = gray_full
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            shift = self._estimate_shift(gray)
            shake = math.hypot(shift[0], shift[1])

            try:
                mask = self._motion_mask(gray, self.use_opencl, shift)
            except cv2.error:
                self.use_opencl = False
                mask = self._motion_mask(gray, False, shift)
            self.prev_gray = gray

            inv_scale = 1.0 / scale
            shift_full = (shift[0] * inv_scale, shift[1] * inv_scale)
            self._cum_dx += shift_full[0]
            self._cum_dy += shift_full[1]
            if shake >= SHAKE_HARD:
                self._shake_cooldown = max(self._shake_cooldown, 3)

            detections = []
            if shake < SHAKE_HARD:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                frame_area = float(w * h)
                for c in contours:
                    det = self._analyze_contour(c, gray, gray_full,
                                                inv_scale, frame_area)
                    if det is not None:
                        detections.append(det)
            # else: violent shake -> motion blur smears everything; the frame
            # yields no trustworthy detections, tracks just take a miss.

            new_events = self._update_tracks(detections, frame_index, t, shift_full)

            self._last_gray_full = gray_full
            self._last_frame_index = frame_index
            self._last_time = t

            display = []
            for tr in self.tracks:
                if tr.last_frame == frame_index:
                    display.append({
                        "bbox": tr.bbox,
                        "confidence": tr.confidence,
                        "counted": tr.counted,
                        "id": tr.id if tr.counted else None,
                        "area": tr.bbox[2] * tr.bbox[3],
                    })
            return display, new_events

    def mark_manual(self, x, y):
        """Operator marked a bubble at full-resolution frame coords (x, y).

        Counts it immediately, makes the tracker follow it, and learns its
        visual traits. Returns the new event, or None if no frame seen yet.
        """
        with self.lock:
            if self._last_gray_full is None:
                return None
            frame_index, t = self._last_frame_index, self._last_time

            # Prefer an existing track whose box contains (or is near) the click.
            best, best_d = None, 60.0
            for tr in self.tracks:
                bx, by, bw, bh = tr.bbox
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    best, best_d = tr, 0.0
                    break
                d = math.hypot(tr.centroid[0] - x, tr.centroid[1] - y)
                if d < best_d:
                    best, best_d = tr, d

            if best is not None:
                best.manual = True
                best.confidence = max(best.confidence, 0.95)
                if best.features is not None:
                    self.prototypes.append(best.features)
                if not best.counted:
                    best.counted = True
                    ev = self._make_event(best)
                    self.events.append(ev)
                    return ev
                return None

            # No track nearby: create a manual track from a window at the click.
            size = max(16.0, 2.0 * math.sqrt(self.min_area))
            fx, fy = x - size / 2.0, y - size / 2.0
            brightness, contrast, edge_density = self._roi_features(
                self._last_gray_full, fx, fy, size, size)
            det = {
                "bbox": (fx, fy, size, size),
                "centroid": (float(x), float(y)),
                "area": size * size,
                "aspect": 1.0,
                "circularity": 0.8,
                "extent": 0.7,
                "brightness": brightness,
                "contrast": contrast,
                "edge_density": edge_density,
                "confidence": 0.95,
            }
            det["features"] = self._feature_vector(det)
            self.prototypes.append(det["features"])

            tr = Track(self._next_id, det, frame_index, t, manual=True,
                       cam_dy=self._cum_dy)
            self._next_id += 1
            tr.counted = True
            self.tracks.append(tr)
            ev = self._make_event(tr)
            self.events.append(ev)
            return ev

    def get_events(self):
        with self.lock:
            return list(self.events)