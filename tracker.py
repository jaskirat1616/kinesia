"""Simple multi-object tracker for Hoop-Vision.

Assigns persistent IDs to detected players/ball across frames using
IoU-based matching, and computes per-track speed and distance traveled.

Speed is reported in pixels-per-second (px/s) using the source FPS, and
also as an approximate feet-per-second value when a pixels-per-foot scale
is provided (derived from the rim width if known).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from detector import Detection


@dataclass
class Track:
    track_id: int
    label: str
    xyxy: Tuple[float, float, float, float]
    confidence: float
    # Bottom-center of the box (feet position), used for court mapping.
    feet: Tuple[float, float]
    # Smoothed speed in px/s.
    speed_px_s: float = 0.0
    # Total distance traveled in pixels.
    distance_px: float = 0.0
    # Frames since last match (for stale-track removal).
    missed: int = 0
    # Recent feet positions for speed smoothing.
    _history: List[Tuple[float, float, float]] = field(default_factory=list)


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """IoU-based tracker with per-track speed/distance."""

    def __init__(self, fps: float = 30.0, max_missed: int = 30,
                 iou_threshold: float = 0.25,
                 pixels_per_foot: Optional[float] = None):
        self.fps = max(1.0, fps)
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self.pixels_per_foot = pixels_per_foot
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, dets: List[Detection],
               timestamp_s: float) -> List[Track]:
        # Split detections by label so players don't match to the ball.
        active: List[Track] = []
        for label in ("player", "ball", "rim"):
            dets_l = [d for d in dets if d.label == label]
            tracks_l = [t for t in self._tracks.values() if t.label == label]
            active.extend(self._match_label(label, dets_l, tracks_l, timestamp_s))
        # Age out stale tracks.
        for tid in list(self._tracks.keys()):
            if self._tracks[tid].missed > self.max_missed:
                del self._tracks[tid]
        return active

    def _match_label(self, label: str, dets: List[Detection],
                     tracks: List[Track], t_s: float) -> List[Track]:
        if not dets:
            for tr in tracks:
                tr.missed += 1
            return [t for t in tracks if t.missed <= self.max_missed]

        if not tracks:
            # All detections spawn new tracks.
            for d in dets:
                self._add(d, t_s)
            return [t for t in self._tracks.values() if t.label == label]

        # Greedy IoU matching.
        used_d = [False] * len(dets)
        used_t = [False] * len(tracks)
        # Score matrix
        scores = np.zeros((len(tracks), len(dets)))
        for i, tr in enumerate(tracks):
            for j, d in enumerate(dets):
                scores[i, j] = _iou(tr.xyxy, d.xyxy)

        # Greedy: pick highest IoU pairs above threshold.
        flat = np.argsort(-scores, axis=None)
        for idx in flat:
            i, j = divmod(idx, len(dets))
            if used_t[i] or used_d[j]:
                continue
            if scores[i, j] < self.iou_threshold:
                break
            used_t[i] = True
            used_d[j] = True
            self._update_track(tracks[i], dets[j], t_s)

        # Unmatched tracks -> increment missed
        for i, tr in enumerate(tracks):
            if not used_t[i]:
                tr.missed += 1

        # Unmatched detections -> new tracks
        for j, d in enumerate(dets):
            if not used_d[j]:
                self._add(d, t_s)

        return [t for t in self._tracks.values()
                if t.label == label and t.missed <= self.max_missed]

    def _feet(self, d: Detection) -> Tuple[float, float]:
        x1, y1, x2, y2 = d.xyxy
        return ((x1 + x2) / 2.0, y2)

    def _add(self, d: Detection, t_s: float):
        feet = self._feet(d)
        tr = Track(track_id=self._next_id, label=d.label, xyxy=d.xyxy,
                   confidence=d.confidence, feet=feet)
        tr._history.append((feet[0], feet[1], t_s))
        self._tracks[self._next_id] = tr
        self._next_id += 1

    def _update_track(self, tr: Track, d: Detection, t_s: float):
        tr.xyxy = d.xyxy
        tr.confidence = d.confidence
        tr.missed = 0
        new_feet = self._feet(d)
        # Speed: displacement over dt, smoothed.
        if tr._history:
            lx, ly, lt = tr._history[-1]
            dt = max(1e-3, t_s - lt)
            dist = np.hypot(new_feet[0] - lx, new_feet[1] - ly)
            inst_speed = dist / dt
            tr.speed_px_s = 0.7 * tr.speed_px_s + 0.3 * inst_speed
            tr.distance_px += dist
        tr.feet = new_feet
        tr._history.append((new_feet[0], new_feet[1], t_s))
        if len(tr._history) > 60:
            tr._history.pop(0)

    def speed_fps(self, tr: Track) -> Optional[float]:
        """Speed in feet/sec if pixels_per_foot is known."""
        if not self.pixels_per_foot:
            return None
        return tr.speed_px_s / self.pixels_per_foot

    def distance_ft(self, tr: Track) -> Optional[float]:
        if not self.pixels_per_foot:
            return None
        return tr.distance_px / self.pixels_per_foot
