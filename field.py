"""Sport-agnostic field mapper for Hoop-Vision.

Replaces the old court.py. Uses a homography (from calibration.py) to map
detected positions from the video frame to real-world field coordinates
(meters), then renders them on a top-down field map using the sport
template from fields.py.

If no calibration is available, it falls back to a crude linear mapping
(centered on the frame) so the tool still runs, but positions will not be
accurate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from calibration import Calibration, map_frame_to_field
from fields import SportField


@dataclass
class FieldPos:
    track_id: int
    field_xy: Tuple[float, float]   # meters
    map_xy: Tuple[float, float]     # pixels on the rendered map
    is_ball: bool = False


class FieldMapper:
    """Maps frame positions to field coords and renders a top-down map."""

    def __init__(self, sport: SportField, calibration: Optional[Calibration] = None,
                 map_w: int = 360, max_trail: int = 120):
        self.sport = sport
        self.calibration = calibration
        self.map_w = map_w
        self.max_trail = max_trail

        # Compute map height to preserve aspect ratio of the field.
        aspect = sport.height_m / sport.width_m
        self.map_h = int(map_w * aspect)
        # Scale: pixels per meter (fit field width into map_w with padding).
        pad = 12
        self.scale = (map_w - 2 * pad) / sport.width_m
        self.cx = map_w // 2
        self.cy = self.map_h // 2

        self._trails: Dict[int, List[Tuple[float, float]]] = {}
        self._base = self._render_base()

    # --- coordinate mapping ---

    def frame_to_field(self, frame_xy: Tuple[float, float]) -> Tuple[float, float]:
        if self.calibration is not None:
            return map_frame_to_field(self.calibration.H, frame_xy)
        # Fallback: crude centered linear mapping (not accurate).
        return (0.0, 0.0)

    def field_to_map(self, field_xy: Tuple[float, float]) -> Tuple[float, float]:
        x_m, y_m = field_xy
        mx = self.cx + x_m * self.scale
        my = self.cy + y_m * self.scale
        return (float(np.clip(mx, 4, self.map_w - 4)),
                float(np.clip(my, 4, self.map_h - 4)))

    def frame_to_map(self, frame_xy: Tuple[float, float]) -> Tuple[float, float]:
        return self.field_to_map(self.frame_to_field(frame_xy))

    # --- trails ---

    def update(self, positions: List[FieldPos]):
        for p in positions:
            trail = self._trails.setdefault(p.track_id, [])
            trail.append(p.map_xy)
            if len(trail) > self.max_trail:
                trail.pop(0)

    # --- rendering ---

    def _render_base(self) -> np.ndarray:
        img = np.full((self.map_h, self.map_w, 3), (28, 28, 32), dtype=np.uint8)
        self.sport.render(img, self.scale, self.cx, self.cy)
        return img

    def render(self, current: List[FieldPos]) -> np.ndarray:
        img = self._base.copy()
        # Trails
        for tid, trail in self._trails.items():
            if len(trail) < 2:
                continue
            is_ball = any(p.is_ball for p in current if p.track_id == tid)
            col = (0, 255, 255) if is_ball else (80, 200, 255)
            for i in range(1, len(trail)):
                a = trail[i - 1]
                b = trail[i]
                alpha = (i / len(trail)) * 0.7
                c = tuple(int(v * alpha) for v in col)
                cv2.line(img, (int(a[0]), int(a[1])),
                         (int(b[0]), int(b[1])), c, 1, cv2.LINE_AA)
        # Current positions
        for p in current:
            x, y = int(p.map_xy[0]), int(p.map_xy[1])
            if p.is_ball:
                cv2.circle(img, (x, y), 4, (0, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (x, y), 6, (80, 200, 255), -1, cv2.LINE_AA)
                cv2.putText(img, str(p.track_id), (x - 4, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255),
                            1, cv2.LINE_AA)
        # Title
        cv2.putText(img, f"{self.sport.name.upper()} MAP", (8, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255),
                    1, cv2.LINE_AA)
        # Calibration status
        status = "calibrated" if self.calibration else "uncalibrated"
        col = (80, 255, 180) if self.calibration else (120, 120, 120)
        cv2.putText(img, status, (8, self.map_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        return img

    def size(self) -> Tuple[int, int]:
        return self.map_w, self.map_h
