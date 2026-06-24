"""Homography calibration for Hoop-Vision.

Computes a perspective transform (homography) from the video frame plane to
the sport field plane (in meters), so detected positions can be mapped to
real-world field coordinates and rendered accurately on a top-down map.

Calibration flow:
  1. User picks a sport (--sport basketball, soccer, ...)
  2. The tool shows the first frame and prompts the user to click the
     on-frame pixel location of each named landmark (e.g. "left-hoop",
     "right-baseline-center", ...). At least 4 points are required.
  3. A homography H is computed via cv2.findHomography (frame px -> field m).
  4. H is saved to a JSON file (calibration_<sport>.json) so it can be
     reused on subsequent runs without re-calibrating.

The saved homography maps frame pixel coords (x_px, y_px) to field coords
(x_m, y_m). The field mapper then renders field coords onto the top-down
map image.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from fields import SportField, get_sport


@dataclass
class Calibration:
    sport: str
    # 3x3 homography: frame pixel (x,y,1) -> field (x_m, y_m, 1)
    H: np.ndarray
    # The pixel clicks the user provided (for reference).
    points: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "sport": self.sport,
            "H": self.H.tolist(),
            "points": [
                {"name": n, "frame_px": list(fp), "field_m": list(fm)}
                for n, fp, fm in self.points
            ],
        }

    @classmethod
    def from_json(cls, data: dict) -> "Calibration":
        return cls(
            sport=data["sport"],
            H=np.array(data["H"], dtype=np.float64),
            points=[
                (p["name"], tuple(p["frame_px"]), tuple(p["field_m"]))
                for p in data.get("points", [])
            ],
        )


def calibration_path(sport: str, base_dir: str = None) -> str:
    base = base_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, f"calibration_{sport}.json")


def load_calibration(sport: str, base_dir: str = None) -> Optional[Calibration]:
    path = calibration_path(sport, base_dir)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return Calibration.from_json(json.load(f))


def save_calibration(cal: Calibration, base_dir: str = None):
    path = calibration_path(cal.sport, base_dir)
    with open(path, "w") as f:
        json.dump(cal.to_json(), f, indent=2)
    print(f"[hoop-vision] saved calibration to {path}")


def compute_homography(
    frame_points: List[Tuple[float, float]],
    field_points: List[Tuple[float, float]],
) -> Optional[np.ndarray]:
    """Compute homography from frame px to field meters. Returns 3x3 or None."""
    if len(frame_points) < 4:
        return None
    src = np.array(frame_points, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.array(field_points, dtype=np.float32).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if H is None:
        # Fallback to least-squares (no RANSAC)
        H, _ = cv2.findHomography(src, dst, method=0)
    return H


def map_frame_to_field(H: np.ndarray, frame_xy: Tuple[float, float]) -> Tuple[float, float]:
    """Apply homography to map a frame pixel point to field meters."""
    pt = np.array([frame_xy[0], frame_xy[1], 1.0], dtype=np.float64)
    out = H @ pt
    if abs(out[2]) < 1e-9:
        return (0.0, 0.0)
    return (float(out[0] / out[2]), float(out[1] / out[2]))


# ---------------------------------------------------------------------------
# Auto-calibration (no clicking required)
# ---------------------------------------------------------------------------

def auto_calibrate(sport: SportField, frame_w: int, frame_h: int,
                   perspective: float = 0.18,
                   v_crop: float = 0.15) -> Calibration:
    """Generate a default homography from frame dimensions.

    Assumes a typical elevated sideline/broadcast camera view:
      - Bottom of frame = near sideline (closer to camera)
      - Top of frame = far sideline (further, perspective-compressed)
      - Left/right of frame = field ends

    `perspective` controls how much the far edge is compressed inward
    (0 = no perspective / orthographic, 0.5 = extreme perspective).
    `v_crop` skips the top fraction of the frame (sky/crowd area above
    the far sideline) so the mapping doesn't place dots in the stands.

    Returns a Calibration with an auto-generated homography.
    """
    fw, fh = sport.width_m, sport.height_m
    top = v_crop * frame_h  # y where the far sideline roughly sits
    # Frame corners -> field corners (with perspective compression at top).
    frame_pts = [
        (0, frame_h),                           # bottom-left  -> near-left
        (frame_w, frame_h),                     # bottom-right -> near-right
        (frame_w * (1.0 - perspective), top),   # top-right (compressed) -> far-right
        (frame_w * perspective, top),           # top-left (compressed)  -> far-left
    ]
    field_pts = [
        (-fw / 2, fh / 2),    # near-left
        (fw / 2, fh / 2),     # near-right
        (fw / 2, -fh / 2),    # far-right
        (-fw / 2, -fh / 2),   # far-left
    ]
    H = compute_homography(frame_pts, field_pts)
    if H is None:
        # Should never happen with 4 non-collinear points, but guard anyway.
        H = np.eye(3, dtype=np.float64)
    return Calibration(
        sport=sport.name, H=H,
        points=[("auto-near-left", frame_pts[0], field_pts[0]),
                ("auto-near-right", frame_pts[1], field_pts[1]),
                ("auto-far-right", frame_pts[2], field_pts[2]),
                ("auto-far-left", frame_pts[3], field_pts[3])],
    )


# ---------------------------------------------------------------------------
# Interactive calibration
# ---------------------------------------------------------------------------

class CalibrationUI:
    """Interactive click-to-calibrate UI.

    Shows the first frame of the source and lets the user click the on-frame
    position of each named landmark. Press 'c' to confirm, 'r' to reset,
    's' to skip a landmark, 'q' to quit.
    """

    def __init__(self, sport: SportField):
        self.sport = sport
        self.clicked: List[Tuple[str, Tuple[float, float]]] = []
        self._idx = 0
        self._frame: Optional[np.ndarray] = None
        self._display: Optional[np.ndarray] = None

    def run(self, frame: np.ndarray) -> Optional[Calibration]:
        self._frame = frame.copy()
        self._idx = 0
        self.clicked = []

        win = "Calibration - click landmark, c=confirm, r=reset, s=skip, q=quit"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self._mouse)

        while True:
            self._render()
            cv2.imshow(win, self._display)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                cv2.destroyWindow(win)
                return None
            elif key == ord("r"):
                self.clicked = []
                self._idx = 0
            elif key == ord("s"):
                # Skip current landmark
                self._idx = min(self._idx + 1, len(self.sport.landmarks))
                if self._idx >= len(self.sport.landmarks):
                    break
            elif key == ord("c"):
                # Confirm current selection -> advance
                if self._idx < len(self.sport.landmarks):
                    # Use last clicked point if any unconfirmed
                    self._idx = min(self._idx + 1, len(self.sport.landmarks))
                if self._idx >= len(self.sport.landmarks):
                    break

        cv2.destroyWindow(win)
        if len(self.clicked) < 4:
            print("[hoop-vision] need at least 4 calibration points, got "
                  f"{len(self.clicked)}. Aborting.")
            return None

        frame_pts = [p for _, p in self.clicked]
        field_pts = [dict(self.sport.landmarks)[name] for name, _ in self.clicked]
        H = compute_homography(frame_pts, field_pts)
        if H is None:
            print("[hoop-vision] homography computation failed.")
            return None
        pts = [(name, fp, dict(self.sport.landmarks)[name])
               for name, fp in self.clicked]
        return Calibration(sport=self.sport.name, H=H, points=pts)

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self._idx < len(self.sport.landmarks):
                name = self.sport.landmarks[self._idx][0]
                self.clicked.append((name, (float(x), float(y))))
                self._idx += 1

    def _render(self):
        self._display = self._frame.copy()
        # Draw clicked points
        for i, (name, (x, y)) in enumerate(self.clicked):
            cv2.circle(self._display, (int(x), int(y)), 8, (0, 255, 0), 2)
            cv2.putText(self._display, f"{i+1}. {name}", (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        # Prompt for next landmark
        if self._idx < len(self.sport.landmarks):
            name = self.sport.landmarks[self._idx][0]
            prompt = f"Click: {name}  ({self._idx+1}/{len(self.sport.landmarks)})"
        else:
            prompt = "Done. Press 'c' to confirm or 'r' to reset."
        cv2.rectangle(self._display, (0, 0), (self._display.shape[1], 36),
                      (0, 0, 0), -1)
        cv2.putText(self._display, prompt, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
