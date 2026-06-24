"""Sport field templates for Hoop-Vision.

Each sport defines:
  - real-world field dimensions (in meters)
  - a list of named landmark points (in field coordinates, meters) that the
    user can click during calibration to compute a homography
  - a renderer that draws the field top-down at a given pixel size

Field coordinate convention:
  - origin at the center of the field
  - +x = toward one end (e.g. right hoop / right goal)
  - +y = toward one sideline
  - units: meters
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np


Point = Tuple[float, float]  # (x_m, y_m)


@dataclass
class SportField:
    name: str
    width_m: float       # field length (end-to-end)
    height_m: float      # field width (sideline-to-sideline)
    # Named landmarks the user clicks during calibration. Each entry is
    # (name, (x_m, y_m)). At least 4 non-collinear points are required.
    landmarks: List[Tuple[str, Point]]
    # Render function: draws the field lines on a given image at a given
    # scale (pixels per meter) with origin at image center.
    render: Callable[[np.ndarray, float, float, float], None] = field(default=None)


# ---------------------------------------------------------------------------
# Renderers (draw on an image with origin at center, scale = px/m)
# ---------------------------------------------------------------------------

def _to_px(img, x_m, y_m, scale, cx, cy):
    return int(cx + x_m * scale), int(cy + y_m * scale)


def _draw_basketball(img, scale, cx, cy):
    col = (180, 180, 180)
    w, h = 15.24, 28.65  # 50ft x 94ft -> meters (we use width=15.24, length=28.65)
    # Boundary
    p1 = _to_px(img, -w / 2, -h / 2, scale, cx, cy)
    p2 = _to_px(img, w / 2, h / 2, scale, cx, cy)
    cv2.rectangle(img, p1, p2, col, 1)
    # Half-court
    mid_top = _to_px(img, -w / 2, 0, scale, cx, cy)
    mid_bot = _to_px(img, w / 2, 0, scale, cx, cy)
    cv2.line(img, mid_top, mid_bot, col, 1)
    # Center circle
    cv2.circle(img, (cx, cy), int(1.8 * scale), col, 1)
    # Hoops + keys (keys are ~5.8m wide x 4.9m deep from baseline)
    for sign in (-1, 1):
        hoop = _to_px(img, sign * (w / 2 - 1.2), 0, scale, cx, cy)
        cv2.circle(img, hoop, 4, (0, 0, 255), -1)
        kx1, ky1 = _to_px(img, sign * (w / 2), -2.9, scale, cx, cy)
        kx2, ky2 = _to_px(img, sign * (w / 2 - 4.9), 2.9, scale, cx, cy)
        cv2.rectangle(img, (kx1, ky1), (kx2, ky2), col, 1)
        # 3pt arc (approx radius 6.75m)
        cv2.ellipse(img, hoop, (int(6.75 * scale), int(6.75 * scale)),
                    0, 90 if sign < 0 else -90, 270 if sign < 0 else 90,
                    col, 1)


def _draw_soccer(img, scale, cx, cy):
    col = (180, 180, 180)
    w, h = 68.0, 105.0  # width x length
    p1 = _to_px(img, -w / 2, -h / 2, scale, cx, cy)
    p2 = _to_px(img, w / 2, h / 2, scale, cx, cy)
    cv2.rectangle(img, p1, p2, col, 1)
    # Halfway line
    cv2.line(img, _to_px(img, -w / 2, 0, scale, cx, cy),
             _to_px(img, w / 2, 0, scale, cx, cy), col, 1)
    # Center circle
    cv2.circle(img, (cx, cy), int(9.15 * scale), col, 1)
    # Penalty boxes + goals
    for sign in (-1, 1):
        # Goal
        g1 = _to_px(img, -3.66, sign * (h / 2), scale, cx, cy)
        g2 = _to_px(img, 3.66, sign * (h / 2), scale, cx, cy)
        cv2.line(img, g1, g2, (0, 0, 255), 2)
        # Penalty box (40.3m wide, 16.5m deep)
        pb1 = _to_px(img, -20.15, sign * (h / 2), scale, cx, cy)
        pb2 = _to_px(img, 20.15, sign * (h / 2 - 16.5 * sign), scale, cx, cy)
        cv2.rectangle(img, pb1, pb2, col, 1)
        # 6-yard box
        sb1 = _to_px(img, -9.16, sign * (h / 2), scale, cx, cy)
        sb2 = _to_px(img, 9.16, sign * (h / 2 - 5.5 * sign), scale, cx, cy)
        cv2.rectangle(img, sb1, sb2, col, 1)
        # Penalty spot
        cv2.circle(img, _to_px(img, 0, sign * (h / 2 - 11), scale, cx, cy),
                   2, col, -1)


def _draw_football(img, scale, cx, cy):
    col = (180, 180, 180)
    w, h = 48.8, 110.0  # NFL field ~53.3yd wide x 120yd long (end zones incl)
    p1 = _to_px(img, -w / 2, -h / 2, scale, cx, cy)
    p2 = _to_px(img, w / 2, h / 2, scale, cx, cy)
    cv2.rectangle(img, p1, p2, col, 1)
    # Yard lines every 9.144m (10yd)
    for y in np.arange(-h / 2 + 9.144, h / 2, 9.144):
        cv2.line(img, _to_px(img, -w / 2, y, scale, cx, cy),
                 _to_px(img, w / 2, y, scale, cx, cy), col, 1)
    # End zones (shaded)
    for sign in (-1, 1):
        ez1 = _to_px(img, -w / 2, sign * (h / 2), scale, cx, cy)
        ez2 = _to_px(img, w / 2, sign * (h / 2 - 9.144 * sign), scale, cx, cy)
        overlay = img.copy()
        cv2.rectangle(overlay, ez1, ez2, (40, 40, 60), -1)
        cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)
    # Goal lines (red)
    for sign in (-1, 1):
        cv2.line(img, _to_px(img, -w / 2, sign * (h / 2 - 9.144), scale, cx, cy),
                 _to_px(img, w / 2, sign * (h / 2 - 9.144), scale, cx, cy),
                 (0, 0, 255), 2)


def _draw_tennis(img, scale, cx, cy):
    col = (180, 180, 180)
    w, h = 10.97, 23.77  # doubles court
    p1 = _to_px(img, -w / 2, -h / 2, scale, cx, cy)
    p2 = _to_px(img, w / 2, h / 2, scale, cx, cy)
    cv2.rectangle(img, p1, p2, col, 1)
    # Singles sidelines
    sw = 8.23 / 2
    cv2.line(img, _to_px(img, -sw, -h / 2, scale, cx, cy),
             _to_px(img, -sw, h / 2, scale, cx, cy), col, 1)
    cv2.line(img, _to_px(img, sw, -h / 2, scale, cx, cy),
             _to_px(img, sw, h / 2, scale, cx, cy), col, 1)
    # Net
    cv2.line(img, _to_px(img, -w / 2, 0, scale, cx, cy),
             _to_px(img, w / 2, 0, scale, cx, cy), (0, 0, 255), 2)
    # Service lines
    for sign in (-1, 1):
        cv2.line(img, _to_px(img, -sw, sign * 6.4, scale, cx, cy),
                 _to_px(img, sw, sign * 6.4, scale, cx, cy), col, 1)
    # Center service line
    cv2.line(img, _to_px(img, 0, -6.4, scale, cx, cy),
             _to_px(img, 0, 6.4, scale, cx, cy), col, 1)


def _draw_volleyball(img, scale, cx, cy):
    col = (180, 180, 180)
    w, h = 9.0, 18.0
    p1 = _to_px(img, -w / 2, -h / 2, scale, cx, cy)
    p2 = _to_px(img, w / 2, h / 2, scale, cx, cy)
    cv2.rectangle(img, p1, p2, col, 1)
    # Net (center line)
    cv2.line(img, _to_px(img, -w / 2, 0, scale, cx, cy),
             _to_px(img, w / 2, 0, scale, cx, cy), (0, 0, 255), 2)
    # 3m attack lines
    for sign in (-1, 1):
        cv2.line(img, _to_px(img, -w / 2, sign * 3.0, scale, cx, cy),
                 _to_px(img, w / 2, sign * 3.0, scale, cx, cy), col, 1)


# ---------------------------------------------------------------------------
# Sport registry
# ---------------------------------------------------------------------------

BASKETBALL = SportField(
    name="basketball",
    width_m=15.24,
    height_m=28.65,
    landmarks=[
        ("left-hoop", (-6.42, 0.0)),
        ("right-hoop", (6.42, 0.0)),
        ("left-baseline-center", (-7.62, 0.0)),
        ("right-baseline-center", (7.62, 0.0)),
        ("center", (0.0, 0.0)),
        ("left-corner-far", (-7.62, -13.0)),
        ("right-corner-far", (7.62, -13.0)),
        ("left-corner-near", (-7.62, 13.0)),
        ("right-corner-near", (7.62, 13.0)),
    ],
    render=_draw_basketball,
)

SOCCER = SportField(
    name="soccer",
    width_m=68.0,
    height_m=105.0,
    landmarks=[
        ("left-goal-center", (0.0, -52.5)),
        ("right-goal-center", (0.0, 52.5)),
        ("left-corner-near", (-34.0, -52.5)),
        ("left-corner-far", (34.0, -52.5)),
        ("right-corner-near", (-34.0, 52.5)),
        ("right-corner-far", (34.0, 52.5)),
        ("center", (0.0, 0.0)),
        ("left-penalty-spot", (0.0, -41.5)),
        ("right-penalty-spot", (0.0, 41.5)),
    ],
    render=_draw_soccer,
)

FOOTBALL = SportField(
    name="football",
    width_m=48.8,
    height_m=110.0,
    landmarks=[
        ("left-endzone-center", (0.0, -55.0)),
        ("right-endzone-center", (0.0, 55.0)),
        ("left-goal-line-center", (0.0, -45.72)),
        ("right-goal-line-center", (0.0, 45.72)),
        ("left-goal-line-near", (-24.4, -45.72)),
        ("left-goal-line-far", (24.4, -45.72)),
        ("right-goal-line-near", (-24.4, 45.72)),
        ("right-goal-line-far", (24.4, 45.72)),
        ("center", (0.0, 0.0)),
    ],
    render=_draw_football,
)

TENNIS = SportField(
    name="tennis",
    width_m=10.97,
    height_m=23.77,
    landmarks=[
        ("left-baseline-center", (0.0, -11.885)),
        ("right-baseline-center", (0.0, 11.885)),
        ("left-baseline-doubles-near", (-5.485, -11.885)),
        ("left-baseline-doubles-far", (5.485, -11.885)),
        ("right-baseline-doubles-near", (-5.485, 11.885)),
        ("right-baseline-doubles-far", (5.485, 11.885)),
        ("net-center", (0.0, 0.0)),
    ],
    render=_draw_tennis,
)

VOLLEYBALL = SportField(
    name="volleyball",
    width_m=9.0,
    height_m=18.0,
    landmarks=[
        ("left-baseline-center", (0.0, -9.0)),
        ("right-baseline-center", (0.0, 9.0)),
        ("left-baseline-corner-near", (-4.5, -9.0)),
        ("left-baseline-corner-far", (4.5, -9.0)),
        ("right-baseline-corner-near", (-4.5, 9.0)),
        ("right-baseline-corner-far", (4.5, 9.0)),
        ("net-center", (0.0, 0.0)),
    ],
    render=_draw_volleyball,
)


SPORTS: Dict[str, SportField] = {
    "basketball": BASKETBALL,
    "soccer": SOCCER,
    "football": FOOTBALL,
    "tennis": TENNIS,
    "volleyball": VOLLEYBALL,
}


def get_sport(name: str) -> SportField:
    if name not in SPORTS:
        raise ValueError(f"Unknown sport '{name}'. Available: {list(SPORTS)}")
    return SPORTS[name]
