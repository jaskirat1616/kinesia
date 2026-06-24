"""MediaPipe 3D pose analysis for Kinesia.

Uses the MediaPipe Tasks API (PoseLandmarker) to extract 3D body landmarks
(x, y, z + visibility) and compute joint angles. The z-coordinate gives
approximate depth (relative to hip center), enabling true 3D biomechanics.

Exposes:
  - 3D landmarks (normalized x, y, z + visibility)
  - Joint angles (elbow, knee, hip, shoulder, ankle, trunk, neck)
  - Left/right symmetry pairs
  - Bounding box for the detected person
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Landmark3D:
    """A single 3D landmark."""
    x: float  # normalized [0, 1] image x
    y: float  # normalized [0, 1] image y
    z: float  # normalized depth, relative to hip center
    visibility: float


@dataclass
class PoseData:
    """Full 3D pose data from MediaPipe."""
    landmarks_3d: List[Landmark3D] = field(default_factory=list)
    landmarks_px: List[Tuple[float, float, float]] = field(default_factory=list)  # x_px, y_px, visibility
    # Joint angles in degrees (None if not visible enough)
    angles: Dict[str, Optional[float]] = field(default_factory=dict)
    # Bounding box (x1, y1, x2, y2) in pixel coords
    bbox: Optional[Tuple[float, float, float, float]] = None
    # World landmarks (real-world 3D coords in cm, origin at hip center)
    world_landmarks: List[Tuple[float, float, float]] = field(default_factory=list)

    @property
    def elbow(self) -> Optional[float]:
        return self.angles.get("elbow_r")

    @property
    def knee(self) -> Optional[float]:
        return self.angles.get("knee_r")

    @property
    def hip(self) -> Optional[float]:
        return self.angles.get("hip_r")

    @property
    def shoulder(self) -> Optional[float]:
        return self.angles.get("shoulder_r")


# MediaPipe PoseLandmark indices (from the enum).
LM_INDICES = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_foot": 31, "r_foot": 32,
}

# Pose skeleton connections (pairs of landmark indices).
SKELETON_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
    (0, 11), (0, 12),
]

_DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "pose_landmarker.task"
)


def _angle3d(a, b, c) -> float:
    """Three-point angle at vertex b using 3D coords, in degrees."""
    a, b, c = map(np.asarray, (a, b, c))
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


class PoseAnalyzer:
    """Wraps MediaPipe PoseLandmarker for 3D pose extraction."""

    def __init__(self, model_path: Optional[str] = None,
                 min_detection_conf: float = 0.5,
                 min_tracking_conf: float = 0.5,
                 num_poses: int = 1):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            PoseLandmarker, PoseLandmarkerOptions, RunningMode,
        )
        self._mp = mp
        path = model_path or _DEFAULT_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Pose landmarker model not found: {path}")
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_conf,
            min_pose_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._t = 0

    def process(self, frame_bgr: np.ndarray) -> Optional[PoseData]:
        from mediapipe import Image, ImageFormat
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        self._t += 33
        res = self._landmarker.detect_for_video(mp_image, self._t)
        if not res.pose_landmarks:
            return None

        lms = res.pose_landmarks[0]
        world_lms = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
        h, w = frame_bgr.shape[:2]

        # Build 3D landmarks
        landmarks_3d = [
            Landmark3D(lm.x, lm.y, lm.z, lm.visibility) for lm in lms
        ]
        landmarks_px = [(lm.x * w, lm.y * h, lm.visibility) for lm in lms]
        world = []
        if world_lms:
            # World landmarks are in meters, origin at hip center
            world = [(lm.x * 100, lm.y * 100, lm.z * 100) for lm in world_lms]

        # Compute angles using 3D coords (world if available, else normalized)
        def pt3d(name):
            idx = LM_INDICES[name]
            if world:
                return world[idx]
            lm = landmarks_3d[idx]
            return (lm.x, lm.y, lm.z)

        def vis(name):
            return landmarks_3d[LM_INDICES[name]].visibility

        def maybe_angle(p, mid, q, min_vis=0.5):
            if vis(p) < min_vis or vis(mid) < min_vis or vis(q) < min_vis:
                return None
            return _angle3d(pt3d(p), pt3d(mid), pt3d(q))

        angles = {
            "elbow_r": maybe_angle("r_shoulder", "r_elbow", "r_wrist"),
            "elbow_l": maybe_angle("l_shoulder", "l_elbow", "l_wrist"),
            "knee_r": maybe_angle("r_hip", "r_knee", "r_ankle"),
            "knee_l": maybe_angle("l_hip", "l_knee", "l_ankle"),
            "hip_r": maybe_angle("r_shoulder", "r_hip", "r_knee"),
            "hip_l": maybe_angle("l_shoulder", "l_hip", "l_knee"),
            "shoulder_r": maybe_angle("r_hip", "r_shoulder", "r_elbow"),
            "shoulder_l": maybe_angle("l_hip", "l_shoulder", "l_elbow"),
            "ankle_r": maybe_angle("r_knee", "r_ankle", "r_foot"),
            "ankle_l": maybe_angle("l_knee", "l_ankle", "l_foot"),
            "neck": maybe_angle("l_shoulder", "nose", "r_shoulder", min_vis=0.3),
            "trunk": maybe_angle("l_hip", "l_shoulder", "nose", min_vis=0.3),
        }

        xs = [p[0] for p in landmarks_px if p[2] > 0.3]
        ys = [p[1] for p in landmarks_px if p[2] > 0.3]
        bbox = (min(xs), min(ys), max(xs), max(ys)) if xs else None

        return PoseData(
            landmarks_3d=landmarks_3d,
            landmarks_px=landmarks_px,
            angles=angles,
            bbox=bbox,
            world_landmarks=world,
        )

    def draw(self, frame: np.ndarray, pose: PoseData,
             color=(0, 255, 128)) -> np.ndarray:
        """Draw skeleton + joints on the frame."""
        if not pose.landmarks_px:
            return frame
        lms = pose.landmarks_px
        for a, b in SKELETON_CONNECTIONS:
            if a >= len(lms) or b >= len(lms):
                continue
            la, lb = lms[a], lms[b]
            if la[2] < 0.3 or lb[2] < 0.3:
                continue
            cv2.line(frame, (int(la[0]), int(la[1])),
                     (int(lb[0]), int(lb[1])), color, 2, cv2.LINE_AA)
        for x, y, v in lms:
            if v < 0.3:
                continue
            cv2.circle(frame, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
        return frame

    def close(self):
        self._landmarker.close()
