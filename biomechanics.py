"""Biomechanics analysis engine for Kinesia.

Computes comprehensive biomechanical metrics from 3D pose data over time:
  - Joint angles (left/right pairs) with velocity and acceleration
  - Range of Motion (ROM) per joint
  - Left/right symmetry index (for injury prevention / rehab)
  - Center of Mass (CoM) estimation and sway
  - Segment lengths (for scaling)
  - Power estimation (from velocity + segment mass estimates)
  - Gait / movement cadence
  - Injury risk flags (asymmetry, ROM deficits)

Maintains a rolling history for trend analysis and exports to CSV/JSON.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from pose import PoseData, LM_INDICES, SKELETON_CONNECTIONS


# Body segment masses as fraction of total body mass (Winter's anthropometry).
SEGMENT_MASS_FRACTION = {
    "head": 0.081, "trunk": 0.497,
    "upper_arm": 0.028, "forearm": 0.016, "hand": 0.006,
    "thigh": 0.100, "shank": 0.0465, "foot": 0.0145,
}

# Joint angle name -> (proximal, vertex, distal) landmark names
JOINT_DEFS = {
    "elbow_r": ("r_shoulder", "r_elbow", "r_wrist"),
    "elbow_l": ("l_shoulder", "l_elbow", "l_wrist"),
    "knee_r": ("r_hip", "r_knee", "r_ankle"),
    "knee_l": ("l_hip", "l_knee", "l_ankle"),
    "hip_r": ("r_shoulder", "r_hip", "r_knee"),
    "hip_l": ("l_shoulder", "l_hip", "l_knee"),
    "shoulder_r": ("r_hip", "r_shoulder", "r_elbow"),
    "shoulder_l": ("l_hip", "l_shoulder", "l_elbow"),
    "ankle_r": ("r_knee", "r_ankle", "r_foot"),
    "ankle_l": ("l_knee", "l_ankle", "l_foot"),
}

# Left/right pairs for symmetry
SYMMETRY_PAIRS = [
    ("elbow_l", "elbow_r"),
    ("knee_l", "knee_r"),
    ("hip_l", "hip_r"),
    ("shoulder_l", "shoulder_r"),
    ("ankle_l", "ankle_r"),
]


@dataclass
class JointMetrics:
    """Time-series metrics for a single joint angle."""
    angle: Optional[float] = None       # current angle (deg)
    velocity: Optional[float] = None    # deg/s
    acceleration: Optional[float] = None  # deg/s^2
    rom_min: Optional[float] = None     # min angle observed (deg)
    rom_max: Optional[float] = None     # max angle observed (deg)
    rom: Optional[float] = None         # range = max - min
    mean: Optional[float] = None        # mean angle


@dataclass
class BiomechanicsReport:
    """Full biomechanics snapshot for the current frame."""
    joints: Dict[str, JointMetrics] = field(default_factory=dict)
    symmetry: Dict[str, Optional[float]] = field(default_factory=dict)  # % symmetry
    com: Optional[Tuple[float, float, float]] = None  # center of mass (cm)
    com_sway: Optional[float] = None  # cm, lateral sway magnitude
    segment_lengths: Dict[str, float] = field(default_factory=dict)  # cm
    power: Dict[str, float] = field(default_factory=dict)  # Watts (est.)
    cadence: Optional[float] = None  # steps/min or reps/min
    risk_flags: List[str] = field(default_factory=list)
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        d = {
            "timestamp": round(self.timestamp, 3),
            "joints": {},
            "symmetry": {},
            "com": None,
            "com_sway": self.com_sway,
            "segment_lengths": {k: round(v, 2) for k, v in self.segment_lengths.items()},
            "power": {k: round(v, 2) for k, v in self.power.items()},
            "cadence": self.cadence,
            "risk_flags": self.risk_flags,
        }
        for jname, jm in self.joints.items():
            d["joints"][jname] = {
                "angle": round(jm.angle, 1) if jm.angle is not None else None,
                "velocity": round(jm.velocity, 1) if jm.velocity is not None else None,
                "acceleration": round(jm.acceleration, 1) if jm.acceleration is not None else None,
                "rom": round(jm.rom, 1) if jm.rom is not None else None,
                "mean": round(jm.mean, 1) if jm.mean is not None else None,
            }
        for k, v in self.symmetry.items():
            d["symmetry"][k] = round(v, 1) if v is not None else None
        if self.com:
            d["com"] = [round(c, 2) for c in self.com]
        return d


def _angle3d(a, b, c) -> float:
    a, b, c = map(np.asarray, (a, b, c))
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _segment_length(p1, p2) -> float:
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))


class BiomechanicsEngine:
    """Tracks biomechanical metrics over time from pose data."""

    def __init__(self, fps: float = 30.0, history_len: int = 300,
                 body_mass_kg: float = 75.0):
        self.fps = fps
        self.dt = 1.0 / fps
        self.body_mass = body_mass_kg
        # Rolling history of joint angles (for ROM, velocity, etc.)
        self._angle_history: Dict[str, deque] = {
            j: deque(maxlen=history_len) for j in JOINT_DEFS
        }
        self._velocity_history: Dict[str, deque] = {
            j: deque(maxlen=history_len) for j in JOINT_DEFS
        }
        self._com_history: deque = deque(maxlen=history_len)
        self._frame_count = 0
        self._start_time = time.time()

    def update(self, pose: Optional[PoseData], timestamp: float = 0.0) -> BiomechanicsReport:
        """Process a new pose frame and return updated metrics."""
        report = BiomechanicsReport(timestamp=timestamp)
        if pose is None or not pose.world_landmarks:
            return report

        world = pose.world_landmarks  # in cm, origin at hip center

        # --- Joint angles ---
        for jname, (p_name, mid_name, q_name) in JOINT_DEFS.items():
            p_idx = LM_INDICES[p_name]
            mid_idx = LM_INDICES[mid_name]
            q_idx = LM_INDICES[q_name]
            # Check visibility
            vis = pose.landmarks_3d
            if (p_idx >= len(vis) or mid_idx >= len(vis) or q_idx >= len(vis)):
                continue
            if vis[p_idx].visibility < 0.3 or vis[mid_idx].visibility < 0.3 or vis[q_idx].visibility < 0.3:
                self._angle_history[jname].append(None)
                continue
            angle = _angle3d(world[p_idx], world[mid_idx], world[q_idx])
            hist = self._angle_history[jname]
            hist.append(angle)

            # Velocity (finite difference)
            vel = None
            if len(hist) >= 2 and hist[-2] is not None and hist[-1] is not None:
                vel = (hist[-1] - hist[-2]) / self.dt
            self._velocity_history[jname].append(vel)

            # Acceleration
            accel = None
            vhist = self._velocity_history[jname]
            if len(vhist) >= 2 and vhist[-2] is not None and vhist[-1] is not None:
                accel = (vhist[-1] - vhist[-2]) / self.dt

            # ROM
            valid = [a for a in hist if a is not None]
            rom_min = min(valid) if valid else None
            rom_max = max(valid) if valid else None
            rom = (rom_max - rom_min) if valid else None
            mean = float(np.mean(valid)) if valid else None

            report.joints[jname] = JointMetrics(
                angle=angle, velocity=vel, acceleration=accel,
                rom_min=rom_min, rom_max=rom_max, rom=rom, mean=mean,
            )

        # --- Symmetry ---
        for left, right in SYMMETRY_PAIRS:
            la = report.joints.get(left)
            ra = report.joints.get(right)
            if la and ra and la.angle is not None and ra.angle is not None:
                # Symmetry index: 100% = perfect, 0% = completely asymmetric
                avg = (la.angle + ra.angle) / 2
                if abs(avg) > 0.1:
                    sym = 100.0 * (1.0 - abs(la.angle - ra.angle) / (2 * avg))
                else:
                    sym = 100.0 if abs(la.angle - ra.angle) < 5 else 0.0
                report.symmetry[f"{left.replace('_l','')}_symmetry"] = max(0.0, min(100.0, sym))
            else:
                report.symmetry[f"{left.replace('_l','')}_symmetry"] = None

        # --- Center of Mass (CoM) ---
        # Simplified: weighted average of major segment centers
        com = self._estimate_com(world)
        if com is not None:
            report.com = com
            self._com_history.append(com)
            if len(self._com_history) >= 2:
                xs = [c[0] for c in self._com_history]
                report.com_sway = float(np.std(xs)) if len(xs) > 1 else 0.0

        # --- Segment lengths ---
        segments = [
            ("upper_arm_r", "r_shoulder", "r_elbow"),
            ("forearm_r", "r_elbow", "r_wrist"),
            ("thigh_r", "r_hip", "r_knee"),
            ("shank_r", "r_knee", "r_ankle"),
            ("trunk", "l_hip", "l_shoulder"),
        ]
        for sname, p1_name, p2_name in segments:
            i1, i2 = LM_INDICES[p1_name], LM_INDICES[p2_name]
            if i1 < len(world) and i2 < len(world):
                report.segment_lengths[sname] = _segment_length(world[i1], world[i2])

        # --- Power estimation (for major joints) ---
        for jname in ["knee_r", "knee_l", "hip_r", "hip_l"]:
            jm = report.joints.get(jname)
            if jm and jm.velocity is not None and jm.angle is not None:
                # Rough power: P = m_segment * (angular_velocity)^2 * lever_arm
                seg_mass = self.body_mass * SEGMENT_MASS_FRACTION.get("thigh", 0.1)
                lever = report.segment_lengths.get("thigh_r", 0.4) / 100  # m
                ang_vel = np.radians(abs(jm.velocity))
                power = 0.5 * seg_mass * (ang_vel * lever) ** 2 / self.dt
                report.power[jname] = power

        # --- Cadence (step frequency from knee angle oscillation) ---
        knee_hist = [a for a in self._angle_history["knee_r"] if a is not None]
        if len(knee_hist) > 30:
            arr = np.array(knee_hist[-60:])
            # Count zero crossings of detrended signal
            detrended = arr - np.mean(arr)
            crossings = np.sum(np.diff(np.sign(detrended)) != 0)
            report.cadence = crossings * 30.0 / (len(arr) / self.fps)  # per minute

        # --- Risk flags ---
        self._check_risks(report)

        self._frame_count += 1
        return report

    def _estimate_com(self, world) -> Optional[Tuple[float, float, float]]:
        """Estimate center of mass using segmental weighting."""
        try:
            # Key segment midpoints
            hip_mid = (np.array(world[LM_INDICES["l_hip"]]) +
                       np.array(world[LM_INDICES["r_hip"]])) / 2
            shoulder_mid = (np.array(world[LM_INDICES["l_shoulder"]]) +
                            np.array(world[LM_INDICES["r_shoulder"]])) / 2
            trunk_com = (hip_mid + shoulder_mid) / 2
            head_com = np.array(world[LM_INDICES["nose"]])

            # Weighted (simplified: trunk dominates)
            com = (trunk_com * SEGMENT_MASS_FRACTION["trunk"] +
                   head_com * SEGMENT_MASS_FRACTION["head"])
            return (float(com[0]), float(com[1]), float(com[2]))
        except (IndexError, KeyError):
            return None

    def _check_risks(self, report: BiomechanicsReport):
        """Flag potential injury risks."""
        # Asymmetry > 15%
        for key, val in report.symmetry.items():
            if val is not None and val < 85.0:
                report.risk_flags.append(f"High asymmetry: {key} ({val:.0f}%)")

        # ROM deficit (knee < 90 deg during movement)
        for side in ["knee_r", "knee_l"]:
            jm = report.joints.get(side)
            if jm and jm.rom is not None and jm.rom < 60:
                report.risk_flags.append(f"Low ROM: {side} ({jm.rom:.0f}°)")

        # Excessive trunk lean
        trunk = report.joints.get("trunk")
        if trunk and trunk.angle is not None and trunk.angle < 30:
            report.risk_flags.append(f"Excessive trunk lean ({trunk.angle:.0f}°)")

        # High CoM sway
        if report.com_sway is not None and report.com_sway > 5.0:
            report.risk_flags.append(f"High CoM sway ({report.com_sway:.1f}cm)")

    def export_csv(self, path: str):
        """Export all recorded joint angle history to CSV."""
        joints = list(JOINT_DEFS.keys())
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame"] + joints)
            # Transpose history
            max_len = max(len(h) for h in self._angle_history.values())
            for i in range(max_len):
                row = [i]
                for j in joints:
                    h = self._angle_history[j]
                    row.append(h[i] if i < len(h) and h[i] is not None else "")
                writer.writerow(row)
        print(f"[kinesia] exported {max_len} frames to {path}")

    def export_json(self, path: str):
        """Export full biomechanics summary to JSON."""
        summary = {
            "fps": self.fps,
            "body_mass_kg": self.body_mass,
            "frames_recorded": self._frame_count,
            "joints": {},
        }
        for jname in JOINT_DEFS:
            hist = [a for a in self._angle_history[jname] if a is not None]
            if hist:
                summary["joints"][jname] = {
                    "rom_min": round(min(hist), 2),
                    "rom_max": round(max(hist), 2),
                    "rom": round(max(hist) - min(hist), 2),
                    "mean": round(float(np.mean(hist)), 2),
                    "std": round(float(np.std(hist)), 2),
                    "samples": len(hist),
                }
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[kinesia] exported summary to {path}")
