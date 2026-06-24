"""Hoop-Vision: live sports video analysis.

Combines:
  - RF-DETR (local rfdetr or Roboflow hosted) to detect players / ball / rim
  - MediaPipe Pose to capture body angles (elbow, knee, hip, shoulder)
  - IoU tracker for persistent IDs + speed/distance (px/s or m/s)
  - Homography-calibrated top-down field map with live positions + trails
  - OpenCV sidebar UI (video + field map + angles + speed panel)

Supports any sport with a field template (basketball, soccer, football,
tennis, volleyball). Run --calibrate once per camera angle to compute the
homography; it's saved and reused automatically.

Usage:
  # Calibrate (one-time per camera angle)
  python hoop_vision.py clip.mp4 --sport basketball --calibrate

  # Run with calibration (auto-loaded)
  python hoop_vision.py clip.mp4 --sport basketball

  # Webcam live
  python hoop_vision.py webcam --sport soccer

  # Save annotated output
  python hoop_vision.py clip.mp4 --out annotated.mp4

Env vars (optional, for Roboflow hosted RF-DETR):
  ROBOFLOW_API_KEY
  ROBOFLOW_PROJECT_ID
  ROBOFLOW_MODEL_VERSION
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from calibration import (CalibrationUI, auto_calibrate, load_calibration,
                         save_calibration)
from detector import Detection, build_backend
from field import FieldMapper, FieldPos
from fields import get_sport
from pose import PoseAnalyzer, PoseAngles
from tracker import Track, Tracker


# Per-label annotation colors (BGR).
COLORS = {
    "player": (80, 200, 255),   # orange
    "ball": (0, 255, 255),      # yellow
    "rim": (255, 0, 255),       # magenta
}

# Track ID -> stable color for drawing trails/IDs on the frame.
TRACK_COLORS = [
    (80, 200, 255), (255, 180, 80), (180, 255, 120), (255, 120, 200),
    (120, 200, 255), (255, 220, 120), (200, 120, 255), (120, 255, 200),
]


def track_color(tid: int) -> Tuple[int, int, int]:
    return TRACK_COLORS[tid % len(TRACK_COLORS)]


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_detections(frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
    for tr in tracks:
        if tr.label == "rim":
            continue
        x1, y1, x2, y2 = map(int, tr.xyxy)
        color = track_color(tr.track_id) if tr.label == "player" else COLORS["ball"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"#{tr.track_id} {tr.label} {tr.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_rim(frame: np.ndarray, rim_xyxy: Optional[Tuple[float, float, float, float]]) -> np.ndarray:
    if rim_xyxy is None:
        return frame
    x1, y1, x2, y2 = map(int, rim_xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS["rim"], 2, cv2.LINE_AA)
    cv2.putText(frame, "rim", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLORS["rim"], 1, cv2.LINE_AA)
    return frame


def draw_hud(frame: np.ndarray, fps: float, n_players: int, n_ball: int,
             pose_present: bool, sport: str, calibrated: bool) -> np.ndarray:
    cal = "cal" if calibrated else "uncal"
    hud = (f"FPS {fps:4.1f} | {sport} | players {n_players} | ball {n_ball} | "
           f"pose {'Y' if pose_present else 'N'} | {cal}")
    cv2.putText(frame, hud, (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, hud, (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 180), 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Sidebar panels
# ---------------------------------------------------------------------------

SIDEBAR_W = 360
HEADER_H = 30


def _panel_bg(h: int, title: str) -> np.ndarray:
    img = np.full((h, SIDEBAR_W, 3), (24, 24, 28), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (SIDEBAR_W, HEADER_H), (50, 50, 60), -1)
    cv2.putText(img, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def angles_panel(pose: Optional[PoseAngles]) -> np.ndarray:
    h = 150
    img = _panel_bg(h, "BODY ANGLES")
    rows = [
        ("Elbow", pose.elbow if pose else None),
        ("Knee", pose.knee if pose else None),
        ("Hip", pose.hip if pose else None),
        ("Shoulder", pose.shoulder if pose else None),
    ]
    y = HEADER_H + 24
    for name, val in rows:
        cv2.putText(img, name, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (180, 180, 180), 1, cv2.LINE_AA)
        txt = f"{val:5.1f} deg" if val is not None else "  --"
        color = (80, 255, 180) if val is not None else (120, 120, 120)
        cv2.putText(img, txt, (180, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
        y += 24
    return img


def speed_panel(tracker: Tracker, tracks: List[Track],
                use_metric: bool) -> np.ndarray:
    players = [t for t in tracks if t.label == "player"]
    ball = next((t for t in tracks if t.label == "ball"), None)
    h = HEADER_H + 24 + max(1, len(players)) * 26 + (40 if ball else 0)
    h = max(120, h)
    img = _panel_bg(h, "SPEED / TRACKING")

    y = HEADER_H + 22
    unit = "m/s" if use_metric else "px/s"
    dist_unit = "m" if use_metric else "px"
    cv2.putText(img, f"ID    speed      dist", (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1, cv2.LINE_AA)
    y += 6
    for tr in players[:8]:
        y += 24
        col = track_color(tr.track_id)
        cv2.circle(img, (18, y - 5), 6, col, -1, cv2.LINE_AA)
        if use_metric:
            s_txt = f"{tr.speed_px_s / 100:4.1f} m/s"  # rough if no scale
            d_txt = f"{tr.distance_px / 100:5.1f} m"
        else:
            s_txt = f"{tr.speed_px_s:5.0f} px/s"
            d_txt = f"{tr.distance_px:5.0f} px"
        cv2.putText(img, f"#{tr.track_id}", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(img, s_txt, (90, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(img, d_txt, (210, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 255), 1, cv2.LINE_AA)

    if ball:
        y += 30
        cv2.putText(img, "BALL", (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
        if use_metric:
            s_txt = f"{ball.speed_px_s / 100:4.1f} m/s"
        else:
            s_txt = f"{ball.speed_px_s:5.0f} px/s"
        cv2.putText(img, s_txt, (90, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (80, 255, 180), 1, cv2.LINE_AA)
    return img


def field_panel(mapper: FieldMapper, positions: List[FieldPos]) -> np.ndarray:
    fmap = mapper.render(positions)
    h = fmap.shape[0] + HEADER_H
    img = _panel_bg(h, f"{mapper.sport.name.upper()} MAP")
    img[HEADER_H:, :fmap.shape[1]] = fmap
    return img


def build_sidebar(pose: Optional[PoseAngles], tracker: Tracker,
                  tracks: List[Track], use_metric: bool) -> np.ndarray:
    panels = [
        angles_panel(pose),
        speed_panel(tracker, tracks, use_metric),
    ]
    return np.vstack(panels)


# ---------------------------------------------------------------------------
# Source handling
# ---------------------------------------------------------------------------

def open_source(source: str):
    if source.lower() in ("webcam", "camera", "0"):
        return cv2.VideoCapture(0), True
    if not os.path.exists(source):
        raise FileNotFoundError(f"Source not found: {source}")
    return cv2.VideoCapture(source), False


# ---------------------------------------------------------------------------
# Calibration mode
# ---------------------------------------------------------------------------

def calibrate(source: str, sport_name: str) -> bool:
    cap, _ = open_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read first frame for calibration.")
    sport = get_sport(sport_name)
    ui = CalibrationUI(sport)
    cal = ui.run(frame)
    if cal is None:
        print("[hoop-vision] calibration cancelled.")
        return False
    save_calibration(cal)
    return True


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(source: str, out_path: Optional[str], threshold: float,
        no_pose: bool, display_scale: float, variant: str,
        sport_name: str, perspective: float, v_crop: float):
    print("[hoop-vision] loading detection backend...")
    backend = build_backend(threshold=threshold, variant=variant)
    pose_analyzer = PoseAnalyzer() if not no_pose else None

    sport = get_sport(sport_name)

    cap, is_webcam = open_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    # Calibration: prefer saved manual calibration, else auto-calibrate.
    cal = load_calibration(sport_name)
    if cal:
        print(f"[hoop-vision] loaded saved calibration for {sport_name}")
        cal_source = "manual"
    else:
        cal = auto_calibrate(sport, w, h, perspective=perspective,
                             v_crop=v_crop)
        cal_source = "auto"
        print(f"[hoop-vision] auto-calibrated {sport_name} "
              f"(perspective={perspective:.2f}, v_crop={v_crop:.2f}). "
              "Use [ / ] to adjust perspective, { / } to adjust v_crop.")
    mapper = FieldMapper(sport, calibration=cal)

    # Speed in m/s when calibrated.
    use_metric = cal is not None
    px_per_m = None
    if cal:
        H_inv = np.linalg.inv(cal.H)
        det = np.linalg.det(H_inv[:2, :2])
        if abs(det) > 1e-9:
            px_per_m = 1.0 / np.sqrt(abs(det))
    tracker = Tracker(fps=fps_src,
                      pixels_per_foot=px_per_m * 0.3048 if px_per_m else None)

    writer = None
    if out_path:
        total_w = w + SIDEBAR_W
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps_src, (total_w, h))
        print(f"[hoop-vision] writing annotated output to {out_path}")

    # Create separate windows.
    cv2.namedWindow("Hoop-Vision", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Field Map", cv2.WINDOW_NORMAL)

    print("[hoop-vision] streaming. Keys: q=quit, p=pause, "
          "[ ]=perspective, { }=v_crop, r=reset trails")

    paused = False
    last_t = time.time()
    fps = 0.0
    frame_idx = 0
    frame = None
    cur_perspective = perspective
    cur_vcrop = v_crop

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if is_webcam:
                        time.sleep(0.01)
                        continue
                    break
            else:
                if frame is None:
                    continue

            if not paused:
                t_s = frame_idx / fps_src
                try:
                    dets = backend.detect(frame)
                except Exception as e:
                    print(f"[hoop-vision] detection error: {e}")
                    dets = []
                tracks = tracker.update(dets, t_s)

                # Map tracks to field positions
                positions: List[FieldPos] = []
                for tr in tracks:
                    if tr.label == "rim":
                        continue
                    field_xy = mapper.frame_to_field(tr.feet)
                    map_xy = mapper.field_to_map(field_xy)
                    positions.append(FieldPos(tr.track_id, field_xy, map_xy,
                                              is_ball=(tr.label == "ball")))
                mapper.update(positions)

                # Rim box for drawing (basketball only)
                rim_xyxy = None
                if sport_name == "basketball":
                    rim = next((t for t in tracks if t.label == "rim"), None)
                    if rim:
                        rim_xyxy = rim.xyxy

                pose = pose_analyzer.process(frame) if pose_analyzer else None
                frame_idx += 1
            else:
                tracks, positions, pose, rim_xyxy = [], [], None, None

            # --- Annotate video frame ---
            ann = frame.copy()
            ann = draw_rim(ann, rim_xyxy)
            ann = draw_detections(ann, tracks)
            if pose and pose_analyzer:
                ann = pose_analyzer.draw(ann, pose)

            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.2 * fps + 0.8 * (1.0 / dt)

            n_players = sum(1 for t in tracks if t.label == "player")
            n_ball = sum(1 for t in tracks if t.label == "ball")
            ann = draw_hud(ann, fps, n_players, n_ball, pose is not None,
                           sport_name, cal is not None)

            # --- Build sidebar (angles + speed only, no field map) ---
            sidebar = build_sidebar(pose, tracker, tracks, use_metric)
            if sidebar.shape[0] < h:
                pad = np.full((h - sidebar.shape[0], SIDEBAR_W, 3),
                              (24, 24, 28), dtype=np.uint8)
                sidebar = np.vstack([sidebar, pad])
            elif sidebar.shape[0] > h:
                sidebar = sidebar[:h]

            composite = np.hstack([ann, sidebar])

            if display_scale and display_scale != 1.0:
                show = cv2.resize(composite, None, fx=display_scale,
                                  fy=display_scale,
                                  interpolation=cv2.INTER_AREA)
            else:
                show = composite

            # --- Field map in separate window ---
            map_img = mapper.render(positions)
            # Scale up the map for better visibility
            map_scale = 2
            map_show = cv2.resize(map_img, None, fx=map_scale, fy=map_scale,
                                  interpolation=cv2.INTER_NEAREST)

            cv2.imshow("Hoop-Vision", show)
            cv2.imshow("Field Map", map_show)
            if writer:
                writer.write(composite)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
            elif key == ord("r"):
                # Reset trails
                mapper._trails.clear()
                print("[hoop-vision] trails reset")
            elif key == ord('['):
                cur_perspective = max(0.0, cur_perspective - 0.02)
                cal = auto_calibrate(sport, w, h, perspective=cur_perspective,
                                     v_crop=cur_vcrop)
                mapper = FieldMapper(sport, calibration=cal)
                print(f"[hoop-vision] perspective={cur_perspective:.2f}")
            elif key == ord(']'):
                cur_perspective = min(0.45, cur_perspective + 0.02)
                cal = auto_calibrate(sport, w, h, perspective=cur_perspective,
                                     v_crop=cur_vcrop)
                mapper = FieldMapper(sport, calibration=cal)
                print(f"[hoop-vision] perspective={cur_perspective:.2f}")
            elif key == ord('{'):
                cur_vcrop = max(0.0, cur_vcrop - 0.02)
                cal = auto_calibrate(sport, w, h, perspective=cur_perspective,
                                     v_crop=cur_vcrop)
                mapper = FieldMapper(sport, calibration=cal)
                print(f"[hoop-vision] v_crop={cur_vcrop:.2f}")
            elif key == ord('}'):
                cur_vcrop = min(0.5, cur_vcrop + 0.02)
                cal = auto_calibrate(sport, w, h, perspective=cur_perspective,
                                     v_crop=cur_vcrop)
                mapper = FieldMapper(sport, calibration=cal)
                print(f"[hoop-vision] v_crop={cur_vcrop:.2f}")
    finally:
        cap.release()
        if writer:
            writer.release()
        if pose_analyzer:
            pose_analyzer.close()
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description="Hoop-Vision live sports analysis")
    p.add_argument("source", nargs="?", default="webcam",
                   help="'webcam' or a path to a video file (positional)")
    p.add_argument("--out", default=None, help="Optional output mp4 path")
    p.add_argument("--threshold", type=float, default=0.35,
                   help="Detection confidence threshold")
    p.add_argument("--no-pose", action="store_true",
                   help="Disable MediaPipe pose analysis")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Display scale factor (e.g. 0.75 for smaller window)")
    p.add_argument("--variant", default="nano",
                   choices=["nano", "small", "medium", "large"],
                   help="Local RF-DETR model size (nano is fastest, large most accurate)")
    p.add_argument("--sport", default="tennis",
                   choices=["basketball", "soccer", "football", "tennis", "volleyball"],
                   help="Sport field template for the top-down map")
    p.add_argument("--calibrate", action="store_true",
                   help="Run interactive calibration mode (click field landmarks)")
    p.add_argument("--perspective", type=float, default=0.18,
                   help="Auto-calibration perspective compression (0=flat, 0.45=extreme). "
                        "Adjust live with [ and ] keys.")
    p.add_argument("--v-crop", type=float, default=0.15,
                   help="Fraction of frame top to skip (sky/crowd). Adjust live with { and }.")
    args = p.parse_args(argv)

    if args.calibrate:
        ok = calibrate(args.source, args.sport)
        if not ok:
            return
        # After calibration, continue to run with the new calibration.
    run(args.source, args.out, args.threshold, args.no_pose, args.scale,
        args.variant, args.sport, args.perspective, args.v_crop)


if __name__ == "__main__":
    main()
