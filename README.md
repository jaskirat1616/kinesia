<div align="center">

<img src="assets/demo.gif" alt="Kinesia demo" width="720">

# Kinesia

**Real-time 3D biomechanics analysis from any sports video.**

RF-DETR detection · MediaPipe 3D pose · SAM3 segmentation · homography field mapping · joint kinematics · symmetry scoring · injury risk flags

[Features](#features) &nbsp;·&nbsp; [Quickstart](#quickstart) &nbsp;·&nbsp; [Architecture](#architecture) &nbsp;·&nbsp; [CLI](#cli-mode) &nbsp;·&nbsp; [Export](#data-export)

</div>

---

## One-liner

> **Kinesia turns any sports video into a biomechanics lab — drop a clip, get 3D joint angles, symmetry scores, injury risk flags, and player tracking in real time, right in your browser.**

---

## Features

### Detection & Tracking
- **RF-DETR** (nano/small/medium/large) for player, ball, and rim detection — runs locally on-device
- **IoU tracker** with persistent IDs, speed (px/s or m/s), and distance per player
- **Roboflow hosted** backend support for custom-trained models (set API key + project ID)

### 3D Biomechanics
- **10 joint angles** (left/right pairs: elbow, knee, hip, shoulder, ankle + trunk + neck) computed in true 3D using MediaPipe world landmarks
- **Angular velocity** (deg/s) and **acceleration** (deg/s²) per joint
- **Range of Motion (ROM)** tracking — min, max, and total range per joint over a rolling window
- **Left/right symmetry index** (%) — flags asymmetry >15% for injury prevention
- **Center of Mass (CoM)** estimation with sway tracking (Winter's segment mass model)
- **Power output** (Watts) for knee/hip joints from angular velocity + segment mass + lever arm
- **Cadence** detection from movement oscillation patterns
- **Injury risk flags**: high asymmetry, ROM deficit, excessive trunk lean, high CoM sway

### 3D Visualization
- **3D skeleton** rendered from world landmarks (matplotlib 3D, streamed live)
- **2D skeleton overlay** on video with MediaPipe pose connections
- **Top-down field map** with homography-calibrated positions + trajectory trails

### Sport-Agnostic
- **5 sport templates**: Tennis (default), Basketball, Soccer, Football, Volleyball
- **Auto-calibration** — generates a perspective homography from frame dimensions (no clicking needed)
- **Live calibration sliders** — adjust perspective and top-crop in real time
- **Manual calibration** mode for precise click-based homography

### SAM3 Segmentation (optional)
- **SAM3** (Segment Anything Model 3) integration for pixel-precise player masks
- Auto-detects CUDA availability — gracefully degrades on systems without CUDA
- Mask overlay on video for visual confirmation

### Web UI
- **Drag-and-drop upload** — drop any video file, analysis starts immediately
- **3-column dashboard**: video + 3D pose + field map | biomechanics tabs
- **Tabbed sidebar**: Joints (angle/velocity/ROM cards) · Symmetry (visual bars) · Risk (flags + CoM + power)
- **Playback controls**: play/pause, timeline scrubber, FPS counter
- **Live settings**: sport, model size, perspective, threshold, body mass, toggles
- **Data export**: CSV (per-frame joint angles) + JSON (summary statistics)

---

## Quickstart

```bash
git clone <repo-url> kinesia
cd kinesia

# Create conda env (Python 3.11 required for mediapipe + rfdetr)
conda create -y -n hoopvision python=3.11
conda activate hoopvision
pip install -r requirements.txt

# Build the web frontend
cd web && npm install && npm run build && cd ..

# Launch
./run-web.sh
```

Open **http://localhost:8000** and drop in a sports video.

The first run downloads RF-DETR weights (~350 MB for nano). The MediaPipe pose model is bundled in `models/pose_landmarker.task`.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Web Browser                          │
│  ┌───────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │  Video     │  │ 3D Pose  │  │ Biomechanics       │   │
│  │  + boxes   │  │ + skeleton│  │ Joints/Sym/Risk   │   │
│  │  + skeleton│  │          │  │ + CoM/Power       │   │
│  └─────┬─────┘  └────┬─────┘  └─────────┬──────────┘   │
│        │              │                  │              │
└────────┼──────────────┼──────────────────┼──────────────┘
         │     WebSocket (JPEG frames + JSON stats)       │
┌────────┼──────────────┼──────────────────┼──────────────┐
│        ▼              ▼                  ▼              │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐    │
│  │ FastAPI  │  │ Pose3D   │  │ BiomechanicsEngine │    │
│  │ Server   │  │ Renderer │  │ (angles, ROM, sym) │    │
│  └────┬─────┘  └────┬─────┘  └─────────┬──────────┘    │
│       │             │                  │               │
│  ┌────▼─────┐  ┌────▼─────┐  ┌────────▼─────────┐     │
│  │ RF-DETR  │  │ MediaPipe│  │ Tracker (IoU)    │     │
│  │ Detector │  │ Pose 3D  │  │ + Field Mapper   │     │
│  └────┬─────┘  └──────────┘  └──────────────────┘     │
│       │                                                │
│  ┌────▼─────┐                                         │
│  │  SAM3    │  (optional, CUDA only)                  │
│  │ Segmenter│                                         │
│  └──────────┘                                         │
└────────────────────────────────────────────────────────┘
```

### Modules

| File | Lines | Description |
|------|-------|-------------|
| `server.py` | 381 | FastAPI server: upload, WebSocket streaming, control, export |
| `hoop_vision.py` | 482 | CLI mode (OpenCV windows, keyboard controls) |
| `biomechanics.py` | 334 | Joint kinematics, ROM, symmetry, CoM, power, risk flags, export |
| `pose.py` | 213 | MediaPipe 3D pose extraction (world landmarks + 10 joint angles) |
| `pose3d.py` | 95 | 3D skeleton rendering (matplotlib) |
| `detector.py` | 173 | RF-DETR backends (local + Roboflow hosted) |
| `segmenter.py` | 160 | SAM3 integration (CUDA-aware, graceful degradation) |
| `calibration.py` | 248 | Homography computation + auto-calibration + interactive UI |
| `fields.py` | 271 | Sport field templates (tennis, basketball, soccer, football, volleyball) |
| `field.py` | 126 | Sport-agnostic field mapper (homography + trails) |
| `tracker.py` | 165 | IoU tracker with speed/distance |

---

## CLI Mode

For local use without the browser, Kinesia has a full CLI mode with separate OpenCV windows:

```bash
# Tennis (default) with auto-calibration
python hoop_vision.py match.mp4

# Basketball
python hoop_vision.py game.mp4 --sport basketball

# Save annotated output
python hoop_vision.py clip.mp4 --out annotated.mp4

# Use a larger RF-DETR model
python hoop_vision.py clip.mp4 --variant large

# Interactive calibration (click field landmarks)
python hoop_vision.py clip.mp4 --sport tennis --calibrate

# Smaller display window
python hoop_vision.py clip.mp4 --scale 0.75
```

**Keyboard controls** (while running):
- `q` — quit
- `p` — pause
- `[` / `]` — decrease/increase perspective
- `{` / `}` — decrease/increase top crop
- `r` — reset trails

---

## Data Export

Export biomechanics data for further analysis in Python, R, or Excel:

```bash
# CSV: per-frame joint angles
curl http://localhost:8000/api/export/<session_id>?format=csv -o kinesia.csv

# JSON: summary statistics (ROM, mean, std per joint)
curl http://localhost:8000/api/export/<session_id>?format=json -o kinesia.json
```

Or click **Export CSV** in the web UI header.

**CSV format**: one row per frame, one column per joint angle (elbow_r, elbow_l, knee_r, knee_l, hip_r, hip_l, shoulder_r, shoulder_l, ankle_r, ankle_l).

**JSON format**: per-joint summary with ROM, mean, std, and sample count.

---

## Roboflow Hosted RF-DETR

The local RF-DETR checkpoint is COCO-trained. For a custom model (e.g. trained to detect specific player jerseys, ball types, or equipment):

```bash
export ROBOFLOW_API_KEY=...
export ROBOFLOW_PROJECT_ID=your-workspace/your-project
export ROBOFLOW_MODEL_VERSION=1
./run-web.sh
```

When both `ROBOFLOW_API_KEY` and `ROBOFLOW_PROJECT_ID` are set, the tool prefers the hosted model and falls back to local `rfdetr` automatically.

---

## SAM3 Setup (optional, CUDA required)

SAM3 provides pixel-precise segmentation masks for detected players. It requires:
- Python 3.12+
- PyTorch 2.7+ with CUDA 12.6+
- `transformers>=5.0`

```bash
pip install transformers>=5.0
```

On systems without CUDA (e.g. Apple Silicon), SAM3 is automatically disabled and the pipeline continues without segmentation. The UI shows SAM3 availability status.

---

## Tech Stack

- **Detection**: RF-DETR (Roboflow) — local `rfdetr` or hosted inference
- **Pose**: MediaPipe PoseLandmarker (3D world landmarks)
- **Segmentation**: SAM3 (Meta, optional)
- **Tracking**: IoU-based multi-object tracker
- **Calibration**: Homography (cv2.findHomography, RANSAC)
- **Backend**: FastAPI + WebSocket + uvicorn
- **Frontend**: React + TypeScript + Vite
- **3D Rendering**: matplotlib (Agg backend)
- **Video**: OpenCV

---

## Project Structure

```
kinesia/
├── server.py            # FastAPI web server
├── hoop_vision.py       # CLI mode (OpenCV windows)
├── biomechanics.py      # Kinematics engine
├── pose.py              # 3D pose extraction
├── pose3d.py            # 3D skeleton renderer
├── detector.py          # RF-DETR backends
├── segmenter.py         # SAM3 integration
├── calibration.py       # Homography calibration
├── fields.py            # Sport field templates
├── field.py             # Field mapper
├── tracker.py           # IoU tracker
├── models/              # MediaPipe pose model
├── web/                 # React frontend
│   ├── src/
│   │   ├── App.tsx      # Main UI component
│   │   ├── index.css    # Dark theme styles
│   │   └── main.tsx     # Entry point
│   ├── dist/            # Built frontend (served by FastAPI)
│   └── vite.config.ts   # Vite + API proxy config
├── assets/              # Demo GIF
├── requirements.txt
├── run-web.sh           # Web UI launcher
└── run.sh               # CLI launcher
```

---

## License

MIT
