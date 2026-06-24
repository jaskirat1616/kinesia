#!/usr/bin/env bash
# Convenience launcher for Hoop-Vision using the dedicated conda env.
# Usage:
#   ./run.sh webcam
#   ./run.sh path/to/clip.mp4
#   ./run.sh clip.mp4 --out annotated.mp4 --variant small
set -euo pipefail

source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh
conda activate hoopvision

cd "$(dirname "$0")"
python hoop_vision.py "$@"
