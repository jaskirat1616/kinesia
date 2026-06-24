#!/usr/bin/env bash
# Launch the Kinesia web UI server.
# Usage: ./run-web.sh
set -euo pipefail

source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh
conda activate hoopvision

cd "$(dirname "$0")"

# Build frontend if dist doesn't exist
if [ ! -d "web/dist" ]; then
    echo "[kinesia] building frontend..."
    cd web && npm install && npm run build && cd ..
fi

echo "[kinesia] starting server at http://localhost:8000"
python server.py
