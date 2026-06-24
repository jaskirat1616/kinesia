"""3D pose visualizer for Kinesia.

Renders a 3D skeleton from MediaPipe world landmarks using matplotlib's
3D plotting. Produces a top-down and side-view image suitable for
streaming to the web UI.

For the web UI, we render the 3D view server-side and send as JPEG.
A future enhancement could send the 3D landmarks to the browser and
render with Three.js for interactive rotation.
"""

from __future__ import annotations

import io
from typing import Optional, Tuple

import cv2
import numpy as np

from pose import PoseData, LM_INDICES, SKELETON_CONNECTIONS


class Pose3DVisualizer:
    """Renders 3D skeleton views from world landmarks."""

    def __init__(self, img_size: int = 400):
        self.size = img_size
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa
            self._plt = plt
            self._available = True
        except ImportError:
            self._available = False

    def render(self, pose: Optional[PoseData]) -> Optional[np.ndarray]:
        """Render a 3D skeleton plot. Returns BGR image or None."""
        if not self._available or not pose or not pose.world_landmarks:
            return None

        world = pose.world_landmarks  # cm, origin at hip center
        plt = self._plt
        fig = plt.figure(figsize=(4, 4), dpi=100)
        try:
            # Side view (XZ plane)
            ax = fig.add_subplot(111, projection="3d")
            ax.set_facecolor("#0a0a0f")

            # Extract x, y, z
            xs = [p[0] for p in world]
            ys = [p[1] for p in world]
            zs = [p[2] for p in world]

            # Draw skeleton connections
            for a, b in SKELETON_CONNECTIONS:
                if a >= len(world) or b >= len(world):
                    continue
                pa, pb = world[a], world[b]
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                        color="#50c8ff", linewidth=2, alpha=0.8)

            # Draw joints
            for i, (x, y, z) in enumerate(world):
                if i in LM_INDICES.values():
                    ax.scatter(x, y, z, c="#50ffb4", s=20, zorder=5)

            # Style
            ax.set_xlim(-40, 40)
            ax.set_ylim(-60, 40)
            ax.set_zlim(-40, 40)
            ax.set_xlabel("X (cm)", color="#666", fontsize=8)
            ax.set_ylabel("Y (cm)", color="#666", fontsize=8)
            ax.set_zlabel("Z (cm)", color="#666", fontsize=8)
            ax.tick_params(colors="#666", labelsize=7)
            ax.view_init(elev=15, azim=-60)
            ax.set_title("3D Pose", color="#e8e8f0", fontsize=10, pad=10)

            # Dark background
            fig.patch.set_facecolor("#0a0a0f")

            # Convert to image
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100,
                        bbox_inches="tight", pad_inches=0.1)
            buf.seek(0)
            img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
            img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            return img
        finally:
            plt.close(fig)

    def is_available(self) -> bool:
        return self._available
