"""SAM3 (Segment Anything Model 3) integration for Kinesia.

Provides pixel-precise segmentation masks for detected players/objects,
enabling:
  - Precise body silhouette extraction
  - Joint center refinement (mask centroid -> better landmark)
  - Player separation when overlapping
  - Future: surface area / volume estimation

SAM3 requires CUDA (Python 3.12+, PyTorch 2.7+, CUDA 12.6+). On systems
without CUDA (e.g. Apple Silicon), this module gracefully degrades to a
no-op and the pipeline continues without segmentation masks.

Usage:
  seg = SAM3Segmenter()  # auto-detects availability
  if seg.is_available():
      masks = seg.segment_frame(frame, boxes=[(x1,y1,x2,y2), ...])
      # masks: list of (H, W) boolean arrays
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SAM3Segmenter:
    """Wrapper around SAM3 for video segmentation.

    Auto-detects whether SAM3 + CUDA is available. If not, all methods
    return empty results and is_available() returns False.
    """

    def __init__(self, checkpoint: str = "facebook/sam3.1",
                 device: str = "auto"):
        self._available = False
        self._model = None
        self._processor = None
        self._device = None

        try:
            import torch
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            if device == "cpu" and not torch.backends.mps.is_available():
                # SAM3 is too slow on CPU for real-time; skip
                logger.info("[kinesia] SAM3: CUDA not available, "
                           "segmentation disabled (pipeline continues)")
                return

            # Try transformers SAM3
            try:
                from transformers import Sam3Model, Sam3Processor
                logger.info(f"[kinesia] SAM3: loading {checkpoint}...")
                self._model = Sam3Model.from_pretrained(
                    checkpoint, device_map=device)
                self._processor = Sam3Processor.from_pretrained(checkpoint)
                self._device = device
                self._available = True
                logger.info("[kinesia] SAM3: loaded successfully")
            except ImportError:
                logger.info("[kinesia] SAM3: transformers>=5.0 required "
                           "(pip install transformers>=5.0)")
            except Exception as e:
                logger.info(f"[kinesia] SAM3: model load failed: {e}")

        except ImportError:
            logger.info("[kinesia] SAM3: torch not available")

    def is_available(self) -> bool:
        return self._available

    def segment_frame(
        self,
        frame: np.ndarray,
        boxes: Optional[List[Tuple[float, float, float, float]]] = None,
        concepts: Optional[List[str]] = None,
    ) -> List[np.ndarray]:
        """Segment objects in frame using bounding box prompts.

        Args:
            frame: BGR image (H, W, 3)
            boxes: list of (x1, y1, x2, y2) bounding box prompts
            concepts: optional text prompts (e.g. "person", "basketball")

        Returns:
            List of (H, W) boolean masks, one per input box/concept.
            Empty list if SAM3 is not available.
        """
        if not self._available or self._model is None:
            return []

        import torch
        from PIL import Image as PILImage

        try:
            rgb = frame[:, :, ::-1].copy()  # BGR -> RGB
            pil_img = PILImage.fromarray(rgb)

            if boxes:
                inputs = self._processor(
                    images=pil_img,
                    input_boxes=[[list(b) for b in boxes]],
                    return_tensors="pt",
                ).to(self._device)
            elif concepts:
                inputs = self._processor(
                    images=pil_img,
                    text=concepts,
                    return_tensors="pt",
                ).to(self._device)
            else:
                return []

            with torch.inference_mode():
                outputs = self._model(**inputs)

            masks = self._processor.post_process_masks(
                outputs.pred_masks,
                inputs.original_sizes,
                inputs.reshaped_input_sizes,
            )[0]

            return [m.cpu().numpy().astype(bool) for m in masks]

        except Exception as e:
            logger.warning(f"[kinesia] SAM3 segmentation error: {e}")
            return []

    def draw_mask(self, frame: np.ndarray, mask: np.ndarray,
                  color: Tuple[int, int, int] = (80, 200, 255),
                  alpha: float = 0.35) -> np.ndarray:
        """Overlay a segmentation mask on the frame."""
        if mask is None or mask.shape[:2] != frame.shape[:2]:
            return frame
        overlay = frame.copy()
        overlay[mask] = color
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        # Draw contour
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, color, 1, cv2.LINE_AA)
        return frame


# Singleton for lazy loading
_segmenter: Optional[SAM3Segmenter] = None


def get_segmenter() -> SAM3Segmenter:
    global _segmenter
    if _segmenter is None:
        _segmenter = SAM3Segmenter()
    return _segmenter
