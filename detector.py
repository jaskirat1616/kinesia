"""Detection backends for Hoop-Vision.

Two backends are supported and selected automatically:

1. Roboflow hosted inference  - used when ROBOFLOW_API_KEY + a project id are
   configured. Best when you have a custom-trained RF-DETR model on your
   Roboflow workspace for players/ball/rim.

2. Local `rfdetr` package     - on-device RF-DETR with pretrained COCO weights.
   Used as a fallback so the tool works on any video without an API key.

Both backends return a unified `Detection` dataclass so the rest of the
pipeline does not care where the boxes came from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    """A single detection normalized to Hoop-Vision's label space."""

    label: str          # one of: player, ball, rim
    confidence: float
    xyxy: tuple         # (x1, y1, x2, y2) in pixel coords


# Map of COCO class ids (used by the local rfdetr pretrained model) to the
# Hoop-Vision label space. RF-DETR's default checkpoint is COCO-trained, so it
# will not natively know "rim" - we treat "person" as "player" and "sports
# ball" as "ball". For a real "rim" class you should train a custom model on
# Roboflow and use the hosted backend.
COCO_TO_HOOP = {
    1: "player",   # person
    32: "ball",    # sports ball
}

# Labels we accept from a Roboflow custom project (case-insensitive match).
HOSTED_LABEL_ALIASES = {
    "player": "player",
    "person": "player",
    "ball": "ball",
    "basketball": "ball",
    "rim": "rim",
    "hoop": "rim",
    "basket": "rim",
}


def _normalize_label(raw: str) -> Optional[str]:
    return HOSTED_LABEL_ALIASES.get(str(raw).strip().lower())


class DetectionBackend:
    """Common interface for detection backends."""

    def detect(self, frame: np.ndarray) -> List[Detection]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Local rfdetr backend
# ---------------------------------------------------------------------------

class LocalRFDetr(DetectionBackend):
    """On-device RF-DETR via the `rfdetr` pip package."""

    def __init__(self, threshold: float = 0.35, variant: str = "nano"):
        self.threshold = threshold
        # Imported lazily so the rest of the tool works even if rfdetr is not
        # installed (e.g. only the Roboflow backend is used).
        # rfdetr >= 1.7 deprecated RFDETRBase; the new API exposes size-tiered
        # classes (RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge) that
        # download pretrained COCO weights by default.
        from rfdetr import (  # type: ignore
            RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge,
        )
        variants = {
            "nano": RFDETRNano,
            "small": RFDETRSmall,
            "medium": RFDETRMedium,
            "large": RFDETRLarge,
        }
        cls = variants.get(variant.lower(), RFDETRNano)
        self.model = cls()

    def detect(self, frame: np.ndarray) -> List[Detection]:
        detections = self.model.predict(frame, threshold=self.threshold)
        out: List[Detection] = []
        # predict() on a single image returns a supervision.Detections object
        # with numpy-array attributes: xyxy, class_id, confidence.
        xyxy = getattr(detections, "xyxy", None)
        if xyxy is None or len(xyxy) == 0:
            return out
        class_ids = getattr(detections, "class_id", None)
        confs = getattr(detections, "confidence", None)
        for i in range(len(xyxy)):
            cid = int(class_ids[i]) if class_ids is not None else -1
            label = COCO_TO_HOOP.get(cid)
            if label is None:
                continue
            conf = float(confs[i]) if confs is not None else 1.0
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            out.append(Detection(label, conf, (x1, y1, x2, y2)))
        return out


# ---------------------------------------------------------------------------
# Roboflow hosted backend
# ---------------------------------------------------------------------------

class RoboflowHosted(DetectionBackend):
    """Roboflow hosted RF-DETR inference via the `inference` SDK."""

    def __init__(self, project_id: str, model_version: int = 1, threshold: float = 0.35):
        self.threshold = threshold
        from inference import get_model  # type: ignore
        api_key = os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ROBOFLOW_API_KEY is not set. Either export it or fall back to "
                "the local rfdetr backend."
            )
        # project_id can be "workspace/project" or just "project".
        self.model = get_model(model_id=f"{project_id}/{model_version}", api_key=api_key)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        # inference expects RGB
        rgb = frame[:, :, ::-1] if frame.shape[-1] == 3 else frame
        result = self.model.infer(rgb, confidence=self.threshold)
        out: List[Detection] = []
        # result may be a list of dicts or an object; handle both.
        preds = result if isinstance(result, list) else [result]
        for pred in preds:
            for d in pred.get("predictions", []):
                label = _normalize_label(d.get("class", ""))
                if label is None:
                    continue
                cx, cy, w, h = d["x"], d["y"], d["width"], d["height"]
                x1, y1 = cx - w / 2, cy - h / 2
                x2, y2 = cx + w / 2, cy + h / 2
                out.append(Detection(label, float(d.get("confidence", 1.0)),
                                     (x1, y1, x2, y2)))
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_backend(threshold: float = 0.35, variant: str = "nano") -> DetectionBackend:
    """Pick the best available backend.

    Order of preference:
      1. Roboflow hosted if ROBOFLOW_API_KEY + ROBOFLOW_PROJECT_ID are set.
      2. Local rfdetr otherwise.
    """
    project = os.environ.get("ROBOFLOW_PROJECT_ID")
    if os.environ.get("ROBOFLOW_API_KEY") and project:
        try:
            version = int(os.environ.get("ROBOFLOW_MODEL_VERSION", "1"))
            print(f"[hoop-vision] using Roboflow hosted model: {project}/{version}")
            return RoboflowHosted(project, version, threshold)
        except Exception as e:  # pragma: no cover - environment dependent
            print(f"[hoop-vision] Roboflow backend failed ({e}), falling back to local rfdetr")
    print(f"[hoop-vision] using local rfdetr backend ({variant})")
    return LocalRFDetr(threshold, variant=variant)
