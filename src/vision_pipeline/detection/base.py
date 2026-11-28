"""Detector interface and factory.

Stages (``detection/stage.py``) depend only on this interface, so the
Ultralytics wrapper in ``detection/yolo.py`` can be swapped for any other
implementation without touching the wiring.
"""

from __future__ import annotations

import os
from typing import List, Protocol

import cv2

from ..constants import DEFAULT_SHOW_CONF, JPEG_QUALITY
from ..core.types import Detection


def filter_for_display(detections: List[Detection], min_conf: float = DEFAULT_SHOW_CONF) -> List[Detection]:
    """Keep only detections confident enough to display.

    Storage/logging keep everything above the model threshold (``--conf``);
    this filters only what gets drawn (live preview + ``*_det.jpg``).
    Semantic detections use pixel_ratio as confidence, so identical logic applies.
    """
    return [detection_entry for detection_entry in detections
            if detection_entry.confidence > min_conf]


class Detector(Protocol):
    """Structural interface for a frame detector."""

    def detect(self, frame) -> List[Detection]:
        """Return detections on one BGR frame."""
        ...


def list_classes(detector: Detector) -> List[str]:
    """Best-effort class names for a detector (falls back to COCO list)."""
    names = getattr(detector, "class_names", None)
    if names:
        return list(names)
    from ..core.types import COCO_CLASSES
    return list(COCO_CLASSES)


def annotate(frame, detections: List[Detection], min_conf: float = DEFAULT_SHOW_CONF):
    """Return a copy of ``frame`` with detections drawn on it (generic helper).

    Only detections with ``confidence > min_conf`` are drawn (display
    threshold, see ``constants.DEFAULT_SHOW_CONF``); lower-confidence
    detections are still logged and stored.
    """
    vis = frame.copy()
    for detection_entry in filter_for_display(detections, min_conf):
        if detection_entry.mask_pts:
            import numpy as np
            overlay = vis.copy()
            mask_points_array = np.array(detection_entry.mask_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [mask_points_array], (0, 255, 0))
            cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)
            cv2.polylines(vis, [mask_points_array], True, (0, 255, 0), 2)
        cv2.rectangle(vis, (detection_entry.x1, detection_entry.y1), (detection_entry.x2, detection_entry.y2), (0, 255, 0), 2)
        label_text = f"{detection_entry.class_name} {detection_entry.confidence:.2f}"
        cv2.putText(vis, label_text, (detection_entry.x1, max(0, detection_entry.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
    return vis


def save_annotated(annotated_frame, path: str, quality: int = JPEG_QUALITY) -> str:
    """Write an annotated frame as ``*_det.jpg`` next to the snapshot."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(path, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path


def create_detector(name: str = "yolo", **kwargs) -> Detector:
    """Pick a detector by name. Unknown names raise ``ValueError``."""
    name = name.lower()
    if name == "yolo":
        from .yolo import YOLODetector
        return YOLODetector(**kwargs)
    raise ValueError(f"Unknown detector {name!r}: expected 'yolo'")
