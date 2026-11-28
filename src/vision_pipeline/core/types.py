"""Shared value types used across the pipeline.

Kept dependency-free (apart from the standard library) so every stage can
import from here without pulling in OpenCV, the queue, or the database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

Box = Tuple[int, int, int, int]  # x, y, w, h in full-resolution pixels

# Mask polygon points (instance seg) and semantic class statistics.
MaskPoly = Tuple[Tuple[int, int], ...]

# COCO class names in Ultralytics order (0..79). The YOLO26/YOLO11/YOLOv8
# pretrained detectors emit these 80 classes by default.
COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


@dataclass
class Detection:
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    mask_pts: Optional[MaskPoly] = None  # instance-seg polygon (if model provides it)
    mask_area: float = 0.0                # polygon area, px (det/seg) or pixel count (sem)
    pixel_ratio: float = 0.0              # semantic models only: fraction of image, 0-1

    @property
    def box(self):
        return (self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1)

    def describe(self) -> str:
        base = f"{self.class_name} {self.confidence:.2f} bbox=({self.x1},{self.y1},{self.x2},{self.y2})"
        if self.mask_pts:
            base += f" mask_pts={len(self.mask_pts)} mask_area={self.mask_area:.0f}"
        if self.pixel_ratio:
            base += f" pixels={self.pixel_ratio * 100:.1f}%"
        return base
