"""Motion detector: frame-difference against a slowly-updating background."""

from typing import List, Tuple

import cv2

from ..constants import (
    DEFAULT_ALPHA,
    DEFAULT_ANALYSIS_WIDTH,
    DEFAULT_DIFF_THRESHOLD,
    DEFAULT_MIN_AREA,
    MOTION_BLUR,
    MOTION_WARMUP_FRAMES,
)
from ..core.types import Box


class MotionDetector:
    """Compares each frame with a slowly-updating background image.

    Works on a small grayscale copy, so it is cheap. Returns the fraction of
    the image that changed plus bounding boxes in full-resolution coordinates.

    Known limits: needs a fixed camera, and a person who stands perfectly still
    is gradually absorbed into the background (lower `alpha` to hold longer).
    """

    def __init__(self, analysis_width: int = DEFAULT_ANALYSIS_WIDTH, blur: int = MOTION_BLUR,
                 diff_threshold: int = DEFAULT_DIFF_THRESHOLD,
                 min_area_frac: float = DEFAULT_MIN_AREA, alpha: float = DEFAULT_ALPHA,
                 warmup_frames: int = MOTION_WARMUP_FRAMES):
        self.analysis_width = analysis_width
        self.blur = blur if blur % 2 == 1 else blur + 1   # kernel size must be odd
        self.diff_threshold = diff_threshold
        self.min_area_frac = min_area_frac
        self.alpha = alpha
        self.warmup_frames = warmup_frames
        self._background = None
        self._seen = 0

    def update(self, frame) -> Tuple[float, List[Box]]:
        h, w = frame.shape[:2]
        scale = min(1.0, self.analysis_width / w)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)

        if self._background is None:
            self._background = gray.astype("float32")
            self._seen = 1
            return 0.0, []

        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._background))
        cv2.accumulateWeighted(gray, self._background, self.alpha)
        self._seen += 1
        if self._seen <= self.warmup_frames:   # let auto-exposure settle before judging
            return 0.0, []

        _, mask = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, None, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = self.min_area_frac * mask.size
        boxes: List[Box] = []
        changed = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            boxes.append((int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)))
            changed += area
        return changed / mask.size, boxes
