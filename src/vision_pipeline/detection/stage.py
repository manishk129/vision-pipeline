"""Detection stage: consume motion events, run a detector, store results.

Works with any ``Detector`` (see ``detection/base.py``): the stage only
calls ``detector.detect(frame)``. For events that carry a frame it stores
one row per detection and writes an annotated ``*_det.jpg`` next to the
plain snapshot.

It also publishes the latest detections to a thread-safe cell so the CLI
preview can draw live ``class_name 0.90`` labels.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import List, Optional

from ..constants import DETECTION_LIVE_TTL, DETECTION_STAGE_NAME, JPEG_QUALITY
from ..core.events import EventBus
from ..core.types import Detection
from .base import Detector, annotate, save_annotated

logger = logging.getLogger(__name__)


class DetectionStage(threading.Thread):
    """Background consumer: EventBus -> detector -> index + annotated JPEG.

    Attributes:
        latest: the most recent (ts, detections) list; safe to read from
            the preview thread via ``get_latest()``.
    """

    def __init__(
        self,
        bus: EventBus,
        index,
        detector: Detector,
        events_root: str,
        jpeg_quality: int = JPEG_QUALITY,
        name: str = DETECTION_STAGE_NAME,
        live_ttl: float = DETECTION_LIVE_TTL,
    ):
        super().__init__(daemon=True, name=name)
        self.bus = bus
        self.index = index
        self.detector = detector
        self.root = events_root
        self.quality = jpeg_quality
        self.live_ttl = live_ttl
        self._halt = threading.Event()
        self.error: Optional[BaseException] = None
        self._lock = threading.Lock()
        self._latest_ts = 0.0
        self._latest: List[Detection] = []

    def get_latest(self, now: Optional[float] = None) -> List[Detection]:
        """Latest detections if fresh (< live_ttl), else ``[]``."""
        stamp = time.time() if now is None else now
        with self._lock:
            if stamp - self._latest_ts <= self.live_ttl:
                return list(self._latest)
            return []

    def _publish(self, ts: float, detections: List[Detection]) -> None:
        with self._lock:
            self._latest_ts = ts
            self._latest = list(detections)

    def _det_path(self, event) -> str:
        """Annotated path: same basename as the snapshot, with a ``_det`` suffix."""
        snap = event.snapshot_path or ""
        if snap:
            root, ext = os.path.splitext(snap)
            return f"{root}_det{ext or '.jpg'}"
        return ""

    def _handle(self, motion_event) -> None:
        model_name = os.path.basename(getattr(self.detector, "model_path", "") or "?")
        logger.debug(
            "episode %s %s score=%.3f ts=%.3f %s (model=%s)",
            motion_event.event_id, motion_event.kind, motion_event.score, motion_event.ts,
            motion_event.snapshot_path or "", model_name,
        )
        if motion_event.frame is None or motion_event.event_id is None:
            return
        try:
            detection_list: List[Detection] = self.detector.detect(motion_event.frame)
        except Exception as exc:  # keep the stage alive; log and move on
            logger.warning("inference failed: %s", exc)
            return
        task_name = getattr(self.detector, "task", None) or getattr(self.detector, "_model", None) and getattr(self.detector._model, "task", "?") or "?"
        # publish before drawing/saving so the preview updates even on IO errors
        self._publish(time.time(), detection_list)
        annotated_path = ""
        if detection_list:
            annotated_path = self._det_path(motion_event)
            if annotated_path:
                annotated_frame = annotate(motion_event.frame, detection_list)
                save_annotated(annotated_frame, annotated_path, self.quality)
        for detection_entry in detection_list:
            self.index.insert_detection(
                motion_event.event_id, motion_event.camera_id, motion_event.ts,
                detection_entry.class_name, detection_entry.confidence,
                detection_entry.x1, detection_entry.y1, detection_entry.x2, detection_entry.y2,
                annotated_path or None,
            )
        if detection_list:
            items_text = ", ".join(detection_entry.describe() for detection_entry in detection_list)
            logger.debug(
                "episode %s -> %s objects task=%s [%s], %s",
                motion_event.event_id, len(detection_list), task_name, items_text, annotated_path,
            )
        else:
            logger.debug(
                "episode %s -> 0 objects (task=%s classes=%s)",
                motion_event.event_id, task_name,
                list(getattr(self.detector, "class_names", []) or [])[:6],
            )

    def run(self) -> None:
        while True:
            try:
                motion_event = self.bus.get(timeout=0.2)
            except queue.Empty:
                if self._halt.is_set():
                    return
                continue
            try:
                self._handle(motion_event)
            except Exception as exc:  # keep the failure visible instead of dying silently
                self.error = exc
                logger.exception("detection stage failed: %s", exc)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=3)
