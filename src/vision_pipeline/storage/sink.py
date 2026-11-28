"""Event sink: persists motion events, then hands them to the queue."""

import os

import cv2

from ..constants import JPEG_QUALITY
from ..core.events import EventBus, MotionEvent
from .index import Index, _utc
from typing import List


class EventSink:
    """Persists each motion event (index row + JPEG snapshot), then hands it to the bus(es)."""

    def __init__(self, index: Index, events_root: str, bus: EventBus,
                 jpeg_quality: int = JPEG_QUALITY, extra_buses: List[EventBus] = ()):
        self.index, self.root, self.bus, self.quality = index, events_root, bus, jpeg_quality
        self.extra_buses = list(extra_buses)
        self._event_id = None
        self._snapshots = 0

    def _save_snapshot(self, event: MotionEvent) -> str:
        folder = os.path.join(self.root, event.camera_id, _utc(event.ts).strftime("%Y-%m-%d"))
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{self._event_id:06d}_{int(event.ts * 1000)}.jpg")
        cv2.imwrite(path, event.frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return path

    def handle(self, event: MotionEvent) -> None:
        if event.kind == "start":
            self._event_id = self.index.open_event(event.camera_id, event.ts)
            self._snapshots = 0
        if self._event_id is None:       # ignore stray events with no open episode
            return
        event.event_id = self._event_id
        if event.frame is not None:
            event.snapshot_path = self._save_snapshot(event)
            self._snapshots += 1
        self.index.update_event(self._event_id, event.ts, event.peak_score, self._snapshots)
        if event.kind == "end":
            self._event_id = None
        self.bus.publish(event)
        for extra_bus in self.extra_buses:
            extra_bus.publish(event)
