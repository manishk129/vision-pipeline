"""Event type and the hand-off queue between the motion stage and whatever runs next."""

import queue
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .types import Box
from ..constants import EVENT_BUS_MAXSIZE

__all__ = ["Box", "MotionEvent", "EventBus"]


@dataclass
class MotionEvent:
    kind: str                            # "start" | "frame" | "end"
    camera_id: str
    ts: float                            # unix time of the frame ("end": when motion was last seen)
    score: float                         # fraction of the analysis image that changed (0-1)
    peak_score: float                    # highest score so far in this motion episode
    boxes: List[Box] = field(default_factory=list)
    frame: Optional[np.ndarray] = None   # full-resolution BGR frame; treat as read-only
    event_id: Optional[int] = None       # filled in by EventSink
    snapshot_path: Optional[str] = None  # filled in by EventSink
    duration: float = 0.0                # seconds since the episode began


class EventBus:
    """Bounded hand-off queue.

    If the next stage falls behind, the OLDEST event is dropped so the motion
    stage never blocks (and never builds up lag).
    """

    def __init__(self, maxsize: int = EVENT_BUS_MAXSIZE):
        self._q: "queue.Queue[MotionEvent]" = queue.Queue(maxsize=maxsize)
        self.dropped = 0

    def publish(self, event: MotionEvent) -> None:
        while True:
            try:
                self._q.put_nowait(event)
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def get(self, timeout: Optional[float] = None) -> MotionEvent:
        """Blocks up to `timeout` seconds; raises queue.Empty if nothing arrives."""
        return self._q.get(timeout=timeout)
