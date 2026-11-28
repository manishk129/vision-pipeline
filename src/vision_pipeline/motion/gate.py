"""Motion gate: turn noisy per-frame motion into clean episodes."""

from typing import List

from ..constants import DEFAULT_EMIT_INTERVAL, DEFAULT_QUIET_SECONDS, DEFAULT_START_FRAMES
from ..core.events import MotionEvent
from ..core.types import Box


class MotionGate:
    """Turns noisy per-frame motion into clean episodes: start -> frame... -> end.

    - starts after `start_frames` consecutive moving samples (ignores one-frame flickers)
    - emits a "frame" event every `emit_interval` seconds while motion continues
    - ends after `quiet_seconds` without motion
    """

    def __init__(self, camera_id: str, start_frames: int = DEFAULT_START_FRAMES,
                 quiet_seconds: float = DEFAULT_QUIET_SECONDS,
                 emit_interval: float = DEFAULT_EMIT_INTERVAL):
        self.camera_id = camera_id
        self.start_frames = start_frames
        self.quiet_seconds = quiet_seconds
        self.emit_interval = emit_interval
        self.state = "idle"            # "idle" | "active"
        self._hits = 0
        self._start_ts = 0.0
        self._last_motion_ts = 0.0
        self._last_emit_ts = 0.0
        self._peak = 0.0

    def _event(self, kind, ts, score, boxes, frame) -> MotionEvent:
        return MotionEvent(kind=kind, camera_id=self.camera_id, ts=ts, score=score,
                           peak_score=self._peak, boxes=list(boxes), frame=frame,
                           duration=max(0.0, ts - self._start_ts))

    def update(self, ts: float, frame, score: float, boxes: List[Box]) -> List[MotionEvent]:
        moving = bool(boxes)
        events: List[MotionEvent] = []

        if self.state == "idle":
            self._hits = self._hits + 1 if moving else 0
            if self._hits >= self.start_frames:
                self.state = "active"
                self._start_ts = self._last_motion_ts = self._last_emit_ts = ts
                self._peak = score
                events.append(self._event("start", ts, score, boxes, frame))
            return events

        if moving:
            self._last_motion_ts = ts
            self._peak = max(self._peak, score)
            if ts - self._last_emit_ts >= self.emit_interval:
                self._last_emit_ts = ts
                events.append(self._event("frame", ts, score, boxes, frame))
        elif ts - self._last_motion_ts >= self.quiet_seconds:
            events.append(self._end())
        return events

    def _end(self) -> MotionEvent:
        event = self._event("end", self._last_motion_ts, 0.0, [], None)
        self.state, self._hits = "idle", 0
        return event

    def flush(self) -> List[MotionEvent]:
        """Close an episode that is still open (call on shutdown)."""
        return [self._end()] if self.state == "active" else []
