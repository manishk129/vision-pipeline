"""VLM stage: consume motion events, describe each frame with a VLM, log it.

Mirrors ``detection/stage.py``: a background thread on its own ``EventBus``
(so the detector and the VLM each get every event independently), calling
``describer.describe(frame)`` and writing the description to the per-run log.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

from ..constants import DEFAULT_VLM_NUM_FRAMES, DEFAULT_VLM_ON_START_ONLY
from ..core.events import EventBus

logger = logging.getLogger(__name__)


class VLMStage(threading.Thread):
    """Background consumer: EventBus -> VLM describer -> log."""

    def __init__(
        self,
        bus: EventBus,
        describer,
        on_start_only: bool = DEFAULT_VLM_ON_START_ONLY,
        num_frames: int = DEFAULT_VLM_NUM_FRAMES,
    ):
        super().__init__(name="vlm", daemon=True)
        self.bus = bus
        self.describer = describer
        self.on_start_only = on_start_only
        self.num_frames = max(1, num_frames)
        self.error: Optional[Exception] = None
        self._halt = threading.Event()
        self._buffer: list = []
        self._current_episode: Optional[int] = None

    def stop(self) -> None:
        self._halt.set()

    def _handle(self, event, frames: list) -> None:
        if not frames:
            return
        started_at = time.time()
        try:
            description = self.describer.describe(frames)
        except Exception as exc:  # keep the stage alive; log and move on
            logger.warning("VLM describe failed: %s", exc)
            return
        elapsed = time.time() - started_at
        # end-to-end latency: capture -> description available
        # (includes bus queue wait + describe() inference time)
        latency = time.time() - event.ts
        logger.info(
            "VLM episode %s %s ts=%.3f frames=%d took=%.2fs latency=%.2fs frame=%s description=%r",
            event.event_id, event.kind, event.ts, len(frames), elapsed, latency,
            event.snapshot_path or "", description,
        )

    def run(self) -> None:
        while True:
            try:
                event = self.bus.get(timeout=0.2)
            except queue.Empty:
                if self._halt.is_set():
                    return
                continue
            try:
                self._handle_batch(event)
            except Exception as exc:  # keep the failure visible instead of dying silently
                self.error = exc
                logger.exception("VLM stage failed: %s", exc)

    def _handle_batch(self, first_event) -> None:
        """Coalescing consumer: update frame buffer and describe the current frame window.

        Captioning takes seconds while events can arrive frequently, so a
        plain FIFO consumer builds up a backlog. We maintain a sliding
        window of up to `num_frames` for the current episode and describe
        the newest window.
        """
        batch = [first_event]
        while True:  # drain whatever is already queued (non-blocking)
            try:
                batch.append(self.bus.get(timeout=0))
            except queue.Empty:
                break

        for e in batch:
            if e.event_id != self._current_episode:
                self._current_episode = e.event_id
                self._buffer.clear()

            if e.frame is not None:
                self._buffer.append(e.frame)
                if len(self._buffer) > self.num_frames:
                    self._buffer.pop(0)

            if e.kind == "end":
                self._buffer.clear()

        if self.on_start_only:
            candidates = [e for e in batch if e.frame is not None and e.kind == "start"]
        else:
            candidates = [e for e in batch if e.frame is not None]
        if not candidates or not self._buffer:
            return
        skipped = len(candidates) - 1
        if skipped:
            logger.debug("VLM coalesced %d queued frame event(s), describing the newest window", skipped)
        self._handle(candidates[-1], list(self._buffer))
