"""OpenCV segment recorder: rolling files, independent of motion detection.

Runs in its own thread so a slow disk never delays the motion gate. Frames
are written at a steady `fps`, filling short gaps by repeating the last
frame, so a segment's duration always matches wall-clock time.

Limits of using OpenCV for this:
- It can only re-encode (MPEG-4). For an RTSP camera, a stream-copy recorder
  (FFmpeg `-c copy`) is cheaper and keeps the original quality.
- A file is only finalised when it is closed. A hard crash or power cut loses
  the segment being written (at most `segment_seconds` of video), in mkv and
  mp4 alike. Shorter segments lose less; FFmpeg's segment muxer avoids this.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import TYPE_CHECKING

import cv2

from ..constants import (
    DEFAULT_CONTAINER,
    DEFAULT_RECORD_FPS,
    DEFAULT_RETENTION_HOURS,
    DEFAULT_SEGMENT_SECONDS,
    GAP_SECONDS,
)
from ..storage.index import _utc

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..storage.index import Index

__all__ = ["GAP_SECONDS", "SegmentRecorder"]


class SegmentRecorder(threading.Thread):
    """Records EVERYTHING to rolling segment files, independently of motion detection."""

    def __init__(self, source, index: Index, camera_id: str, root: str, fps: float = DEFAULT_RECORD_FPS,
                 segment_seconds: float = DEFAULT_SEGMENT_SECONDS, retention_hours: float = DEFAULT_RETENTION_HOURS,
                 container: str = DEFAULT_CONTAINER):
        super().__init__(daemon=True, name="recorder")
        self.source, self.index, self.camera_id, self.root = source, index, camera_id, root
        self.fps = fps
        self.segment_seconds = segment_seconds
        self.retention_hours = retention_hours
        self.container = container
        self.error = None
        self._halt = threading.Event()
        self._writer = None
        self._seg_id = None
        self._seg_start = 0.0
        self._seg_frames = 0
        self._last_ts = 0.0
        self._shape = None

    def _segment_path(self, ts: float) -> str:
        t = _utc(ts)
        folder = os.path.join(self.root, self.camera_id, t.strftime("%Y-%m-%d"))
        os.makedirs(folder, exist_ok=True)
        stamp = t.strftime("%Y%m%dT%H%M%S") + f"{t.microsecond // 1000:03d}Z"
        return os.path.join(folder, f"{self.camera_id}_{stamp}.{self.container}")

    def _open_segment(self, ts: float, frame) -> None:
        height, width = frame.shape[:2]
        path = self._segment_path(ts)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"VideoWriter could not open {path}")
        self._writer, self._shape = writer, frame.shape
        self._seg_start, self._seg_frames, self._last_ts = ts, 0, ts
        self._seg_id = self.index.open_segment(self.camera_id, path, ts)

    def _close_segment(self) -> None:
        if self._writer is None:
            return
        self._writer.release()
        self._writer = None
        self.index.close_segment(self._seg_id, self._last_ts, self._seg_frames)

    def _enforce_retention(self, now: float) -> None:
        if self.retention_hours <= 0:
            return
        cutoff = now - self.retention_hours * 3600
        for segment_id, segment_path in self.index.expired_segments(self.camera_id, cutoff):
            try:
                os.remove(segment_path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("could not delete %s: %s", segment_path, exc)
                continue
            self.index.delete_segment(segment_id)

    def run(self) -> None:
        last_seq = -1
        try:
            self._enforce_retention(time.time())
            while not self._halt.is_set():
                item = self.source.read(last_seq)
                if item is None:
                    if self.source.ended.is_set():
                        break
                    time.sleep(0.004)
                    continue
                seq, ts, frame = item
                last_seq = seq

                if self._writer is not None and (
                        ts - self._last_ts > GAP_SECONDS
                        or ts - self._seg_start >= self.segment_seconds
                        or frame.shape != self._shape):
                    self._close_segment()
                    self._enforce_retention(ts)
                if self._writer is None:
                    self._open_segment(ts, frame)

                # frames that should exist by now at a steady fps (the first frame counts as #1)
                owed = int((ts - self._seg_start) * self.fps) + 1 - self._seg_frames
                for _ in range(max(0, owed)):
                    self._writer.write(frame)
                    self._seg_frames += 1
                self._last_ts = ts
        except Exception as exc:  # keep the failure visible instead of dying silently
            self.error = exc
            logger.exception("recorder failed: %s", exc)
        finally:
            self._close_segment()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=10)
