"""Frame source: a webcam index, an RTSP/HTTP URL, or a video file behind one interface.

A background thread keeps grabbing frames, so slow consumers never make the
camera buffer back up. Consumers ask for "the newest frame after sequence N",
so the recorder and the motion stage each read the same camera independently.

Frames are shared between consumers: treat them as read-only (copy before drawing).
"""

import logging
import os

from ..constants import (
    CAPTURE_BUFFER_SIZE,
    DEFAULT_RECONNECT_DELAY,
    SOURCE_PACE_FALLBACK_FPS,
)

logger = logging.getLogger(__name__)

# Must be set before OpenCV opens an RTSP stream. TCP avoids the smeared frames
# that UDP packet loss causes. Harmless for webcams and files.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import threading  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402


class FrameSource:
    def __init__(self, source=0, reconnect_delay: float = DEFAULT_RECONNECT_DELAY):
        text = str(source)
        self.source = int(text) if text.isdigit() else text
        self.is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        self.reconnect_delay = reconnect_delay
        self.fps = 0.0                       # as reported by the device (may be 0 or wrong)
        self.ended = threading.Event()       # set when a file source reaches its end
        self._cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="capture")

    def _open(self):
        capture = cv2.VideoCapture(self.source)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_BUFFERSIZE, CAPTURE_BUFFER_SIZE)  # ignored by some backends
            return capture
        capture.release()
        return None

    def start(self) -> "FrameSource":
        self._cap = self._open()
        if self._cap is None:
            raise RuntimeError(f"Could not open video source: {self.source!r}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        logger.info("capture source %r ready reported_fps=%.1f", self.source, self.fps)
        self._thread.start()
        return self

    def _run(self) -> None:
        # Files are played back in real time so they behave like a live camera.
        pace = (1.0 / (self.fps if self.fps > 1 else SOURCE_PACE_FALLBACK_FPS)) if self.is_file else 0.0
        while not self._halt.is_set():
            if self._cap is None:
                logger.warning("reconnecting to %r ...", self.source)
                time.sleep(self.reconnect_delay)
                self._cap = self._open()
                continue

            started_at: float = time.time()
            captured_ok, captured_frame = self._cap.read()
            if not captured_ok:
                self._cap.release()
                self._cap = None
                if self.is_file:
                    self.ended.set()
                    return
                logger.warning("capture read failed for %r", self.source)
                continue

            with self._lock:
                self._frame, self._ts, self._seq = captured_frame, time.time(), self._seq + 1
            if pace:
                time.sleep(max(0.0, pace - (time.time() - started_at)))

    def read(self, after_seq: int = -1):
        """Newest (seq, timestamp, frame) if it is newer than `after_seq`, else None."""
        with self._lock:
            if self._frame is None or self._seq <= after_seq:
                return None
            return self._seq, self._ts, self._frame

    def stop(self) -> None:
        self._halt.set()
        self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
