"""SQLite index: segments, motion episodes, and detections."""

import os
import sqlite3
import threading
from datetime import datetime, timezone

import cv2

SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY, camera_id TEXT NOT NULL, path TEXT NOT NULL,
    start_ts REAL NOT NULL, end_ts REAL, frames INTEGER);
CREATE INDEX IF NOT EXISTS idx_segments_cam_time ON segments(camera_id, start_ts);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, camera_id TEXT NOT NULL,
    start_ts REAL NOT NULL, end_ts REAL, peak_score REAL, snapshots INTEGER);
CREATE INDEX IF NOT EXISTS idx_events_cam_time ON events(camera_id, start_ts);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL REFERENCES events(id),
    camera_id TEXT NOT NULL,
    ts REAL NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL,
    snapshot_path TEXT);
CREATE INDEX IF NOT EXISTS idx_detections_event_ts ON detections(event_id, ts);
CREATE INDEX IF NOT EXISTS idx_detections_cam_ts ON detections(camera_id, ts);
"""


def _utc(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc)


class Index:
    """Maps time -> video file, and records motion episodes. Thread-safe."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)
        self._recover_unclosed_segments()

    def _write(self, sql, args=()):
        with self._lock, self._db:
            return self._db.execute(sql, args).lastrowid

    def _read(self, sql, args=()):
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _recover_unclosed_segments(self) -> None:
        """Handle segments left open by a crash.

        OpenCV's writer only finalises a file when it is closed, so a hard crash
        usually leaves an unplayable file. Those are marked frames=0 and are
        skipped by lookups (the retention job still deletes them later). A file
        that does open is kept, with the file's modified time as its end.
        """
        for seg_id, path, start_ts in self._read(
                "SELECT id, path, start_ts FROM segments WHERE end_ts IS NULL"):
            end_ts, frames = start_ts, 0
            if os.path.exists(path):
                cap = cv2.VideoCapture(path)
                playable = cap.isOpened() and cap.read()[0]
                cap.release()
                if playable:
                    end_ts, frames = max(os.path.getmtime(path), start_ts), None
            self._write("UPDATE segments SET end_ts=?, frames=? WHERE id=?", (end_ts, frames, seg_id))

    # --- segments -----------------------------------------------------------
    def open_segment(self, camera_id, path, start_ts):
        return self._write("INSERT INTO segments(camera_id, path, start_ts) VALUES (?,?,?)",
                           (camera_id, path, start_ts))

    def close_segment(self, seg_id, end_ts, frames):
        self._write("UPDATE segments SET end_ts=?, frames=? WHERE id=?", (end_ts, frames, seg_id))

    def segments_between(self, camera_id, t0, t1):
        """Playable segments overlapping [t0, t1] as (path, start_ts, end_ts); end_ts None = still recording."""
        return self._read(
            "SELECT path, start_ts, end_ts FROM segments WHERE camera_id=? AND start_ts<=? "
            "AND (end_ts IS NULL OR end_ts>=?) AND COALESCE(frames, 1) > 0 ORDER BY start_ts",
            (camera_id, t1, t0))

    def expired_segments(self, camera_id, before_ts):
        return self._read("SELECT id, path FROM segments WHERE camera_id=? AND end_ts IS NOT NULL "
                          "AND end_ts<?", (camera_id, before_ts))

    def delete_segment(self, seg_id):
        self._write("DELETE FROM segments WHERE id=?", (seg_id,))

    # --- motion events ------------------------------------------------------
    def open_event(self, camera_id, start_ts):
        return self._write("INSERT INTO events(camera_id, start_ts, end_ts, peak_score, snapshots) "
                           "VALUES (?,?,?,0,0)", (camera_id, start_ts, start_ts))

    def update_event(self, event_id, end_ts, peak_score, snapshots):
        self._write("UPDATE events SET end_ts=?, peak_score=?, snapshots=? WHERE id=?",
                    (end_ts, peak_score, snapshots, event_id))

    # --- detections (YOLO stage) ---------------------------------------------
    def insert_detection(self, event_id, camera_id, ts, class_name, confidence,
                         x1, y1, x2, y2, snapshot_path=None):
        return self._write(
            "INSERT INTO detections(event_id, camera_id, ts, class_name, confidence,"
            " x1, y1, x2, y2, snapshot_path) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (event_id, camera_id, ts, class_name, confidence,
             int(x1), int(y1), int(x2), int(y2), snapshot_path))

    def detections_between(self, camera_id, t0, t1):
        return self._read(
            "SELECT event_id, ts, class_name, confidence, x1, y1, x2, y2, snapshot_path"
            " FROM detections WHERE camera_id=? AND ts BETWEEN ? AND ? ORDER BY ts",
            (camera_id, t0, t1))

    def close(self):
        with self._lock:
            self._db.close()
