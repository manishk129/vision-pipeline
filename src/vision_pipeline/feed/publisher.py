"""Publish VLM descriptions in the core engine's ``IncomingFeedDto`` shape.

The queue is BullMQ (``bull:feed:*``), not a plain Redis list, so jobs are
added through the official Python client. Each job carries a one-element
batch, matching the worker's ``Job<FeedEvent[]>`` payload.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import redis.asyncio as redis_async
from bullmq import Queue

from ..constants import (
    DEFAULT_FEED_QUEUE_NAME,
    DEFAULT_FEED_REDIS_HOST,
    DEFAULT_FEED_REDIS_PORT,
    DEFAULT_FEED_REDIS_TIMEOUT,
    DEFAULT_FEED_SOURCE_COMPANY_ID,
    DEFAULT_FEED_SOURCE_LOCATION,
    FEED_JOB_NAME,
)
from ..core.events import MotionEvent

logger = logging.getLogger(__name__)


def _iso(ts: float) -> str:
    """Unix seconds -> ``2026-11-29T06:05:00.000Z`` (the DTO's format)."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


def build_feed_message(
    event: MotionEvent,
    *,
    frame_start_ts: float,
    frame_end_ts: float,
    description: str,
    frame_count: int,
    elapsed: float,
    latency: float,
    source_location: str = DEFAULT_FEED_SOURCE_LOCATION,
    source_company_id: str = DEFAULT_FEED_SOURCE_COMPANY_ID,
    model_name: Optional[str] = None,
) -> dict:
    """Build one ``IncomingFeedDto`` object (the VLM text goes in frameDescription)."""
    event_id = event.event_id if event.event_id is not None else 0
    return {
        "id": f"{event.camera_id}-{event_id}-{int(frame_end_ts * 1000)}",
        "sourceCameraId": event.camera_id,
        "sourceLocation": source_location,
        "sourceCompanyId": source_company_id,
        "frameStartTimestamp": _iso(frame_start_ts),
        "frameEndTimestamp": _iso(frame_end_ts),
        "framesDuration": f"{max(0.0, frame_end_ts - frame_start_ts):.1f}s",
        "frameDescription": description,
        "metadata": {
            "eventId": event.event_id,
            "motionScore": round(event.score, 4),
            "frames": frame_count,
            "vlmModel": model_name,
            "vlmInferenceSeconds": round(elapsed, 3),
            "snapshotPath": event.snapshot_path,
        },
    }


class FeedPublisher:
    """Best-effort producer for the BullMQ ``feed`` queue.

    A connection is opened per publish: VLM output arrives seconds apart, so
    this stays simple and never holds a broken socket. A failed publish is
    logged and dropped; it never stops the pipeline.
    """

    def __init__(
        self,
        redis_host: str = DEFAULT_FEED_REDIS_HOST,
        redis_port: int = DEFAULT_FEED_REDIS_PORT,
        queue_name: str = DEFAULT_FEED_QUEUE_NAME,
        job_name: str = FEED_JOB_NAME,
        source_location: str = DEFAULT_FEED_SOURCE_LOCATION,
        source_company_id: str = DEFAULT_FEED_SOURCE_COMPANY_ID,
        timeout: float = DEFAULT_FEED_REDIS_TIMEOUT,
    ):
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.queue_name = queue_name
        self.job_name = job_name
        self.source_location = source_location
        self.source_company_id = source_company_id
        self.timeout = timeout

    def publish(
        self,
        event: MotionEvent,
        *,
        frame_start_ts: float,
        frame_end_ts: float,
        description: str,
        frame_count: int,
        elapsed: float,
        latency: float,
        model_name: Optional[str] = None,
    ) -> bool:
        """Add one message; returns False (and logs) when Redis rejects it."""
        message = build_feed_message(
            event,
            frame_start_ts=frame_start_ts,
            frame_end_ts=frame_end_ts,
            description=description,
            frame_count=frame_count,
            elapsed=elapsed,
            latency=latency,
            source_location=self.source_location,
            source_company_id=self.source_company_id,
            model_name=model_name,
        )
        try:
            asyncio.run(self._enqueue(message))
        except Exception as exc:  # best effort: the pipeline must keep running
            logger.warning(
                "feed publish failed (queue=%s, event=%s): %s",
                self.queue_name, event.event_id, exc,
            )
            return False
        logger.info(
            "published feed message id=%s event=%s queue=%s",
            message["id"], event.event_id, self.queue_name,
        )
        return True

    async def _enqueue(self, message: dict) -> None:
        client = redis_async.Redis(
            host=self.redis_host,
            port=self.redis_port,
            decode_responses=True,
            socket_connect_timeout=self.timeout,
            socket_timeout=self.timeout,
        )
        queue = Queue(self.queue_name, {"connection": client})
        try:
            await queue.add(self.job_name, [message])
        finally:
            await queue.close()
