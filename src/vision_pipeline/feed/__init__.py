"""Feed publishing: VLM descriptions -> BullMQ queue ``feed``.

The core engine (``vision-core-engine``) consumes this queue with a BullMQ
worker, so messages are added through the official ``bullmq`` client rather
than a plain Redis list.
"""

from .publisher import FeedPublisher, build_feed_message

__all__ = ["FeedPublisher", "build_feed_message"]
