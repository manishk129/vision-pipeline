import unittest

from vision_pipeline.core.events import MotionEvent
from vision_pipeline.feed.publisher import build_feed_message


class BuildFeedMessageTest(unittest.TestCase):
    def test_maps_vlm_output_into_incoming_feed_dto(self):
        event = MotionEvent(
            kind="frame", camera_id="cam0", ts=1700000010.5,
            score=0.123456, peak_score=0.2, event_id=7, duration=4.2,
            snapshot_path="events/x.jpg",
        )
        message = build_feed_message(
            event, frame_start_ts=1700000000.0, frame_end_ts=event.ts,
            description="a person walks", frame_count=8,
            elapsed=1.234, latency=2.0, source_location="gate",
            source_company_id="acme", model_name="Qwen/Qwen3-VL-2B-Instruct",
        )

        self.assertEqual(message["id"], "cam0-7-1700000010500")
        self.assertEqual(message["sourceCameraId"], "cam0")
        self.assertEqual(message["sourceLocation"], "gate")
        self.assertEqual(message["sourceCompanyId"], "acme")
        self.assertEqual(message["frameStartTimestamp"], "2023-11-14T22:13:20.000Z")
        self.assertEqual(message["frameEndTimestamp"], "2023-11-14T22:13:30.500Z")
        self.assertEqual(message["framesDuration"], "10.5s")
        self.assertEqual(message["frameDescription"], "a person walks")
        self.assertEqual(message["metadata"]["eventId"], 7)
        self.assertEqual(message["metadata"]["frames"], 8)
        self.assertNotIn("receivedAt", message)

    def test_missing_event_id_still_produces_a_string_id(self):
        event = MotionEvent(kind="start", camera_id="cam1", ts=1.0,
                            score=0.0, peak_score=0.0)
        message = build_feed_message(
            event, frame_start_ts=1.0, frame_end_ts=1.0, description="",
            frame_count=1, elapsed=0.0, latency=0.0,
        )
        self.assertEqual(message["id"], "cam1-0-1000")
        self.assertEqual(message["framesDuration"], "0.0s")


if __name__ == "__main__":
    unittest.main()
