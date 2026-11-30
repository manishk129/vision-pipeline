"""Module 1: camera -> record everything -> motion gate -> hand off to the next stage.

    camera ──► FrameSource ──┬──► SegmentRecorder ──► data/recordings/  (every frame, rolling files)
                             │
                             └──► MotionDetector ──► MotionGate ──► EventSink
                                                                      ├─ data/events/  (JPEG snapshots)
                                                                      ├─ data/index.db (segments + episodes)
                                                                      └─ EventBus ──► DetectionStage ──► data/index.db (detections)
                                                                                                + data/events/ (*_det.jpg)

Usage:
    vision-pipeline                                   # laptop webcam, preview window
    vision-pipeline --source 1                        # second camera
    vision-pipeline --source rtsp://user:pw@ip/stream
    vision-pipeline --source clip.mp4 --no-display    # replay a file as if it were live
    vision-pipeline --detector yolo --model models/yolo26n.pt
    vision-pipeline --detector yolo --classes person,car,truck
    python -m vision_pipeline --help                  # same, via module
Press 'q' in the preview window (or Ctrl+C) to stop.
"""

import argparse
import logging
import os
import queue
import threading
import time

import cv2

from .capture.source import FrameSource
from .constants import (
    DEFAULT_ALPHA,
    PHONE_CAMERA_RTSP,
    DEFAULT_ANALYSIS_WIDTH,
    DEFAULT_CLASSES,
    DEFAULT_CONF,
    DEFAULT_CONTAINER,
    DEFAULT_DETECTOR,
    DEFAULT_DEVICE,
    DEFAULT_DIFF_THRESHOLD,
    DEFAULT_EMIT_INTERVAL,
    DEFAULT_FEED_ENABLED,
    DEFAULT_FEED_QUEUE_NAME,
    DEFAULT_FEED_REDIS_HOST,
    DEFAULT_FEED_REDIS_PORT,
    DEFAULT_IMGSZ,
    DEFAULT_LOG_LEVEL,
    DEFAULT_LOG_YOLO_RAW,
    DEFAULT_MIN_AREA,
    DEFAULT_MODEL,
    DEFAULT_MOTION_FPS,
    DEFAULT_QUIET_SECONDS,
    DEFAULT_RECORD_FPS,
    DEFAULT_RETENTION_HOURS,
    DEFAULT_SEGMENT_SECONDS,
    DEFAULT_SHOW_CONF,
    DEFAULT_START_FRAMES,
    DEFAULT_VLM_DEVICE,
    DEFAULT_VLM_ENABLED,
    DEFAULT_VLM_MAX_NEW_TOKENS,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_NUM_FRAMES,
    DEFAULT_VLM_ON_START_ONLY,
    DEFAULT_VLM_PROMPT,
    DEFAULT_CAMERA_ID,
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCE,
    LOG_DIRNAME,
    PREVIEW_WINDOW_TITLE,
    RECORDING_CHOICES,
)
from .core.events import EventBus
from .core.logging_utils import configure_logging
from .detection.base import create_detector, annotate
from .detection.stage import DetectionStage
from .feed.publisher import FeedPublisher
from .motion.detector import MotionDetector
from .motion.gate import MotionGate
from .recording.recorder import SegmentRecorder
from .storage.index import Index
from .storage.sink import EventSink
from .vlm.describer import QwenVLMDescriber
from .vlm.stage import VLMStage

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Record a camera and gate it by motion")
    p.add_argument("--source", action="append", default=None,
                   help="webcam index, RTSP/HTTP URL, or video file; repeat for multiple "
                        "cameras (default: PHONE_CAMERA_RTSP from constants.py)")
    p.add_argument("--camera-id", default=DEFAULT_CAMERA_ID,
                   help="camera id for a single source (multi-source runs use cam0, cam1, ...)")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="where recordings, snapshots and index.db go")
    p.add_argument("--no-display", action="store_true", help="run without the preview window")

    g = p.add_argument_group("recording")
    g.add_argument("--no-record", action="store_true", help="skip recording (motion only)")
    g.add_argument("--record-fps", type=float, default=DEFAULT_RECORD_FPS)
    g.add_argument("--segment-seconds", type=float, default=DEFAULT_SEGMENT_SECONDS,
                   help="length of each file; a hard crash loses the file being written, so "
                        "shorter = less lost")
    g.add_argument("--retention-hours", type=float, default=DEFAULT_RETENTION_HOURS,
                   help="delete recordings older than this (0 = keep forever)")
    g.add_argument("--container", default=DEFAULT_CONTAINER, choices=list(RECORDING_CHOICES),
                   help="file format (mp4 opens in more players)")

    g = p.add_argument_group("motion")
    g.add_argument("--motion-fps", type=float, default=DEFAULT_MOTION_FPS, help="how often frames are analysed")
    g.add_argument("--analysis-width", type=int, default=DEFAULT_ANALYSIS_WIDTH)
    g.add_argument("--diff-threshold", type=int, default=DEFAULT_DIFF_THRESHOLD, help="pixel change (0-255) that counts")
    g.add_argument("--min-area", type=float, default=DEFAULT_MIN_AREA,
                   help="smallest moving blob, as a fraction of the frame")
    g.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="background update speed")
    g.add_argument("--start-frames", type=int, default=DEFAULT_START_FRAMES, help="consecutive hits to start an episode")
    g.add_argument("--quiet-seconds", type=float, default=DEFAULT_QUIET_SECONDS, help="calm time that ends an episode")
    g.add_argument("--emit-interval", type=float, default=DEFAULT_EMIT_INTERVAL,
                   help="seconds between frames handed on during motion")

    g = p.add_argument_group("detection")
    g.add_argument("--detector", default=DEFAULT_DETECTOR, choices=["none", "yolo"],
                   help="object detector for the next stage (none = print only)")
    g.add_argument("--model", default=DEFAULT_MODEL,
                   help="YOLO weights path (bare name like yolo26n.pt is downloaded to models/)")
    g.add_argument("--conf", type=float, default=DEFAULT_CONF, help="YOLO confidence threshold")
    g.add_argument("--device", default=DEFAULT_DEVICE,
                   help="YOLO device: cpu | cuda | 0 | gpu (gpu is mapped to 0)")
    g.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="YOLO inference size")
    g.add_argument("--classes", default=DEFAULT_CLASSES,
                   help="comma-separated class names or ids to keep, e.g. 'person,car' "
                        "(empty = all 80 COCO classes)")
    g.add_argument("--show-conf", type=float, default=DEFAULT_SHOW_CONF,
                   help="only draw boxes with confidence above this (display only)")
    g.add_argument("--log-yolo-raw", action="store_true", default=DEFAULT_LOG_YOLO_RAW,
                   help="log the raw Ultralytics result (task, boxes, masks, semantic summary)")

    g = p.add_argument_group("vlm")
    g.add_argument("--vlm", action="store_true", default=DEFAULT_VLM_ENABLED,
                   help="describe motion-event frames with a VLM and log the text")
    g.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL,
                   help="Hugging Face model id (default: Qwen/Qwen3-VL-2B-Instruct)")
    g.add_argument("--vlm-prompt", default=DEFAULT_VLM_PROMPT,
                   help="text instruction sent with every image")
    g.add_argument("--vlm-max-new-tokens", type=int, default=DEFAULT_VLM_MAX_NEW_TOKENS,
                   help="max tokens the VLM may generate per description")
    g.add_argument("--vlm-device", default=DEFAULT_VLM_DEVICE,
                   help="VLM device: cpu | cuda | 0 | gpu (gpu is mapped to cuda if available)")
    g.add_argument("--vlm-all-frames", action="store_true", default=not DEFAULT_VLM_ON_START_ONLY,
                   help="describe every frame-carrying event in an episode (start+frame), "
                        "not just the first; captures in-episode changes but is slower")
    g.add_argument("--vlm-num-frames", type=int, default=DEFAULT_VLM_NUM_FRAMES,
                   help="number of recent frames to pass to the VLM as video (default: 8)")

    g = p.add_argument_group("logging")
    g.add_argument("--log-dir", default=None,
                   help=f"where to write the per-run log file (default: <data-dir>/{LOG_DIRNAME}/)")
    g.add_argument("--log-level", default=DEFAULT_LOG_LEVEL,
                   help="logging level: DEBUG, INFO, WARNING, ERROR")
    return p.parse_args()


def _parse_classes(value: str):
    return [c.strip() for c in value.split(",") if c.strip()] or None


def _parse_sources(cli_sources):
    """CLI sources win; otherwise use the PHONE_CAMERA_RTSP array from constants."""
    sources = list(cli_sources) if cli_sources else list(PHONE_CAMERA_RTSP) or [DEFAULT_SOURCE]
    return sources


def _camera_ids(count: int, base_id: str):
    if count == 1:
        return [base_id]
    return [f"cam{index}" for index in range(count)]


def next_stage_stub(bus: EventBus, halt: threading.Event) -> None:
    """Placeholder consumer when no detector is selected. It only prints what it receives."""
    while True:
        try:
            motion_event = bus.get(timeout=0.2)
        except queue.Empty:
            if halt.is_set():
                return
            continue
        size_text = f"{motion_event.frame.shape[1]}x{motion_event.frame.shape[0]}" if motion_event.frame is not None else "-"
        logger.debug(
            "episode %s %s score=%.3f peak=%.3f boxes=%s frame=%s t+%.1fs %s",
            motion_event.event_id, motion_event.kind, motion_event.score,
            motion_event.peak_score, len(motion_event.boxes), size_text,
            motion_event.duration, motion_event.snapshot_path or "",
        )


def draw_preview(captured_frame, motion_boxes, motion_gate, motion_score, is_recording, detections=None, show_conf: float = DEFAULT_SHOW_CONF):
    preview_frame = captured_frame.copy()                      # never draw on the shared frame
    for box_x, box_y, box_w, box_h in motion_boxes:
        cv2.rectangle(preview_frame, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 0, 255), 2)
    if detections:                          # live YOLO boxes + class labels (confidence-filtered)
        preview_frame = annotate(preview_frame, detections, min_conf=show_conf)
    active = motion_gate.state == "active"
    cv2.rectangle(preview_frame, (0, 0), (preview_frame.shape[1], 30), (0, 0, 180) if active else (60, 60, 60), -1)
    cv2.putText(preview_frame, f"{'MOTION' if active else 'idle'}  score {motion_score:.3f}", (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if is_recording:
        cv2.circle(preview_frame, (preview_frame.shape[1] - 20, 15), 7, (0, 0, 255), -1)
    return preview_frame


def run_camera(args, index, source, camera_id, halt, show,
               object_detector=None, vlm_describer=None, publisher=None):
    """Run one complete camera pipeline: capture -> record -> motion -> detect/VLM."""
    capture_source = FrameSource(source).start()
    logger.info(
        "camera=%s source=%r reported_fps=%.1f data_dir=%s",
        camera_id, source, capture_source.fps, os.path.abspath(args.data_dir),
    )

    recorder = None
    if not args.no_record:
        recorder = SegmentRecorder(capture_source, index, camera_id, os.path.join(args.data_dir, "recordings"),
                                   fps=args.record_fps, segment_seconds=args.segment_seconds,
                                   retention_hours=args.retention_hours, container=args.container)
        recorder.start()

    motion_detector = MotionDetector(args.analysis_width, diff_threshold=args.diff_threshold,
                                     min_area_frac=args.min_area, alpha=args.alpha)
    motion_gate = MotionGate(camera_id, args.start_frames, args.quiet_seconds, args.emit_interval)
    bus = EventBus()
    vlm_bus = EventBus()
    sink = EventSink(index, os.path.join(args.data_dir, "events"), bus, extra_buses=(vlm_bus,))

    stage_halt = threading.Event()
    stub_consumer = None
    detection_stage = None
    if object_detector is None:
        logger.info("camera=%s: no detector selected, printing events only", camera_id)
        stub_consumer = threading.Thread(target=next_stage_stub, args=(bus, stage_halt),
                                         daemon=True, name=f"stub-{camera_id}")
        stub_consumer.start()
    else:
        detection_stage = DetectionStage(bus, index, object_detector,
                                         os.path.join(args.data_dir, "events"))
        detection_stage.start()

    vlm_stage = None
    if vlm_describer is not None:
        vlm_stage = VLMStage(vlm_bus, vlm_describer, on_start_only=not args.vlm_all_frames,
                             num_frames=args.vlm_num_frames, publisher=publisher)
        vlm_stage.start()

    min_gap = 1.0 / args.motion_fps
    last_seq, last_analysed = -1, 0.0
    motion_score, motion_boxes = 0.0, []
    try:
        while not halt.is_set():
            item = capture_source.read(last_seq)
            if item is not None:
                last_seq, event_ts, captured_frame = item
                if event_ts - last_analysed >= min_gap:          # throttle analysis, not the preview
                    last_analysed = event_ts
                    motion_score, motion_boxes = motion_detector.update(captured_frame)
                    for motion_event in motion_gate.update(event_ts, captured_frame, motion_score, motion_boxes):
                        sink.handle(motion_event)
                if show:
                    live_detections = detection_stage.get_latest() if detection_stage is not None else []
                    cv2.imshow(PREVIEW_WINDOW_TITLE,
                               draw_preview(captured_frame, motion_boxes, motion_gate, motion_score,
                                            recorder is not None, detections=live_detections,
                                            show_conf=args.show_conf))
            elif capture_source.ended.is_set():
                break
            else:
                time.sleep(0.003)

            if recorder is not None and not recorder.is_alive() and not capture_source.ended.is_set():
                logger.warning("camera=%s recorder stopped, shutting down", camera_id)
                break
            if show and cv2.waitKey(1) & 0xFF == ord("q"):
                halt.set()
                break
    except KeyboardInterrupt:
        logger.debug("keyboard interrupt, shutting down camera=%s", camera_id)
        halt.set()
    finally:
        for motion_event in motion_gate.flush():
            sink.handle(motion_event)
        stage_halt.set()
        if stub_consumer is not None:
            stub_consumer.join(timeout=3)
        if detection_stage is not None:
            detection_stage.stop()
        if vlm_stage is not None:
            vlm_stage.stop()
        if recorder is not None:
            recorder.stop()
        capture_source.stop()
        logger.debug("camera=%s done (events dropped by the hand-off queues: detection=%s vlm=%s)",
                     camera_id, bus.dropped, vlm_bus.dropped)


def main():
    args = parse_args()
    log_file_path = configure_logging(args.data_dir, console_level=args.log_level, log_dir=args.log_dir)
    logger.info(
        "run starting args=%s log_file=%s",
        vars(args), log_file_path if log_file_path is not None else "console-only",
    )
    sources = _parse_sources(args.source)
    camera_ids = _camera_ids(len(sources), args.camera_id)
    show = not args.no_display and len(sources) == 1
    if not args.no_display and len(sources) > 1:
        logger.info("multiple cameras: preview window disabled")
    logger.info("starting %d camera pipeline(s): %s", len(sources),
                ", ".join(f"{camera_id}={source!r}" for camera_id, source in zip(camera_ids, sources)))

    index = Index(os.path.join(args.data_dir, "index.db"))
    halt = threading.Event()

    object_detector = None
    if args.detector != "none":
        logger.info(
            "creating detector %s model=%s conf=%s device=%s imgsz=%s classes=%s log_yolo_raw=%s",
            args.detector, args.model, args.conf, args.device, args.imgsz, args.classes, args.log_yolo_raw,
        )
        object_detector = create_detector(args.detector, model=args.model, conf=args.conf,
                                          device=args.device, classes=_parse_classes(args.classes),
                                          imgsz=args.imgsz, log_yolo_raw=args.log_yolo_raw)
        try:
            object_detector.ensure_weights()  # type: ignore[attr-defined]
            logger.info(
                "detector %s ready (device=%r, classes=%s) shared by all cameras",
                args.detector, object_detector.device, len(object_detector.class_names),  # type: ignore[attr-defined]
            )
        except Exception as exc:
            logger.warning(
                "detector warm-up failed: %s (check --model/--device; continuing motion-only)", exc,
            )
            object_detector = None

    vlm_describer = None
    publisher = None
    if args.vlm:
        logger.info(
            "creating VLM describer model=%s prompt=%r device=%s max_new_tokens=%s",
            args.vlm_model, args.vlm_prompt, args.vlm_device, args.vlm_max_new_tokens,
        )
        vlm_describer = QwenVLMDescriber(model=args.vlm_model, prompt=args.vlm_prompt,
                                         device=args.vlm_device,
                                         max_new_tokens=args.vlm_max_new_tokens)
        try:
            vlm_describer.warm_up()  # downloads/loads weights at startup, not per event
        except Exception as exc:
            logger.warning(
                "VLM warm-up failed: %s (check --vlm-model/--vlm-device; continuing without captions)", exc,
            )
        else:
            vlm_on_start_only = not args.vlm_all_frames
            logger.info("VLM ready (describing %s) shared by all cameras",
                        "the first frame of each episode" if vlm_on_start_only
                        else "every frame-carrying event in an episode (start+frame)")
        if DEFAULT_FEED_ENABLED:
            logger.info(
                "publishing VLM descriptions to redis queue %r at %s:%s",
                DEFAULT_FEED_QUEUE_NAME, DEFAULT_FEED_REDIS_HOST, DEFAULT_FEED_REDIS_PORT,
            )
            publisher = FeedPublisher()

    try:
        if len(sources) == 1:
            run_camera(args, index, sources[0], camera_ids[0], halt, show,
                       object_detector, vlm_describer, publisher)
        else:
            camera_threads = [
                threading.Thread(
                    target=run_camera,
                    args=(args, index, source, camera_id, halt, show,
                          object_detector, vlm_describer, publisher),
                    name=f"pipeline-{camera_id}",
                    daemon=True,
                )
                for source, camera_id in zip(sources, camera_ids)
            ]
            for camera_thread in camera_threads:
                camera_thread.start()
            try:
                while any(camera_thread.is_alive() for camera_thread in camera_threads):
                    time.sleep(0.2)
            except KeyboardInterrupt:
                logger.debug("keyboard interrupt, shutting down all cameras")
            finally:
                halt.set()
                for camera_thread in camera_threads:
                    camera_thread.join(timeout=10)
    finally:
        cv2.destroyAllWindows()
        index.close()


if __name__ == "__main__":
    main()
