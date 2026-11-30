"""Central constants for the whole vision pipeline.

Single source of truth for every default / tuning value — model paths,
CLI defaults, thresholds, sizes, qualities. Stages import from here
(including as default argument values) instead of hard-coding literals,
so changing a default means editing one line.

Kept dependency-free: this module imports nothing from the package, so
any layer can import it without cycles.
"""

from __future__ import annotations

import os

# --- identities / layout ----------------------------------------------------
APP_NAME = "vision-pipeline"
MODELS_DIR = "models"
DATA_DIR = "data"
DEFAULT_DATA_DIR = DATA_DIR  # CLI alias
INDEX_FILENAME = "index.db"
RECORDINGS_DIR = "recordings"
EVENTS_DIR = "events"
INDEX_PATH = os.path.join(DATA_DIR, INDEX_FILENAME)

# --- capture ----------------------------------------------------------------
DEFAULT_SOURCE = "0"
# One entry per camera. Each source gets its own capture, recording, motion,
# detection and VLM pipeline; multi-camera runs use camera ids cam0, cam1, ...
PHONE_CAMERA_RTSP = [
    "rtsp://192.168.1.9:8554/",
    "rtsp://192.168.1.36:8554/"
]
DEFAULT_CAMERA_ID = "cam0"
DEFAULT_RECONNECT_DELAY = 2.0
CAPTURE_BUFFER_SIZE = 1  # CAP_PROP_BUFFERSIZE

# --- recording --------------------------------------------------------------
DEFAULT_RECORD_FPS = 15.0
DEFAULT_SEGMENT_SECONDS = 60.0
DEFAULT_RETENTION_HOURS = 24.0
DEFAULT_CONTAINER = "mkv"
RECORDING_CHOICES = ("mkv", "mp4")
GAP_SECONDS = 2.0  # stall longer than this starts a new segment

# --- motion (frame-diff) ----------------------------------------------------
DEFAULT_MOTION_FPS = 5.0
DEFAULT_ANALYSIS_WIDTH = 600  # downscale width for diff (was 320, tuned to 600)
DEFAULT_DIFF_THRESHOLD = 25
DEFAULT_MIN_AREA = 0.005
DEFAULT_ALPHA = 0.02
MOTION_BLUR = 21
MOTION_WARMUP_FRAMES = 15
DEFAULT_START_FRAMES = 2
DEFAULT_QUIET_SECONDS = 3.0
DEFAULT_EMIT_INTERVAL = 1.0

# --- detection (YOLO) -------------------------------------------------------
DEFAULT_DETECTOR = "none"
DEFAULT_YOLO_MODEL = "yolo26m.pt"  # relative to ``models/`` on first use
DEFAULT_MODEL = os.path.join(MODELS_DIR, DEFAULT_YOLO_MODEL)
DEFAULT_MODEL_FILENAME = os.path.basename(DEFAULT_MODEL)
DEFAULT_CONF = 0.5
DEFAULT_SHOW_CONF = 0.1  # only draw boxes with confidence > this (display only)
DEFAULT_DEVICE = "gpu"  # friendly name; YOLODetector normalizes to 0
DEFAULT_IMGSZ = 640
DEFAULT_CLASSES = ""  # empty string = all COCO classes
DEFAULT_VERBOSE = False
DEFAULT_LOG_YOLO_RAW = False
DETECTION_STAGE_NAME = "detector"
DETECTION_LIVE_TTL = 3.0

# --- vlm (after detection) ---------------------------------------------------
# Vision-language captioner from Hugging Face. Enabled with --vlm; the model
# weights (~4 GB for the 2B) are downloaded to the HF cache on first use.
DEFAULT_VLM_ENABLED = False
DEFAULT_VLM_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_VLM_PROMPT = "Identify if actions being done by the person in the video"
DEFAULT_VLM_MAX_NEW_TOKENS = 128
DEFAULT_VLM_NUM_FRAMES = 8
DEFAULT_VLM_FRAME_MAX_SIDE = 640  # downscale before the video processor; keeps CPU/RAM in check
# True  = describe only the episode's first ("start") frame (cheap).
# False = describe every frame-carrying event in the episode ("start" +
#         "frame" kinds) so changes inside the episode are captured.
#         Note: at ~3s/caption on 4-bit GPU this can lag behind 1s emits;
#         the VLM bus drops oldest events to avoid blocking.
DEFAULT_VLM_ON_START_ONLY = False
DEFAULT_VLM_DEVICE = "gpu"  # friendly name; normalized like the YOLO device

# --- storage / events -------------------------------------------------------
JPEG_QUALITY = 85
EVENT_BUS_MAXSIZE = 64

# --- feed publishing (BullMQ queue consumed by vision-core-engine) ----------
# Edit these directly; publishing has no CLI flags.
DEFAULT_FEED_ENABLED = True
DEFAULT_FEED_QUEUE_NAME = "feed"
FEED_JOB_NAME = "summarize"
DEFAULT_FEED_REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
DEFAULT_FEED_REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
DEFAULT_FEED_REDIS_TIMEOUT = 3.0  # seconds; keeps a dead Redis from stalling the VLM stage
DEFAULT_FEED_SOURCE_LOCATION = "Cam0"
DEFAULT_FEED_SOURCE_COMPANY_ID = "manish company"

# --- logging ----------------------------------------------------------------
LOG_DIRNAME = "logs"
LOG_FILENAME_PREFIX = "vision-pipeline"
LOG_FILENAME_SUFFIX = ".log"
DEFAULT_LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-8s %(threadName)-10s %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

# --- misc -------------------------------------------------------------------
PREVIEW_WINDOW_TITLE = "camera (q to quit)"
SOURCE_PACE_FALLBACK_FPS = 25.0
