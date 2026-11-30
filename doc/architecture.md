# Vision Pipeline — Architecture

> Camera → always-on recording → motion gate → YOLO detection/segmentation,
> with a SQLite index tying it all together.

## 1. Data flow

```
                       ┌──────────────────────────── FrameSource (thread) ──┐
                       │            newest-frame cell (seq, ts, BGR frame)  │
                       └───────┬──────────────────────────────┬─────────────┘
                               │ read(seq)                    │ read(seq)
                               ▼                              ▼
                   ┌───────────────────────┐      ┌──────────────────────────┐
                   │  SegmentRecorder      │      │  main loop (cli.main)    │
                   │  (thread)             │      │  - MotionDetector        │
                   │  every frame →        │      │    (throttled motion_fps)│
                   │  data/recordings/     │      │  - MotionGate            │
                   │  rolling segments +   │      │    episodes: start/frame/│
                   │  segments table       │      │    end MotionEvent       │
                   └───────────────────────┘      └───────────┬──────────────┘
                                                              ▼
                                                   ┌──────────────────────┐
                                                   │  EventSink           │
                                                   │  - events row in DB  │
                                                   │  - JPEG snapshot in  │
                                                   │    data/events/      │
                                                   │  - publish on 2 buses│
                                                   └──────┬───────┬───────┘
                                                          ▼       ▼
                                        ┌─────────────────────────┐ ┌──────────────────────┐
                                        │ DetectionStage (thread) │ │ VLMStage (thread)    │
                                        │  EventBus → detector    │ │ EventBus → describer │
                                        │  - detections rows      │ │ - description in log │
                                        │  - annotated *_det.jpg  │ │   (first frame per   │
                                        │  - live cell for preview│ │   episode, --vlm)    │
                                        └─────────────────────────┘ └──────────────────────┘
```

Two consumers read the camera independently (recording never stalls on
detection). The hand-off to the next stage is a **bounded queue**
(`EventBus`, size 64): if the detector falls behind, the *oldest* event is
dropped so the motion stage never blocks.

## 2. Package layout

```
vlm/
├── pyproject.toml                  uv project (hatchling), console script: vision-pipeline
├── constants.py → src/vision_pipeline/constants.py   ← every default lives here
├── models/                         YOLO weights (git-ignored, auto-download)
├── data/                           runtime output (git-ignored)
│   ├── index.db                    SQLite (WAL)
│   ├── recordings/                 rolling mp4/avi segments
│   ├── events/                     JPEG snapshots + *_det.jpg annotated copies
│   └── logs/                       per-run log file (vision-pipeline-<stamp>.log)
├── doc/
│   └── architecture.md             this file
└── src/vision_pipeline/
    ├── cli.py                      arg parsing, wiring, main loop, preview drawing
    ├── __main__.py                 python -m vision_pipeline
    ├── constants.py                single source of truth for all defaults
    ├── core/
    │   ├── types.py                Box, MaskPoly, COCO_CLASSES, Detection dataclass
    │   ├── events.py               MotionEvent + EventBus (bounded, drops oldest)
    │   └── logging_utils.py        configure_logging(): console + per-run file
    ├── capture/
    │   └── source.py               FrameSource: webcam index / RTSP / file (thread)
    ├── recording/
    │   └── recorder.py             SegmentRecorder: rolling segments + retention
    ├── motion/
    │   ├── detector.py             MotionDetector: background subtract → score+boxes
    │   └── gate.py                 MotionGate: score history → episodes
    ├── detection/
    │   ├── base.py                 Detector protocol, create_detector(), annotate()
    │   │                           + filter_for_display(), save_annotated()
    │   ├── yolo.py                 YOLODetector: only Ultralytics-specific file
    │   └── stage.py                DetectionStage thread (bus → detect → store)
    ├── vlm/
    │   ├── describer.py            QwenVLMDescriber: only Hugging-Face-specific file
    │   └── stage.py                VLMStage thread (own bus → describe → log → optional publish)
    ├── feed/
    │   └── publisher.py            FeedPublisher: VLM text → BullMQ 'feed' queue
    └── storage/
        ├── index.py                Index: SQLite segments / events / detections
        └── sink.py                 EventSink: snapshot + DB row + publish
```

## 3. Stage reference

### 3.1 capture — `FrameSource`
- Background thread grabs frames into a lock-protected cell; consumers ask for
  "the newest frame after sequence N", so each consumer sees every frame
  independently (no shared buffer starvation).
- Accepts an int (webcam index), an RTSP/HTTP URL, or a video file. Files are
  paced to their reported FPS so replay behaves like a live camera.
- RTSP is forced to TCP via `OPENCV_FFMPEG_CAPTURE_OPTIONS`.
- Auto-reconnects (`DEFAULT_RECONNECT_DELAY`) on read failure; sets `ended`
  when a file finishes.

### 3.2 recording — `SegmentRecorder`
- Writes every frame to rolling files (`DEFAULT_SEGMENT_SECONDS` per file).
- Frames are timestamp-driven: if the writer falls behind, missing frames are
  duplicated to keep file duration ≈ wall clock.
- `DEFAULT_RETENTION_HOURS` retention deletes expired segments + rows at
  startup and periodically.
- Crash recovery lives in `storage/index.py`: a segment row without `end_ts`
  is probed at next startup; unplayable files get `frames=0` and are skipped
  by lookups.

### 3.3 motion — `MotionDetector` + `MotionGate`
- `MotionDetector` downscales the frame to `DEFAULT_ANALYSIS_WIDTH`, keeps an
  EMA background (`DEFAULT_ALPHA`), thresholds pixel diffs
  (`DEFAULT_DIFF_THRESHOLD`), and returns a change fraction (score) plus the
  bounding boxes of blobs ≥ `DEFAULT_MIN_AREA` of the frame.
- `MotionGate` requires `DEFAULT_START_FRAMES` consecutive hits to open an
  episode and `DEFAULT_QUIET_SECONDS` of calm to close it. While open it emits
  a `MotionEvent` every `DEFAULT_EMIT_INTERVAL` (throttling what reaches YOLO,
  *not* what reaches disk).
- Main loop calls `update()` at most `DEFAULT_MOTION_FPS` times per second;
  the preview still renders every frame.

### 3.4 detection — `YOLODetector` + `DetectionStage`
- `detection/base.py` defines the `Detector` protocol (`detect(frame) ->
  List[Detection]`), the `create_detector()` factory, and generic drawing
  helpers. The stage depends only on this, so YOLO can be swapped.
- `detection/yolo.py` is the only Ultralytics-aware file:
  - Loads weights once (auto-download into `models/` for bare filenames).
  - `device` is normalized: `gpu`/`cuda`/`cuda:0`/`0` → `0` (Ultralytics
    rejects the string `"gpu"`).
  - **detect** boxes: `result.boxes.xyxy/conf/cls` → `Detection` objects.
  - **segment**: additionally copies `result.masks.xy[i]` polygons into
    `mask_pts` and computes `mask_area` (shoelace).
  - **semantic** (e.g. `yolo26m-sem.pt`): semantic models emit no boxes, so
    the per-class label map (`result.semantic_mask.data`, H×W uint8) is
    converted to one pseudo-`Detection` per present class: union bbox +
    pixel count as `mask_area`, pixel fraction as `confidence`/`pixel_ratio`.
  - `--log-yolo-raw` logs the raw Ultralytics result (task, orig shape, box
    tensors, mask count, `summary()`, semantic-mask shape).
- `DetectionStage` consumes the bus, runs inference, then:
  - stores one `detections` row per object,
  - writes an annotated `*_det.jpg` beside the plain snapshot,
  - publishes results to a thread-safe "latest" cell (TTL
    `DETECTION_LIVE_TTL = 3 s`) that the preview reads.

### 3.5 vlm — `QwenVLMDescriber` + `VLMStage`
- Runs *after* detection: `EventSink` publishes each event on a second
  `EventBus`, and `VLMStage` consumes that in its own thread (so the detector
  and the VLM see every event independently and can never block each other).
- `vlm/describer.py` is the only Hugging-Face-aware file:
  - Model id comes from `constants.DEFAULT_VLM_MODEL`
    (`Qwen/Qwen3-VL-2B-Instruct`); weights download to the HF cache on first
    use. `warm_up()` is called at startup so failures surface immediately.
  - Device is normalized like the YOLO device (`gpu` → `cuda:0` when
    available, else `cpu`). Loading tries fp16 on GPU first (skipped when
    free VRAM < ~4.7 GiB, which is always the case on a 4 GB card), then
    4-bit quantization via bitsandbytes (~1.4 GB VRAM — what makes the 2B
    model fit a 4 GB laptop GPU), then CPU fp16 (skipped when
    `MemAvailable` < 5 GB). Failed CUDA attempts release their dead
    allocations *after* the except block closes — while an exception is
    still being handled its traceback pins the partially-built model — and
    weights load with `device_map` + `low_cpu_mem_usage` so they stream
    onto the target device instead of spiking system RAM.
  - `describe(frame)`: BGR frame → RGB PIL image → Qwen chat template
    (image + `DEFAULT_VLM_PROMPT`) → `generate()` → decoded text.
- `VLMStage` logs each description (with elapsed time) via the standard
  logger. By default (`DEFAULT_VLM_ON_START_ONLY = True`, overridable via
  `--vlm-all-frames`) only the episode's first (`start`) frame is described;
  with `--vlm-all-frames` every frame-carrying event in the episode
  (`start` + `frame` kinds) is described, so in-episode scene changes are
  captured (note: at ~3 s/caption on 4-bit GPU this can lag behind 1 s
  emits; the VLM bus drops oldest events rather than blocking). `end`
  events carry no image and are never described. If the VLM fails, the
  stage logs a warning and continues — the rest of the pipeline is
  unaffected.
- CLI: `--vlm` to enable, `--vlm-model`, `--vlm-prompt`,
  `--vlm-max-new-tokens`, `--vlm-device`, `--vlm-all-frames`.
- **Feed publishing** (`feed/publisher.py`, off by default): set
  `DEFAULT_FEED_ENABLED` in `constants.py` to publish every VLM description to
  the core engine's BullMQ `feed` queue as one `IncomingFeedDto` (a one-element
  batch, matching the worker's `Job<FeedEvent[]>`). `frameDescription` is the
  VLM text; `metadata` carries the event id, motion scores, frame count, model
  name and VLM timings. The message id is `<camera>-<event>-<end-epoch-ms>`.
  `sourceLocation` / `sourceCompanyId` and the Redis host/port are also
  constants (`$REDIS_HOST` / `$REDIS_PORT` or localhost:6379 by default).
  Publishing is best-effort: a Redis failure is logged and the pipeline keeps
  running. BullMQ is not a plain list, so `LPUSH` will not reach the worker.

### 3.6 storage — `Index` + `EventSink`
- `Index` (SQLite, WAL, thread-safe via a lock):
  - `segments(id, camera_id, path, start_ts, end_ts, frames)`
  - `events(id, camera_id, start_ts, end_ts, peak_score, snapshots)`
  - `detections(id, event_id→events, camera_id, ts, class_name, confidence,
    x1, y1, x2, y2, snapshot_path)`
- `EventSink` assigns `event_id`, saves the JPEG snapshot, upserts the
  `events` row (start/frame/end of an episode all update the same row), and
  publishes the event on the bus.

### 3.7 core — `Detection`, `MotionEvent`, logging
- `Detection` dataclass: `class_name, confidence, x1, y1, x2, y2` plus
  `mask_pts` (instance polygon), `mask_area` (px²), `pixel_ratio` (semantic).
  `describe()` renders a human-readable line for logs.
- Logging: `configure_logging()` is called once in `cli.main()`; it attaches
  a console handler and a per-run file handler
  (`data/logs/vision-pipeline-<YYYYMMDDTHHMMSS>.log`). Every module uses
  `logging.getLogger(__name__)` — no `print()` anywhere. `--log-dir` /
  `--log-level` override defaults from `constants.py`; the noisy
  `ultralytics` logger is pinned to WARNING.

## 4. CLI surface

Groups: general (`--source` repeatable, one per camera; `--camera-id --data-dir --no-display`), recording
(`--no-record --record-fps --segment-seconds --retention-hours --container`),
motion (`--motion-fps --analysis-width --diff-threshold --min-area --alpha
--start-frames --quiet-seconds --emit-interval`), detection (`--detector
--model --conf --device --imgsz --classes --show-conf --log-yolo-raw`),
logging (`--log-dir --log-level`).

Every default is imported from `constants.py` — edit one line to retune.

Key detection defaults (current values in `constants.py`):

| Constant            | Value          | Meaning                                             |
|---------------------|----------------|-----------------------------------------------------|
| `DEFAULT_DETECTOR`  | `"none"`       | `none` = log events only, `yolo` = run YOLO         |
| `DEFAULT_YOLO_MODEL`| `yolo26m.pt`   | weights under `models/` (auto-download)             |
| `DEFAULT_CONF`      | `0.5`          | model confidence threshold (stored/logged)          |
| `DEFAULT_SHOW_CONF` | `0.1`          | display threshold — only boxes above this are drawn |
| `DEFAULT_DEVICE`    | `"gpu"`        | normalized to `0` internally                        |
| `DEFAULT_IMGSZ`     | `640`          | inference size                                      |
| `DEFAULT_VLM_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | HF captioner (off by default, `--vlm`) |
| `DEFAULT_VLM_PROMPT`| describe this image… | instruction sent with every VLM image          |

Two-threshold model: `--conf` gates what reaches the DB and logs;
`--show-conf` gates only what is drawn (preview + `*_det.jpg`), via
`filter_for_display()` in `detection/base.py`.

## 5. Concurrency model

| Thread            | Produces                        | Consumes                     |
|-------------------|---------------------------------|------------------------------|
| FrameSource       | newest-frame cell               | camera                       |
| SegmentRecorder   | segments table + video files    | frame cell                   |
| main (cli)        | MotionEvents → EventSink        | frame cell                   |
| DetectionStage    | detections rows, *_det.jpg      | EventBus (detection)         |
| VLMStage          | description log lines, feed messages | EventBus (vlm)          |
| next_stage_stub   | log lines                       | EventBus (when `--detector none`) |

Shared state: the frame cell (locked), the SQLite `Index` (locked), the
`EventBus` (queue), and the detection "latest" cell (locked, TTL'd). Frames
handed to consumers are treated as read-only; anything that draws copies
first (`annotate()`, `draw_preview()`).

**Multiple cameras:** `cli.main()` runs one complete `run_camera()` pipeline
per source. Sources come from repeated `--source` flags or the
`PHONE_CAMERA_RTSP` array in `constants.py`; multi-camera ids are `cam0`,
`cam1`, ... Each pipeline gets its own `FrameSource`, `SegmentRecorder`,
`MotionDetector`/`MotionGate`, two `EventBus`es, `EventSink`, `DetectionStage`
and `VLMStage`, so capture and motion analysis run in parallel. The SQLite
`Index`, one YOLO detector and one VLM describer are shared across cameras to
avoid multiplying GPU memory; the model wrappers serialise inference with a
lock, so GPU work is queued while capture/preprocessing stays parallel. Feed
messages are published to the same `feed` queue and carry each event's own
`camera_id`. The preview window is only enabled for a single camera.

## 6. Extending

- **New detector backend**: implement `detect(frame) -> List[Detection]`,
  register it in `create_detector()` (`detection/base.py`), add a choice to
  `--detector` in `cli.py`. Nothing else changes.
- **New downstream stage**: consume the `EventBus` like `DetectionStage`
  does; `MotionEvent` carries the full frame and snapshot path.
- **Tuning**: everything is a constant in `constants.py`.
- **Model swap**: `--model yolo26m-seg.pt` (instance segmentation) or
  `yolo26m-sem.pt` (semantic); the wrapper adapts by task automatically.
