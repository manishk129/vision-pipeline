# vision-pipeline

Camera → record everything → motion gate → YOLO / VLM.

```bash
uv sync
uv run vision-pipeline --help
uv run vision-pipeline --source 0
uv run vision-pipeline --source rtsp://user:pw@ip/stream
uv run vision-pipeline --source clip.mp4 --no-display

# multiple cameras: repeat --source, or edit PHONE_CAMERA_RTSP in
# src/vision_pipeline/constants.py. Camera ids are cam0, cam1, ...
uv run vision-pipeline --source rtsp://user:pw@ip/cam0 --source rtsp://user:pw@ip/cam1 --vlm

# object detection (latest YOLO26, all 80 COCO classes by default)
uv run vision-pipeline --detector yolo --model models/yolo26n.pt
uv run vision-pipeline --detector yolo --model yolo26n.pt --classes person,car,truck --conf 0.5

# publish each VLM description to the core engine's BullMQ 'feed' queue
# (set DEFAULT_FEED_ENABLED and the other feed values in src/vision_pipeline/constants.py)
uv run vision-pipeline --vlm

# or via module form
uv run python -m vision_pipeline --help
```

* `data/` — runtime: `index.db`, `recordings/<camera>/<date>/`, `events/<camera>/<date>/` (plus `*_det.jpg` annotated snapshots).
* `models/` — runtime: downloaded YOLO weights (e.g. `models/yolo26n.pt`).
