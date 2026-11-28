# vision-pipeline

Camera → record everything → motion gate → YOLO / VLM.

```bash
uv sync
uv run vision-pipeline --help
uv run vision-pipeline --source 0
uv run vision-pipeline --source rtsp://user:pw@ip/stream
uv run vision-pipeline --source clip.mp4 --no-display

# object detection (latest YOLO26, all 80 COCO classes by default)
uv run vision-pipeline --detector yolo --model models/yolo26n.pt
uv run vision-pipeline --detector yolo --model yolo26n.pt --classes person,car,truck --conf 0.5

# or via module form
uv run python -m vision_pipeline --help
```

* `data/` — runtime: `index.db`, `recordings/<camera>/<date>/`, `events/<camera>/<date>/` (plus `*_det.jpg` annotated snapshots).
* `models/` — runtime: downloaded YOLO weights (e.g. `models/yolo26n.pt`).
