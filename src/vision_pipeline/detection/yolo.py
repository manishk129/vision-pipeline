"""Ultralytics YOLO wrapper — the only YOLO-specific file.

Default weights are the latest Ultralytics YOLO26 nano detector
(YOLO26, released Jan 2026), which detects all 80 COCO classes
(person, bicycle, car, ..., toothbrush). Weights are auto-downloaded
into ``models/`` on first use.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Union

from ..constants import (
    DEFAULT_CONF,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_LOG_YOLO_RAW,
    DEFAULT_MODEL,
    DEFAULT_VERBOSE,
    MODELS_DIR,
)
from ..core.types import COCO_CLASSES, Detection, MaskPoly
from .base import annotate, save_annotated

logger = logging.getLogger(__name__)


class YOLODetector:
    """Wraps ultralytics YOLO. Loads weights once, then per-frame inference."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        conf: float = DEFAULT_CONF,
        classes: Optional[List[Union[int, str]]] = None,
        device: str = DEFAULT_DEVICE,
        imgsz: int = DEFAULT_IMGSZ,
        verbose: bool = DEFAULT_VERBOSE,
        log_yolo_raw: bool = DEFAULT_LOG_YOLO_RAW,
    ):
        self.model_path = self._resolve_model_path(model)
        self.conf = conf
        self.classes = classes
        self.device = self._normalize_device(device)
        self.imgsz = imgsz
        self.verbose = verbose
        self.log_yolo_raw = log_yolo_raw
        self._model = None
        self.last_summary: list = []

    @staticmethod
    def _normalize_device(device):
        """Map friendly names to what Ultralytics accepts.

        Ultralytics rejects ``device="gpu"``; it wants ``0`` / ``"cuda"`` /
        ``"cpu"``. This helper accepts ``"gpu"``, ``"cuda"``, ``"cuda:0"``,
        integers and digit strings, without requiring torch at import time.
        """
        if device is None:
            return "cpu"
        if isinstance(device, int):
            # assume CUDA index
            return device if device >= 0 else "cpu"
        s = str(device).strip()
        low = s.lower()
        if low in ("gpu", "cuda", "cuda:0", "0", "gpucuda"):
            return 0
        if low in ("cpu",):
            return "cpu"
        if low.startswith("cuda:"):
            tail = low.split(":", 1)[1]
            return int(tail) if tail.isdigit() else 0
        if low.isdigit():
            return int(low)
        # let anything else (e.g. "0,1" multi-GPU) pass through
        return device

    @staticmethod
    def _resolve_model_path(model: str) -> str:
        """Accept ``yolo26n.pt`` (download to models/) or an explicit path."""
        if os.path.isabs(model) or os.path.sep in model:
            return model
        # Bare filename: keep weights in models/ instead of cwd
        return os.path.join(MODELS_DIR, model)

    def ensure_weights(self) -> str:
        """Trigger the auto-download if the file is missing; return its path."""
        self._load()
        return self.model_path

    @property
    def task(self) -> Optional[str]:
        """Ultralytics task for the loaded model: detect / segment / semantic / ..."""
        if self._model is None:
            return None
        return getattr(self._model, "task", None)

    @property
    def class_names(self) -> List[str]:
        """COCO class names this detector can emit, in model order."""
        if self._model is not None and getattr(self._model, "names", None):
            return [self._model.names[i] for i in sorted(self._model.names)]
        return list(COCO_CLASSES)

    def _resolve_classes(self, names_by_id: dict) -> Optional[List[int]]:
        """Accept class ids (ints) or names (``"person"``) and return ids."""
        if not self.classes:
            return None
        out: List[int] = []
        reverse = {v: k for k, v in names_by_id.items()} if names_by_id else {n: i for i, n in enumerate(COCO_CLASSES)}
        for c in self.classes:
            if isinstance(c, int):
                out.append(c)
            else:
                key = str(c).strip()
                if key.isdigit():
                    out.append(int(key))
                elif key in reverse:
                    out.append(int(reverse[key]))
                else:
                    raise ValueError(f"Unknown class name {c!r}: use one of {', '.join(COCO_CLASSES)}")
        return out or None

    def _load(self):
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "ultralytics is required for the YOLO stage. "
                    "Install it with: pip install ultralytics (or uv sync)"
                ) from exc
            os.makedirs(os.path.dirname(os.path.abspath(self.model_path)), exist_ok=True)
            self._model = YOLO(self.model_path)
            logger.info(
                "loaded YOLO model=%s task=%s device=%r imgsz=%s conf=%s classes=%s",
                self.model_path, self.task, self.device, self.imgsz, self.conf, self.classes,
            )
        return self._model

    def _log_raw_result(self, yolo_result, names_by_id: dict, task_name: str | None) -> None:
        """Log the raw Ultralytics response (DEBUG/INFO when log_yolo_raw)."""
        if not self.log_yolo_raw:
            return
        try:
            n_boxes = 0 if yolo_result.boxes is None else len(yolo_result.boxes)
            n_masks = 0
            if getattr(yolo_result, "masks", None) is not None and getattr(yolo_result.masks, "xy", None):
                n_masks = len(yolo_result.masks.xy)
            summary = None
            try:
                summary = yolo_result.summary()
            except Exception:
                summary = None
            speed_ms = None
            try:
                speed_ms = yolo_result.speed
            except Exception:
                speed_ms = None
            semantic_note = ""
            if getattr(yolo_result, "semantic_mask", None) is not None:
                try:
                    semantic_shape = tuple(getattr(yolo_result.semantic_mask, "data", yolo_result.semantic_mask).shape)
                except Exception:
                    semantic_shape = None
                semantic_note = f" semantic_mask_shape={semantic_shape}"
            boxes_text = ""
            if yolo_result.boxes is not None and n_boxes:
                try:
                    boxes_text = (
                        f" xyxy={yolo_result.boxes.xyxy.tolist()}"
                        f" conf={yolo_result.boxes.conf.tolist()}"
                        f" cls={yolo_result.boxes.cls.tolist()}"
                    )
                except Exception:
                    boxes_text = ""
            logger.debug(
                "YOLO raw task=%s orig_shape=%s n_boxes=%s n_masks=%s speed_ms=%s summary=%s%s%s",
                task_name, getattr(yolo_result, "orig_shape", None), n_boxes, n_masks,
                speed_ms, summary, semantic_note, boxes_text,
            )
        except Exception as exc:
            logger.debug("failed to log raw YOLO result: %s", exc)

    def detect(self, frame) -> List[Detection]:
        """Run inference on one BGR frame, return detections above ``conf``.

        - ``detect`` / ``segment`` models: one Detection per box, with the
          instance-mask polygon attached when the model provides it.
          With ``classes=None`` (the default) all 80 COCO classes apply.
        - ``semantic`` models (e.g. ``yolo26n-sem.pt``, 19 ADE20K classes):
          the model has NO boxes — it returns a per-pixel label map.
          We convert it to one pseudo-Detection per present class
          (union bbox + pixel count), so the rest of the pipeline
          (logging, preview, DB) works unchanged.
        """
        yolo_model = self._load()
        names_by_id = getattr(yolo_model, "names", None) or {i: n for i, n in enumerate(COCO_CLASSES)}
        class_ids = self._resolve_classes(names_by_id)
        yolo_results = yolo_model.predict(
            frame,
            conf=self.conf,
            classes=class_ids,
            device=self.device,
            imgsz=self.imgsz,
            verbose=self.verbose,
        )
        detection_list: List[Detection] = []
        for yolo_result in yolo_results:
            names_map = yolo_result.names or {}
            task_name = getattr(yolo_model, "task", None) or getattr(yolo_result, "task", None)
            self._log_raw_result(yolo_result, names_map, task_name)

            # --- semantic segmentation: yolo_result.semantic_mask, no boxes ---
            if task_name == "semantic" or (yolo_result.boxes is None and getattr(yolo_result, "semantic_mask", None) is not None):
                detection_list.extend(self._semantic_to_detections(yolo_result, names_map))
                continue

            # --- detection / instance segmentation ---
            if yolo_result.boxes is None:
                continue
            masks_polygons = []
            if getattr(yolo_result, "masks", None) is not None and getattr(yolo_result.masks, "xy", None):
                masks_polygons = yolo_result.masks.xy  # list of Nx2 polygons, one per box
            for box_index, (xyxy_box, confidence_score, class_id) in enumerate(
                zip(yolo_result.boxes.xyxy.tolist(), yolo_result.boxes.conf.tolist(), yolo_result.boxes.cls.tolist())
            ):
                x1, y1, x2, y2 = (int(box_coord) for box_coord in xyxy_box)
                mask_points: Optional[MaskPoly] = None
                mask_area_value = 0.0
                if box_index < len(masks_polygons):
                    mask_polygon = masks_polygons[box_index]
                    if len(mask_polygon):
                        mask_points = tuple((int(point_x), int(point_y)) for point_x, point_y in mask_polygon)
                        # polygon area via shoelace (no cv2 dependency needed here)
                        mask_area_value = float(abs(
                            sum(mask_points[k][0] * mask_points[(k + 1) % len(mask_points)][1]
                                - mask_points[(k + 1) % len(mask_points)][0] * mask_points[k][1]
                                for k in range(len(mask_points))) / 2.0))
                detection_list.append(Detection(names_map.get(int(class_id), str(int(class_id))),
                                     float(confidence_score), x1, y1, x2, y2,
                                     mask_pts=mask_points, mask_area=mask_area_value))
        # keep the last YOLO summary on the instance for richer logs
        try:
            self.last_summary = yolo_results[0].summary() if yolo_results else []
        except Exception:
            self.last_summary = []
        return detection_list

    def _semantic_to_detections(self, yolo_result, names_map: dict) -> List[Detection]:
        """Convert a semantic label map to one Detection per present class."""
        try:
            import numpy as np
        except Exception:
            return []
        semantic_mask_obj = getattr(yolo_result, "semantic_mask", None)
        if semantic_mask_obj is None:
            return []
        label_tensor = getattr(semantic_mask_obj, "data", semantic_mask_obj)
        try:
            label_map = label_tensor.detach().cpu().numpy() if hasattr(label_tensor, "detach") else np.asarray(label_tensor)
        except Exception:
            return []
        if label_map.ndim != 2:
            return []
        summary_entries = []
        try:
            summary_entries = yolo_result.summary() or []
        except Exception:
            summary_entries = []
        semantic_detections: List[Detection] = []
        for summary_entry in summary_entries:
            class_id = int(summary_entry.get("class", -1))
            class_name = summary_entry.get("name") or names_map.get(class_id) or str(class_id)
            pixel_ratio_value = float(summary_entry.get("pixel_ratio", 0.0))
            pixel_rows, pixel_columns = np.where(label_map == class_id)
            if not len(pixel_columns):
                continue
            x1 = int(pixel_columns.min())
            x2 = int(pixel_columns.max())
            y1 = int(pixel_rows.min())
            y2 = int(pixel_rows.max())
            semantic_detections.append(Detection(class_name, float(pixel_ratio_value), x1, y1, x2, y2,
                                  mask_pts=None, mask_area=float(len(pixel_columns)),
                                  pixel_ratio=pixel_ratio_value))
        return semantic_detections

    # Re-export generic drawing helpers so existing YOLO-stage call sites keep working.
    annotate = staticmethod(annotate)
    save_annotated = staticmethod(save_annotated)
