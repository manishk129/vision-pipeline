"""Qwen3-VL wrapper — the only Hugging-Face-specific file in the VLM layer.

Loads ``Qwen/Qwen3-VL-2B-Instruct`` (or whatever ``constants.DEFAULT_VLM_MODEL``
names) once, then turns BGR frames into short text descriptions. Weights are
downloaded to the Hugging Face cache on first use.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

from ..constants import (
    DEFAULT_VLM_DEVICE,
    DEFAULT_VLM_FRAME_MAX_SIDE,
    DEFAULT_VLM_MAX_NEW_TOKENS,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_PROMPT,
)

logger = logging.getLogger(__name__)


def _normalize_device(device) -> str:
    """Accept gpu / cuda / cuda:0 / 0 / cpu like the YOLO wrapper does."""
    text = str(device).strip().lower()
    if text in ("gpu", "cuda", "cuda:0", "0"):
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return text


class QwenVLMDescriber:
    """Wraps a Hugging Face image-text model behind ``describe(frame) -> str``."""

    def __init__(
        self,
        model: str = DEFAULT_VLM_MODEL,
        prompt: str = DEFAULT_VLM_PROMPT,
        device: str = DEFAULT_VLM_DEVICE,
        max_new_tokens: int = DEFAULT_VLM_MAX_NEW_TOKENS,
    ):
        self.model_name = model
        self.prompt = prompt
        self.device = _normalize_device(device)
        self.max_new_tokens = max_new_tokens
        self._processor = None
        self._model = None
        self._lock = threading.Lock()  # one shared model across camera threads
        self._load_error: Optional[str] = None

    # --- lazy loading --------------------------------------------------------
    def _load_attempts(self):
        """Load strategies, tried in order: fp16 GPU -> 4-bit GPU -> CPU.

        The 4-bit fallback needs bitsandbytes and keeps a 2B model within
        ~1.8 GB VRAM, which is what lets it run on a 4 GB laptop GPU.
        """
        import torch

        attempts = []
        if self.device.startswith("cuda"):
            attempts.append(("cuda fp16", {"dtype": torch.float16}))
            try:
                from transformers import BitsAndBytesConfig

                attempts.append((
                    "cuda 4-bit (bitsandbytes)",
                    {"dtype": torch.float16,
                     "quantization_config": BitsAndBytesConfig(load_in_4bit=True)},
                ))
            except ImportError:
                pass  # bitsandbytes not installed; skip the quantized attempt
        attempts.append(("cpu fp16", {"dtype": torch.float16}))
        return attempts

    def _free_device_memory(self) -> None:
        """Release dead allocations so the next load attempt has a clean slate.

        A failed CUDA load leaves its tensors cached by PyTorch's allocator;
        without this the 4-bit fallback can OOM even though the card is
        effectively empty. Callers must NOT keep the raised exception object
        alive: its traceback references the partially-built model inside
        ``from_pretrained``, which keeps gigabytes of VRAM pinned. Must also
        be called OUTSIDE any ``except`` block — a still-handled exception
        pins its own traceback.
        """
        try:
            import gc

            import torch

            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _ram_available_gb() -> float:
        """Best-effort MemAvailable in GB (Linux); a large guess elsewhere."""
        try:
            with open("/proc/meminfo") as meminfo:
                for line in meminfo:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / (1024 * 1024)
        except OSError:
            pass
        return 16.0

    @staticmethod
    def _vram_free_gb() -> float:
        """Free VRAM in GiB (0.0 if CUDA is unavailable)."""
        try:
            import torch

            if torch.cuda.is_available():
                return torch.cuda.mem_get_info()[0] / (1024 ** 3)
        except Exception:
            pass
        return 0.0

    def _load(self):
        if self._load_error:
            raise RuntimeError(self._load_error)
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError as exc:
                self._load_error = (
                    "transformers/torch are required for the VLM stage. "
                    "Install them with: uv add transformers accelerate"
                )
                raise RuntimeError(self._load_error) from exc

            logger.info(
                "loading VLM model=%s device=%s (fp16 -> 4-bit -> cpu fallback chain)",
                self.model_name, self.device,
            )
            self._processor = AutoProcessor.from_pretrained(self.model_name)

            last_error = "no load attempt succeeded"
            free_vram_gb = self._vram_free_gb()
            for label, kwargs in self._load_attempts():
                # The CPU fallback needs the full fp16 weights in RAM (~4.4 GB
                # for the 2B); skip it rather than get OOM-killed.
                if label.startswith("cpu") and self._ram_available_gb() < 5.0:
                    logger.warning(
                        "VLM load via %s skipped: only %.1f GB RAM available (~5 GB needed)",
                        label, self._ram_available_gb(),
                    )
                    continue
                # The fp16 copy of a 2B model needs ~4.4 GB VRAM; skip it when
                # the card obviously can't hold it, instead of churning OOM.
                if label == "cuda fp16" and free_vram_gb < 4.7:
                    logger.warning(
                        "VLM load via cuda fp16 skipped: only %.1f GiB VRAM free (~4.7 GiB needed); trying 4-bit",
                        free_vram_gb,
                    )
                    continue
                failed = False
                try:
                    # device_map loads straight onto the target device instead of
                    # holding a full copy in system RAM first (matters on small
                    # machines: OOM-killer territory otherwise).
                    self._model = AutoModelForImageTextToText.from_pretrained(
                        self.model_name, device_map={"": 0} if label.startswith("cuda") else {"": "cpu"},
                        low_cpu_mem_usage=True,
                        **kwargs,
                    )
                    self._model.eval()
                    logger.info("VLM model %s ready (%s on %s)",
                                self.model_name, label, self.device)
                    break
                except Exception as exc:
                    # keep the MESSAGE only: holding `exc` would pin the
                    # partially-built model through its traceback
                    last_error = f"{label}: {type(exc).__name__}: {exc}"
                    logger.warning("VLM load via %s failed: %s", label, exc)
                    failed = True
                if failed:
                    # outside the except block: while the exception is still
                    # "being handled", its traceback pins the partial model
                    self._free_device_memory()
            else:
                self._load_error = f"all VLM load attempts failed; last error: {last_error}"
                raise RuntimeError(self._load_error)
        return self._processor, self._model

    def warm_up(self) -> None:
        """Load weights eagerly so failures surface at startup, not per event."""
        with self._lock:
            self._load()

    # --- inference -----------------------------------------------------------
    def describe(self, frames) -> str:
        """Return a text description of one BGR frame or a sequence of BGR frames.

        The model instance is shared by all camera threads, so inference is
        serialised; capture and preprocessing still run in parallel.
        """
        with self._lock:
            return self._describe(frames)

    @staticmethod
    def _to_pil(frame):
        """BGR numpy frame -> RGB PIL image, downscaled to a VLM-safe size.

        Camera frames are full resolution (1080p+). Resizing them here keeps
        the video processor from holding several full-size copies in system
        RAM, which is what got the process OOM-killed on a small machine.
        """
        import cv2
        from PIL import Image

        if not hasattr(frame, "shape"):
            return frame
        height, width = frame.shape[:2]
        longest = max(height, width)
        if longest > DEFAULT_VLM_FRAME_MAX_SIDE:
            scale = DEFAULT_VLM_FRAME_MAX_SIDE / longest
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def _describe(self, frames) -> str:
        import torch

        processor, model = self._load()

        if isinstance(frames, (list, tuple)):
            frame_list = list(frames)
        else:
            frame_list = [frames]

        if not frame_list:
            return ""

        pil_frames = [self._to_pil(f) for f in frame_list]

        if len(pil_frames) == 1:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_frames[0]},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]
            text_input = processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text_input], images=[pil_frames[0]], return_tensors="pt"
            ).to(model.device)
        else:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": pil_frames},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]
            text_input = processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text_input], videos=[pil_frames], return_tensors="pt",
                cap_pixels_per_frame=True, do_sample_frames=False,
            ).to(model.device)

        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        trimmed = generated[:, inputs.input_ids.shape[-1]:]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
