"""VLM layer: caption / describe frames with a Hugging Face vision-language model.

Runs *after* the detection stage: ``vlm/stage.py`` consumes motion events on
its own bus and sends frames (BGR ndarrays) as video to a describer that implements
``describe(frames) -> str``.

The default model is Qwen/Qwen3-VL-2B-Instruct (see ``constants.py``); the
wrapper below is written against the Qwen chat-template input format but only
uses the generic ``AutoProcessor`` / ``AutoModelForImageTextToText`` classes,
so other HF image-text models can be dropped in by changing the constant.
"""
