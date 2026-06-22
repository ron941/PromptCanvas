"""Lazy Diffusers inference plus an explicitly labeled lightweight demo backend."""

from __future__ import annotations

import hashlib
import math
import threading
import textwrap
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


DEFAULT_MODEL = "stabilityai/sd-turbo"
NEGATIVE_PROMPT = "blurry, low quality, distorted, deformed, text, watermark, logo"


@dataclass(frozen=True)
class GenerationResult:
    image: Image.Image
    backend: str
    seed: int
    note: str


_PIPELINES: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()


def _load_pipeline(model_id: str, device: str):
    import torch
    from diffusers import AutoPipelineForText2Image

    key = (model_id, device)
    if key in _PIPELINES:
        return _PIPELINES[key]
    with _LOCK:
        if key in _PIPELINES:
            return _PIPELINES[key]
        dtype = torch.float16 if device == "cuda" else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant="fp16" if device == "cuda" else None,
            use_safetensors=True,
        )
        pipe = pipe.to(device)
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        _PIPELINES[key] = pipe
        return pipe


def generate_diffusion(
    prompt: str,
    model_id: str = DEFAULT_MODEL,
    seed: int = 42,
    steps: int = 2,
    width: int = 512,
    height: int = 512,
    negative_prompt: str = NEGATIVE_PROMPT,
) -> GenerationResult:
    import torch

    if not prompt.strip():
        raise ValueError("Enhance or enter a prompt before generating.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = _load_pipeline(model_id.strip() or DEFAULT_MODEL, device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    turbo = "turbo" in (model_id or DEFAULT_MODEL).lower()
    kwargs = {
        "prompt": prompt,
        "num_inference_steps": int(steps),
        "guidance_scale": 0.0 if turbo else 7.5,
        "width": int(width),
        "height": int(height),
        "generator": generator,
    }
    if not turbo:
        kwargs["negative_prompt"] = negative_prompt
    image = pipe(**kwargs).images[0]
    return GenerationResult(image, f"Diffusers · {model_id} · {device}", int(seed), "Real diffusion inference completed.")


def generate_demo(prompt: str, seed: int = 42, width: int = 512, height: int = 512) -> GenerationResult:
    """Generate a deterministic visual card so the UI remains testable without model weights."""
    if not prompt.strip():
        raise ValueError("Enhance or enter a prompt before generating.")
    digest = hashlib.sha256(f"{prompt}|{seed}".encode()).digest()
    colors = [tuple(digest[i : i + 3]) for i in (0, 3, 6)]
    y, x = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, 3), dtype=np.float32)
    for idx, color in enumerate(colors):
        cx, cy = digest[9 + idx] / 255 * width, digest[12 + idx] / 255 * height
        distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        weight = np.exp(-distance / (width * (0.25 + idx * 0.08)))[:, :, None]
        arr += weight * np.array(color)
    arr /= np.maximum(arr.max(axis=(0, 1), keepdims=True), 1)
    image = Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)).filter(ImageFilter.GaussianBlur(12))
    image = ImageEnhance.Contrast(image).enhance(1.15)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((28, height - 158, width - 28, height - 28), radius=20, fill=(7, 10, 20, 180))
    wrapped = textwrap.wrap(prompt, width=max(24, math.floor(width / 10)))[:4]
    draw.text((48, height - 138), "DEMO PREVIEW · NOT DIFFUSION", fill=(255, 210, 100, 255))
    draw.multiline_text((48, height - 110), "\n".join(wrapped), fill="white", spacing=5)
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    return GenerationResult(image, "Demo preview", int(seed), "UI fallback only; no diffusion model was run.")


def clear_model_cache() -> str:
    """Release cached pipelines and CUDA memory."""
    _PIPELINES.clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return "Model cache cleared."
