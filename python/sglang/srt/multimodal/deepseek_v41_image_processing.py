"""Image preprocessing.

An image becomes a `n_vit_h x n_vit_w` patch grid for the ViT and a `n_llm_h x n_llm_w` token grid
after the 3x3 aligner downsample, which the LLM sees as

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every one of those positions carries `image_token_id` in `input_ids`; only the token type tells them
apart. The IMAGE slots are filled with aligner rows in reading order.
"""

import importlib.util
import logging
import math
from functools import lru_cache, partial

import numpy as np
import torch
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_mm
from sglang.srt.rust_extensions import load_rust_extension
from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)

IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


GPU_PLAN_KEY = "dsv41_gpu_plan"
# nvJPEG with libjpeg's interpolated chroma upsampling, the closest to PIL.
GPU_IMAGE_DECODE = "nvjpeg_fancy"


@lru_cache(maxsize=1)
def _gpu_jpeg_decoder_available() -> bool:
    try:
        return importlib.util.find_spec("nvidia.nvimgcodec") is not None
    except ModuleNotFoundError:
        return False


def gpu_preprocessing_mode() -> str:
    """``gpu``: every image resizes on the GPU, bit for bit as the CPU path does;
    ``cpu``: none do. Colocated serving and EPD encoders share it."""
    if get_mm().image_processor_backend == "pil" or not is_cuda():
        return "cpu"
    if envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.is_set():
        return "gpu" if envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get() else "cpu"
    if get_exec().deterministic.enable_deterministic_inference:
        return "cpu"
    return "gpu"


def gpu_image_decode_mode(mode: str):
    """How ``load_image`` decodes: JPEGs with nvJPEG in ``gpu`` mode when
    nvImageCodec is installed (within one level of PIL), otherwise PIL."""
    if mode != "gpu":
        return False
    if not _gpu_jpeg_decoder_available():
        logger.info("nvImageCodec is not installed; V4.1 decodes JPEGs with PIL")
        return False
    return GPU_IMAGE_DECODE


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int):
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio
    )


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    """Largest aspect-preserving pixel size whose token grid still fits in max_n_token."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(
        math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height
    )
    return math.floor(height * beta / patch_size) * patch_size, math.floor(
        width * beta / patch_size
    ) * patch_size


def safe_resize(
    height, width, best_height, best_width, patch_size, downsample_ratio, max_n_token
):
    """Shrink the pixel size until the image costs at most max_n_token LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(
            height, width, patch_size, downsample_ratio, max_n_token
        )
        n_llm_h, n_llm_w = llm_grid(
            best_height, best_width, patch_size, downsample_ratio
        )
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, args):
    """Resize plan for an image of the given original size; a pure function of its arguments."""
    p = args.vision_patch_size
    if (
        args.vision_max_wh_ratio is not None
        and width > height * args.vision_max_wh_ratio
    ):
        width = height * args.vision_max_wh_ratio
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(
        height,
        width,
        best_height,
        best_width,
        p,
        args.vision_downsample_ratio,
        args.vision_max_n_token,
    )


def to_rgb(image: Image.Image) -> Image.Image:
    """The same RGB conversion for every preprocessing backend."""
    return image.convert("RGB")


def patchify_image(image, args):
    p = args.vision_patch_size
    image = to_rgb(image)
    plan, n_llm_h, n_llm_w = _plan_image_resize(image.width, image.height, args)
    best_height, best_width = plan["height"], plan["width"]
    n_vit_h, n_vit_w = best_height // p, best_width // p
    resized = image.resize(
        (plan["resize_w"], plan["resize_h"]), resample=Image.Resampling.BICUBIC
    )
    if resized.size == (best_width, best_height):
        image = resized
    else:
        image = Image.new("RGB", (best_width, best_height), (127, 127, 127))
        image.paste(resized, (plan["left"], plan["top"]))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        x.reshape(3, n_vit_h, p, n_vit_w, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, p, p)
    )
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def _plan_image_resize(image_width, image_height, args):
    lh, lw, height, width = plan_image_grid(image_width, image_height, args)
    stretch = (
        args.vision_max_wh_ratio is not None
        and image_width >= args.vision_max_wh_ratio * image_height
    )
    resize_h, resize_w = height, width
    if not stretch:
        if image_width / image_height > width / height:
            resize_h = max(1, round(image_height / image_width * width))
        elif image_width / image_height < width / height:
            resize_w = max(1, round(image_width / image_height * height))
    plan = {
        "height": height,
        "width": width,
        "resize_h": resize_h,
        "resize_w": resize_w,
        "top": round((height - resize_h) / 2),
        "left": round((width - resize_w) / 2),
        "patch_size": args.vision_patch_size,
    }
    return plan, lh, lw


def prepare_image(image, args):
    image = to_rgb(image)
    plan, lh, lw = _plan_image_resize(image.width, image.height, args)
    return np.array(image, dtype=np.uint8), plan, lh, lw


def patchify_image_rust(image, args, *, resize_patchify):
    pixels, plan, lh, lw = prepare_image(image, args)
    bits = resize_patchify(
        pixels,
        (plan["height"], plan["width"]),
        (plan["resize_h"], plan["resize_w"]),
        (plan["top"], plan["left"]),
        plan["patch_size"],
    )
    p = plan["patch_size"]
    h, w = plan["height"] // p, plan["width"] // p
    patches = torch.from_numpy(bits).view(torch.bfloat16).view(h * w, 3, p, p)
    return patches, h, w, lh, lw


def select_cpu_patchify(backend: str):
    """(name, function) of the CPU patchify an image processor backend runs:
    Rust for ``auto`` when the extension loads, else PIL."""
    if backend != "auto":
        return "cpu", patchify_image
    try:
        extension = load_rust_extension("sglang.srt.rust_extensions._multimodal")
        resize_patchify = extension.dsv41.resize_patchify
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        logger.warning("V4.1 Rust image processor unavailable; using PIL: %s", error)
        return "cpu", patchify_image
    return "rust", partial(patchify_image_rust, resize_patchify=resize_patchify)


def prepare_image_gpu(image, args):
    """CHW uint8 RGB pixels and the resize plan ``materialize_image_gpu`` applies.

    ``image`` is a PIL image or a CHW uint8 RGB tensor from the GPU JPEG decoder
    (``GPU_IMAGE_DECODE``); a tensor stays on its device.
    """
    if isinstance(image, torch.Tensor):
        plan, lh, lw = _plan_image_resize(image.shape[-1], image.shape[-2], args)
        return image, plan, lh, lw
    pixels, plan, lh, lw = prepare_image(image, args)
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous(), plan, lh, lw


@lru_cache(maxsize=1)
def _normalize_table() -> torch.Tensor:
    # The CPU path's float32 ops per pixel value; CUDA divides by a scalar
    # through its reciprocal, which can land one BF16 step away.
    table = ((torch.arange(256, dtype=torch.float32) / 255 - 0.5) / 0.5).to(
        torch.bfloat16
    )
    return table.pin_memory() if torch.cuda.is_available() else table


def _resize_like_pil(pixels: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """CHW uint8 to HWC uint8, resized as Pillow's bicubic does, bit for bit."""
    hwc = pixels.permute(1, 2, 0)
    if pixels.is_cuda:
        from sglang.kernels.ops.mm.process import resize_rgb

        return resize_rgb(hwc, height, width, filter="bicubic", reference="pillow")
    image = Image.fromarray(hwc.contiguous().numpy())
    image = image.resize((width, height), resample=Image.Resampling.BICUBIC)
    return torch.from_numpy(np.array(image))


def materialize_image_gpu(pixels: torch.Tensor, plan: dict) -> torch.Tensor:
    """Resize, pad, normalize and patchify on the input tensor's device, bit for
    bit as ``patchify_image`` does on the CPU."""
    height, width = plan["height"], plan["width"]
    resize_h, resize_w = plan["resize_h"], plan["resize_w"]
    resized = _resize_like_pil(pixels, resize_h, resize_w)
    if (resize_h, resize_w) == (height, width):
        canvas = resized
    else:
        canvas = torch.full(
            (height, width, 3), 127, dtype=torch.uint8, device=pixels.device
        )
        top, left = plan["top"], plan["left"]
        canvas[top : top + resize_h, left : left + resize_w] = resized
    table = _normalize_table().to(pixels.device, non_blocking=True)
    x = table[canvas.permute(2, 0, 1).long()]
    p = plan["patch_size"]
    h, w = height // p, width // p
    return x.reshape(3, h, p, w, p).permute(1, 3, 0, 2, 4).reshape(h * w, 3, p, p)
