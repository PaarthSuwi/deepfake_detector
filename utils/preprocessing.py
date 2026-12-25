"""Image loading and preprocessing utilities for the MobileNetV2 deepfake model."""

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_TARGET_SIZE: Tuple[int, int] = (224, 224)
SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})

PathLike = Union[str, Path]


def _validate_target_size(target_size: Tuple[int, int]) -> Tuple[int, int]:
    if (
        not isinstance(target_size, (tuple, list))
        or len(target_size) != 2
        or any(not isinstance(dim, int) or dim <= 0 for dim in target_size)
    ):
        raise ValueError(f"target_size must be a tuple of two positive integers, got {target_size!r}")
    return int(target_size[0]), int(target_size[1])


def normalize_pil_to_rgb(image: Image.Image) -> Image.Image:
    """Normalize EXIF orientation, 16-bit depth, and alpha transparency into an 8-bit RGB image."""
    transposed = ImageOps.exif_transpose(image)

    # Scale 16-bit/32-bit integer grayscale channels cleanly to 8-bit instead of clamping >255.
    if transposed.mode in {"I;16", "I;16L", "I;16B", "I"}:
        arr = np.asarray(transposed, dtype=np.float32)
        if transposed.mode.startswith("I;16"):
            arr = np.clip(arr / 257.0, 0.0, 255.0)
        else:
            max_val = float(np.max(arr)) if arr.size else 0.0
            if max_val > 255.0:
                arr = np.clip((arr / max_val) * 255.0, 0.0, 255.0)
            else:
                arr = np.clip(arr, 0.0, 255.0)
        return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")

    # Composite alpha-bearing or palette-transparent images onto white so hidden RGB behind alpha=0 does not leak.
    if transposed.mode in {"RGBA", "LA", "PA"} or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")

    return transposed.convert("RGB")


def preprocess_pil_image(
    image: Image.Image,
    target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """Convert a PIL image to a batched float32 tensor normalized to [-1.0, 1.0].

    Matches the MobileNetV2 / Teachable Machine input contract:
    RGB channel order, 224x224 bilinear resize, and ``(pixel / 127.5) - 1.0`` scaling.
    """
    width, height = _validate_target_size(target_size)
    rgb_image = normalize_pil_to_rgb(image)
    resized = rgb_image.resize((width, height), Image.Resampling.BILINEAR)

    array = np.asarray(resized, dtype=np.float32)
    normalized = (array / 127.5) - 1.0
    return np.expand_dims(normalized, axis=0)


def load_and_preprocess_image(
    image_path: PathLike,
    target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """Load an image from disk and preprocess it for model inference.

    Args:
        image_path: Path to an image file.
        target_size: Spatial dimensions ``(width, height)`` expected by the model.

    Returns:
        ``np.ndarray`` of shape ``(1, height, width, 3)`` and dtype ``float32`` in ``[-1.0, 1.0]``.

    Raises:
        FileNotFoundError: If ``image_path`` does not exist.
        ValueError: If ``image_path`` is not a file or cannot be decoded as an image.
    """
    if image_path is None or str(image_path).strip() == "":
        raise ValueError("image_path must be a non-empty path.")

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Image path is not a file: {path}")

    try:
        with Image.open(path) as img:
            img.load()
            return preprocess_pil_image(img, target_size=target_size)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Could not decode image '{path}': {exc}") from exc
