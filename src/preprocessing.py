# Note: This file was generated with AI assistance based on the original notebook.
"""Image loading and preprocessing transforms matching the original notebook."""

from pathlib import Path
from typing import Any, Dict, IO, Optional, Sequence, Union

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.utils import load_config


ImageInput = Union[str, Path, Image.Image, IO[bytes]]


def build_inference_transform(
    image_size: int = 384,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Create the exact Resize(384, 384) + ImageNet normalization pipeline from the notebook."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(list(mean), list(std)),
        ]
    )


def load_rgb_image(image_input: ImageInput) -> Image.Image:
    """Open an image from a path, PIL Image, or file-like object and convert to RGB."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Could not read '{path}' as a valid image: {exc}") from exc

    # Handle uploaded file-like objects (such as Streamlit UploadedFile or BytesIO)
    if hasattr(image_input, "read"):
        try:
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            with Image.open(image_input) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Uploaded file is not a valid image: {exc}") from exc

    raise TypeError(
        "image_input must be a file path, PIL.Image.Image, or binary file-like object."
    )


def preprocess_image(
    image_input: ImageInput,
    transform: Optional[transforms.Compose] = None,
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Load an image and return a preprocessed 4D batch tensor of shape (1, 3, H, W)."""
    if transform is None:
        cfg = config if config is not None else load_config()
        prep_cfg = cfg["preprocessing"]
        transform = build_inference_transform(
            image_size=int(prep_cfg["image_size"]),
            mean=prep_cfg["mean"],
            std=prep_cfg["std"],
        )

    rgb_image = load_rgb_image(image_input)
    tensor = transform(rgb_image)
    return tensor.unsqueeze(0)
