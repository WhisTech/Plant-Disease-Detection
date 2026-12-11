# Note: This file was generated with AI assistance based on the original notebook.
"""Model architecture creation and checkpoint loading for EfficientNetV2-S."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn

from src.utils import get_device, load_config, resolve_project_path


def create_model(
    architecture: str = "tf_efficientnetv2_s.in21k_ft_in1k",
    num_classes: int = 38,
    pretrained: bool = False,
) -> nn.Module:
    """Build the EfficientNetV2-S model architecture used in the notebook."""
    return timm.create_model(
        architecture,
        pretrained=pretrained,
        num_classes=num_classes,
    )


def load_trained_model(
    checkpoint_path: Optional[str | Path] = None,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, torch.device]:
    """Create the model and load saved state_dict weights for evaluation."""
    cfg = config if config is not None else load_config()
    model_cfg = cfg["model"]

    ckpt = checkpoint_path if checkpoint_path is not None else model_cfg["checkpoint_path"]
    resolved_ckpt = resolve_project_path(ckpt)

    if not resolved_ckpt.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at: {resolved_ckpt}. "
            "Make sure the .pth file is placed in the models/ directory."
        )

    target_device = device if device is not None else get_device()

    model = create_model(
        architecture=model_cfg["architecture"],
        num_classes=int(model_cfg["num_classes"]),
        pretrained=False,
    )

    try:
        state_dict = torch.load(
            resolved_ckpt,
            map_location=target_device,
            weights_only=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint file '{resolved_ckpt}': {exc}"
        ) from exc

    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Expected a state_dict mapping in '{resolved_ckpt}', "
            f"but got {type(state_dict).__name__}."
        )

    model.load_state_dict(state_dict)
    model = model.to(target_device)
    model.eval()

    return model, target_device
