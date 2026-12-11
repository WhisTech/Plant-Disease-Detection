# Note: This file was generated with AI assistance based on the original notebook.
"""Helper functions and configuration utilities for Plant Disease Detection."""

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml


# Root folder of this repository (one level above src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the YAML configuration file as a Python dictionary."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration format in: {path}")

    return config


def resolve_project_path(path_value: str | Path) -> Path:
    """Turn a relative path into an absolute path rooted at the repository."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def get_device() -> torch.device:
    """Use CUDA GPU when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_class_name(raw_label: str) -> str:
    """Convert a PlantVillage label like 'Tomato___Early_blight' into readable text."""
    if "___" in raw_label:
        plant, condition = raw_label.split("___", maxsplit=1)
        plant_clean = plant.replace("_", " ").strip()
        condition_clean = condition.replace("_", " ").strip()
        return f"{plant_clean} — {condition_clean}"
    return raw_label.replace("_", " ").strip()


def get_confidence_status(
    confidence: float,
    confident_threshold: float = 0.80,
    likely_threshold: float = 0.50,
) -> str:
    """Classify prediction confidence into the three tiers defined in the notebook."""
    if confidence >= confident_threshold:
        return "CONFIDENT"
    if confidence >= likely_threshold:
        return "LIKELY - VERIFY"
    return "UNSURE - RETAKE IMAGE"
