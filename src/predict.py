# Note: This file was generated with AI assistance based on the original notebook.
"""Inference pipeline for plant leaf disease classification."""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from src.model import load_trained_model
from src.preprocessing import ImageInput, build_inference_transform, preprocess_image
from src.utils import format_class_name, get_confidence_status, load_config


def predict_image(
    image_input: ImageInput,
    model: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
    config: Optional[Dict[str, Any]] = None,
    top_k: Optional[int] = None,
    use_tta: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run disease prediction on a single leaf image and return top-k results."""
    cfg = config if config is not None else load_config()
    classes: List[str] = list(cfg["classes"])
    inf_cfg = cfg["inference"]
    prep_cfg = cfg["preprocessing"]

    if model is None or device is None:
        loaded_model, loaded_device = load_trained_model(config=cfg, device=device)
        model = model if model is not None else loaded_model
        device = device if device is not None else loaded_device

    k = int(top_k if top_k is not None else inf_cfg["top_k"])
    k = max(1, min(k, len(classes)))
    apply_tta = bool(use_tta if use_tta is not None else inf_cfg["use_tta"])

    transform = build_inference_transform(
        image_size=int(prep_cfg["image_size"]),
        mean=prep_cfg["mean"],
        std=prep_cfg["std"],
    )
    input_tensor = preprocess_image(image_input, transform=transform, config=cfg).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)

        if apply_tta:
            # Horizontal-flip Test-Time Augmentation from notebook Cell 39
            flipped_tensor = torch.flip(input_tensor, dims=[3])
            flipped_logits = model(flipped_tensor)
            flipped_probs = torch.softmax(flipped_logits, dim=1)
            probabilities = (probabilities + flipped_probs) / 2.0

    top_probs, top_indices = torch.topk(probabilities, k=k, dim=1)

    top_predictions = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        class_name = classes[int(idx.item())]
        prob_value = float(prob.item())
        top_predictions.append(
            {
                "class_name": class_name,
                "display_name": format_class_name(class_name),
                "confidence": prob_value,
                "confidence_percent": round(prob_value * 100.0, 2),
            }
        )

    best = top_predictions[0]
    thresholds = inf_cfg["confidence_thresholds"]
    status = get_confidence_status(
        confidence=best["confidence"],
        confident_threshold=float(thresholds["confident"]),
        likely_threshold=float(thresholds["likely"]),
    )

    return {
        "predicted_class": best["class_name"],
        "display_name": best["display_name"],
        "confidence": best["confidence"],
        "confidence_percent": best["confidence_percent"],
        "status": status,
        "top_predictions": top_predictions,
        "used_tta": apply_tta,
        "device": str(device),
    }


class PlantDiseasePredictor:
    """Reusable predictor class that loads the model once and predicts many images."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self.config = load_config(config_path)
        self.model, self.device = load_trained_model(
            checkpoint_path=checkpoint_path,
            config=self.config,
        )

    def predict(
        self,
        image_input: ImageInput,
        top_k: Optional[int] = None,
        use_tta: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Predict plant disease for an uploaded or local leaf image."""
        return predict_image(
            image_input=image_input,
            model=self.model,
            device=self.device,
            config=self.config,
            top_k=top_k,
            use_tta=use_tta,
        )


def main() -> None:
    """Simple CLI entry point for predicting a leaf image from the terminal."""
    parser = argparse.ArgumentParser(description="Predict plant leaf disease from an image.")
    parser.add_argument("--image", required=True, help="Path to the input leaf image.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to show.")
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable horizontal-flip Test-Time Augmentation.",
    )
    args = parser.parse_args()

    predictor = PlantDiseasePredictor()
    result = predictor.predict(args.image, top_k=args.top_k, use_tta=not args.no_tta)

    print(f"Device     : {result['device']}")
    print(f"Prediction : {result['display_name']} ({result['predicted_class']})")
    print(f"Confidence : {result['confidence_percent']:.2f}%")
    print(f"Status     : {result['status']}")
    print("\nTop predictions:")
    for rank, item in enumerate(result["top_predictions"], start=1):
        print(f"  {rank}. {item['display_name']} ({item['confidence_percent']:.2f}%)")


if __name__ == "__main__":
    main()
