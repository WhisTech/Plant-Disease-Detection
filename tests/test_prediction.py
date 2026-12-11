# Note: This file was generated with AI assistance based on the original notebook.
"""Lightweight unit tests for model loading, preprocessing, and inference."""

import io
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.model import load_trained_model
from src.predict import predict_image
from src.preprocessing import preprocess_image
from src.utils import load_config


class TestPlantDiseasePipeline(unittest.TestCase):
    """Verify inference modules without running model training."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()
        cls.model, cls.device = load_trained_model(config=cls.config)

    def test_checkpoint_loads_and_matches_architecture(self) -> None:
        self.assertIsNotNone(self.model)
        self.assertFalse(self.model.training)
        # Verify final classifier head outputs 38 classes
        dummy_input = torch.zeros((1, 3, 384, 384), device=self.device)
        with torch.no_grad():
            output = self.model(dummy_input)
        self.assertEqual(tuple(output.shape), (1, len(self.config["classes"])))

    def test_missing_checkpoint_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_trained_model(
                checkpoint_path=Path("models/does_not_exist.pth"),
                config=self.config,
            )

    def test_preprocessing_shape_and_rgb_conversion(self) -> None:
        for mode in ("RGB", "RGBA", "L"):
            img = Image.new(mode, (250, 180), color=128)
            tensor = preprocess_image(img, config=self.config)
            self.assertEqual(tuple(tensor.shape), (1, 3, 384, 384))
            self.assertEqual(tensor.dtype, torch.float32)

    def test_prediction_returns_valid_class_and_confidence(self) -> None:
        sample_image = Image.new("RGB", (400, 400), color=(60, 140, 50))
        result = predict_image(
            sample_image,
            model=self.model,
            device=self.device,
            config=self.config,
            top_k=3,
        )

        self.assertIn(result["predicted_class"], self.config["classes"])
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(len(result["top_predictions"]), 3)

        top_confidences = [item["confidence"] for item in result["top_predictions"]]
        self.assertEqual(top_confidences, sorted(top_confidences, reverse=True))
        self.assertIn(
            result["status"],
            {"CONFIDENT", "LIKELY - VERIFY", "UNSURE - RETAKE IMAGE"},
        )

    def test_invalid_image_inputs_are_handled(self) -> None:
        with self.assertRaises(FileNotFoundError):
            preprocess_image(Path("non_existent_leaf.jpg"), config=self.config)

        corrupted_bytes = io.BytesIO(b"not a real image")
        with self.assertRaises(ValueError):
            preprocess_image(corrupted_bytes, config=self.config)

        with self.assertRaises(TypeError):
            preprocess_image(12345, config=self.config)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
