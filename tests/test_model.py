"""Тесты архитектуры и предобработки изображений."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.model import build_model, count_parameters
from src.preprocessing import prepare_image


class ModelTests(unittest.TestCase):
    def test_parameter_count_matches_notebook(self) -> None:
        model = build_model()
        self.assertEqual(count_parameters(model), 421_642)

    def test_forward_shape(self) -> None:
        model = build_model()
        output = model(torch.zeros(2, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (2, 10))


class PreprocessingTests(unittest.TestCase):
    def test_dark_background_is_not_inverted(self) -> None:
        image = Image.new("L", (96, 96), 0)
        ImageDraw.Draw(image).ellipse((24, 24, 72, 72), fill=220)

        prepared = prepare_image(image)

        self.assertEqual(prepared.pixels.shape, (28, 28))
        self.assertEqual(prepared.pixels.dtype, np.float32)
        self.assertFalse(prepared.inverted)
        self.assertTrue(prepared.cropped)
        self.assertGreater(prepared.foreground_ratio, 0.05)

    def test_light_background_is_inverted(self) -> None:
        image = Image.new("L", (120, 120), 255)
        ImageDraw.Draw(image).rectangle((35, 30, 85, 90), fill=30)

        prepared = prepare_image(image)

        self.assertTrue(prepared.inverted)
        self.assertTrue(prepared.cropped)
        self.assertLess(float(prepared.pixels.mean()), 0.6)

    def test_blank_image_does_not_fail(self) -> None:
        prepared = prepare_image(Image.new("RGB", (64, 64), "white"))
        self.assertEqual(prepared.pixels.shape, (28, 28))
        self.assertGreaterEqual(float(prepared.pixels.min()), 0.0)
        self.assertLessEqual(float(prepared.pixels.max()), 1.0)

    def test_transparent_background_is_supported(self) -> None:
        image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((30, 20, 70, 85), fill=(40, 70, 90, 255))
        prepared = prepare_image(image)
        self.assertEqual(prepared.pixels.shape, (28, 28))
        self.assertTrue(prepared.inverted)


if __name__ == "__main__":
    unittest.main()
