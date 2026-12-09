"""Интеграционные тесты веб-сервиса."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path

from app import app

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "fashion_mnist_cnn.pth"
SAMPLE_DIR = ROOT / "static" / "samples"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app.config.update(TESTING=True)
        cls.client = app.test_client()

    def test_index_page(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("FashionLens", response.get_data(as_text=True))

    def test_health(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("ok", payload)
        self.assertEqual(payload["model"], "fashion_mnist_cnn.pth")

    def test_predict_requires_file(self) -> None:
        response = self.client.post("/api/predict", data={})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["ok"])

    def test_predict_rejects_text(self) -> None:
        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(b"not an image"), "notes.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["ok"])

    @unittest.skipUnless(MODEL_PATH.is_file(), "модель ещё не обучена")
    def test_predict_real_sample(self) -> None:
        samples = sorted(SAMPLE_DIR.glob("*.png"))
        self.assertTrue(samples, "в static/samples нет примеров")

        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(samples[0].read_bytes()), samples[0].name)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["ok"])
        self.assertIn("label_ru", payload)
        self.assertEqual(len(payload["probabilities"]), 10)
        self.assertGreaterEqual(payload["confidence"], 0.0)
        self.assertLessEqual(payload["confidence"], 1.0)

    def test_metrics_file_is_valid_json(self) -> None:
        metrics_path = ROOT / "models" / "metrics.json"
        if not metrics_path.is_file():
            self.skipTest("метрики ещё не созданы")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(metrics["test_accuracy"], 0.8)
        self.assertEqual(len(metrics["confusion_matrix"]), 10)


if __name__ == "__main__":
    unittest.main()
