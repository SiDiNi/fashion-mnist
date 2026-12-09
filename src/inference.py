"""Загрузка обученной модели и получение предсказаний."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .model import CLASS_EMOJI, CLASSES_EN, CLASSES_RU, build_model, count_parameters
from .preprocessing import prepare_image


class FashionPredictor:
    """Обёртка над моделью, которая принимает обычное PIL-изображение."""

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Модель не найдена: {self.model_path}. "
                "Сначала запустите обучение: python train.py"
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )
        state_dict = checkpoint.get("state_dict", checkpoint)
        self.classes_ru = checkpoint.get("classes_ru", CLASSES_RU)
        self.classes_en = checkpoint.get("classes_en", CLASSES_EN)
        self.classes_emoji = checkpoint.get("class_emoji", CLASS_EMOJI)

        self.model = build_model(num_classes=len(self.classes_ru))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.test_accuracy = float(checkpoint.get("test_accuracy", 0.0))
        self.parameters = count_parameters(self.model)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Классифицировать изображение и вернуть результат для веб-интерфейса."""
        prepared = prepare_image(image)
        tensor = torch.from_numpy(prepared.pixels)[None, None, :, :]
        tensor = tensor.to(self.device)

        started = time.perf_counter()
        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        inference_ms = (time.perf_counter() - started) * 1000.0

        order = probabilities.argsort()[::-1]
        items = [
            {
                "class_id": int(index),
                "label_ru": self.classes_ru[index],
                "label_en": self.classes_en[index],
                "emoji": self.classes_emoji[index],
                "probability": float(probabilities[index]),
            }
            for index in order
        ]
        best = items[0]

        preview = prepared.to_pil(scale=6)
        buffer = io.BytesIO()
        preview.save(buffer, format="PNG")
        preview_data_url = "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

        return {
            "class_id": best["class_id"],
            "label_ru": best["label_ru"],
            "label_en": best["label_en"],
            "emoji": best["emoji"],
            "confidence": best["probability"],
            "top3": items[:3],
            "probabilities": items,
            "processed_image": preview_data_url,
            "preprocessing": prepared.as_dict(),
            "inference_ms": round(inference_ms, 2),
            "device": str(self.device),
        }
