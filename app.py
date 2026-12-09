"""Веб-сервис классификации одежды на Fashion-MNIST.

Запуск:
    python app.py
Затем открыть http://127.0.0.1:5000
"""

from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from src.inference import FashionPredictor
from src.model import CLASS_EMOJI, CLASSES_EN, CLASSES_RU

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "static" / "samples"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_UPLOAD_MB = 10
MAX_PIXELS = 25_000_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.json.ensure_ascii = False
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_predictor: FashionPredictor | None = None
_predictor_lock = threading.Lock()


def get_predictor() -> FashionPredictor:
    """Ленивая загрузка модели: один раз на процесс."""
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = FashionPredictor(MODELS_DIR / "fashion_mnist_cnn.pth")
    return _predictor


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def load_samples() -> list[dict]:
    if not SAMPLES_DIR.is_dir():
        return []
    classes_path = MODELS_DIR / "classes.json"
    classes = load_json(classes_path, [])
    by_id = {item["id"]: item for item in classes}

    samples = []
    for path in sorted(SAMPLES_DIR.glob("*.png")):
        try:
            class_id = int(path.stem.split("_", 1)[0])
        except ValueError:
            continue
        info = by_id.get(class_id, {})
        samples.append(
            {
                "filename": path.name,
                "class_id": class_id,
                "label": info.get("ru", f"Класс {class_id}"),
                "emoji": info.get("emoji", "👕"),
            }
        )
    return samples


@app.get("/")
def index():
    metrics = load_json(MODELS_DIR / "metrics.json", {})
    metrics.setdefault("test_accuracy", 0.0)
    metrics.setdefault("parameters", 421_642)
    metrics.setdefault("epochs", 5)
    classes = load_json(MODELS_DIR / "classes.json", [])
    if not classes:
        classes = [
            {"id": index, "ru": CLASSES_RU[index], "en": CLASSES_EN[index], "emoji": CLASS_EMOJI[index]}
            for index in range(10)
        ]
    return render_template(
        "index.html",
        metrics=metrics,
        classes=classes,
        samples=load_samples(),
        max_upload_mb=MAX_UPLOAD_MB,
    )


@app.get("/api/health")
def health():
    model_path = MODELS_DIR / "fashion_mnist_cnn.pth"
    return jsonify(
        {
            "ok": model_path.is_file(),
            "model": model_path.name,
            "model_loaded": _predictor is not None,
        }
    )


@app.post("/api/predict")
def predict():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"ok": False, "error": "Файл изображения не выбран."}), 400

    extension = uploaded.filename.rsplit(".", 1)[-1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Поддерживаются PNG, JPG, JPEG, WEBP и BMP.",
                }
            ),
            400,
        )

    data = uploaded.read()
    if not data:
        return jsonify({"ok": False, "error": "Файл пустой."}), 400

    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            if opened.width * opened.height > MAX_PIXELS:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "Слишком большое изображение: максимум 25 Мп.",
                        }
                    ),
                    400,
                )
            image = opened.copy()
    except (UnidentifiedImageError, OSError):
        return jsonify({"ok": False, "error": "Не удалось прочитать изображение."}), 400

    try:
        result = get_predictor().predict(image)
    except FileNotFoundError as error:
        return jsonify({"ok": False, "error": str(error)}), 503
    except Exception:
        app.logger.exception("Ошибка предсказания")
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Внутренняя ошибка при обработке изображения. Попробуйте другой файл.",
                }
            ),
            500,
        )

    result["filename"] = uploaded.filename
    return jsonify({"ok": True, **result})


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_error):
    return (
        jsonify(
            {
                "ok": False,
                "error": f"Файл больше {MAX_UPLOAD_MB} МБ. Выберите изображение поменьше.",
            }
        ),
        413,
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    print("=" * 62)
    print("Fashion-MNIST Web Service")
    print(f"Откройте в браузере: http://{host}:{port}")
    print("Остановка: Ctrl+C")
    print("=" * 62)
    app.run(host=host, port=port, debug=False)
