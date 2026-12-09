"""Подготовка пользовательских изображений к формату Fashion-MNIST.

Fashion-MNIST состоит из изображений 28x28 в оттенках серого, где предмет
одежды светлый, а фон чёрный и предмет расположен по центру. Пользовательские
фотографии обычно имеют светлый фон и произвольный размер, поэтому перед
подачей в сеть нужно:

1. привести изображение к оттенкам серого;
2. при необходимости инвертировать цвета, чтобы фон стал тёмным;
3. убрать однотонный фон и растянуть контраст;
4. обрезать изображение по предмету одежды;
5. вписать предмет в квадрат и изменить размер до 28x28.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreparedImage:
    """Результат подготовки изображения."""

    pixels: np.ndarray  # float32, форма (28, 28), значения 0..1
    inverted: bool
    cropped: bool
    foreground_ratio: float
    original_size: tuple[int, int]

    def to_pil(self, scale: int = 5) -> Image.Image:
        """Вернуть увеличенное изображение для предпросмотра в интерфейсе."""
        array = np.clip(self.pixels * 255.0, 0, 255).astype(np.uint8)
        image = Image.fromarray(array, mode="L")
        return image.resize(
            (image.width * scale, image.height * scale),
            resample=Image.Resampling.NEAREST,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "inverted": self.inverted,
            "cropped": self.cropped,
            "foreground_ratio": round(self.foreground_ratio, 4),
            "original_size": list(self.original_size),
        }


def _flatten_on_white(image: Image.Image) -> Image.Image:
    """Заменить прозрачный фон на белый перед переводом в grayscale."""
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("L")
    return image.convert("L")


def _border_values(array: np.ndarray) -> np.ndarray:
    """Пиксели по периметру изображения — по ним оценивается фон."""
    height, width = array.shape
    border = max(1, min(height, width) // 20)
    return np.concatenate(
        [
            array[:border, :].ravel(),
            array[-border:, :].ravel(),
            array[:, :border].ravel(),
            array[:, -border:].ravel(),
        ]
    )


def _find_bbox(array: np.ndarray) -> tuple[int, int, int, int] | None:
    """Найти ограничивающий прямоугольник предмета на тёмном фоне."""
    peak = float(array.max())
    if peak <= 0:
        return None

    threshold = max(10.0, peak * 0.12)
    mask = array > threshold
    ratio = float(mask.mean())
    if ratio < 0.005 or ratio > 0.97:
        return None

    ys, xs = np.nonzero(mask)
    # Отбрасываем 0,5% самых далёких пикселей, чтобы одиночный шум не
    # растягивал рамку на всё изображение.
    y0, y1 = np.percentile(ys, [0.5, 99.5])
    x0, x1 = np.percentile(xs, [0.5, 99.5])
    y0, y1 = int(np.floor(y0)), int(np.ceil(y1))
    x0, x1 = int(np.floor(x0)), int(np.ceil(x1))
    if y1 <= y0 or x1 <= x0:
        return None
    return x0, y0, x1 + 1, y1 + 1


def _fit_square(array: np.ndarray, margin: float = 0.10) -> tuple[np.ndarray, bool]:
    """Обрезать по границам предмета, добавить поля и вписать в квадрат."""
    bbox = _find_bbox(array)
    cropped = False
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        pad_x = int(round((x1 - x0) * margin))
        pad_y = int(round((y1 - y0) * margin))
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(array.shape[1], x1 + pad_x)
        y1 = min(array.shape[0], y1 + pad_y)
        array = array[y0:y1, x0:x1]
        cropped = True

    height, width = array.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.float32)
    top = (side - height) // 2
    left = (side - width) // 2
    square[top : top + height, left : left + width] = array
    return square, cropped


def prepare_image(image: Image.Image, size: int = 28) -> PreparedImage:
    """Преобразовать PIL-изображение в массив 28x28 для FashionCNN."""
    image = ImageOps.exif_transpose(image)
    original_size = image.size

    gray = _flatten_on_white(image)
    array = np.asarray(gray, dtype=np.float32)

    # Если фон светлый, инвертируем изображение: в Fashion-MNIST фон чёрный.
    border_median = float(np.median(_border_values(array)))
    inverted = border_median > 100.0
    if inverted:
        array = 255.0 - array

    # Вычитаем оценку фона и растягиваем контраст предмета.
    border_median = float(np.median(_border_values(array)))
    array = np.clip(array - border_median, 0.0, 255.0)
    high = float(np.percentile(array, 99.5))
    if high > 20.0:
        array = np.clip(array * (255.0 / high), 0.0, 255.0)

    foreground_ratio = float((array > 15.0).mean())
    square, cropped = _fit_square(array)

    resized = Image.fromarray(np.clip(square, 0, 255).astype(np.uint8), mode="L")
    resized = resized.resize((size, size), resample=Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0

    return PreparedImage(
        pixels=pixels,
        inverted=inverted,
        cropped=cropped,
        foreground_ratio=foreground_ratio,
        original_size=original_size,
    )
