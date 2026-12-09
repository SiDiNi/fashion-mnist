"""Архитектура сверточной сети для классификации Fashion-MNIST.

Сеть повторяет архитектуру из учебного ноутбука по MNIST:

    Conv2D(32, 3x3, padding='same') -> ReLU -> MaxPooling2D(2x2)
    Conv2D(64, 3x3, padding='same') -> ReLU -> MaxPooling2D(2x2)
    Flatten -> Dense(128) -> ReLU -> Dense(10) -> Softmax

Для Fashion-MNIST используется тот же вход 28x28x1 и те же 10 классов.
Количество обучаемых параметров — 421 642, как и в разобранном примере.
"""

from __future__ import annotations

import torch
from torch import nn


CLASSES_RU = [
    "Футболка / топ",
    "Брюки",
    "Пуловер",
    "Платье",
    "Пальто",
    "Сандалии",
    "Рубашка",
    "Кроссовки",
    "Сумка",
    "Ботинки",
]

CLASSES_EN = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

CLASS_EMOJI = ["👕", "👖", "🧥", "👗", "🧥", "🩴", "👔", "👟", "👜", "🥾"]


class FashionCNN(nn.Module):
    """Небольшая CNN для изображений 28x28 в оттенках серого."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Вернуть число обучаемых параметров сети."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(num_classes: int = 10) -> FashionCNN:
    """Создать новую сеть со случайными весами."""
    return FashionCNN(num_classes=num_classes)
