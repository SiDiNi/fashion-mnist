"""Обучение CNN на Fashion-MNIST и сохранение модели для веб-сервиса.

Запуск из корня проекта:
    python train.py
    python train.py --epochs 8 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.model import CLASS_EMOJI, CLASSES_EN, CLASSES_RU, build_model, count_parameters

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
SAMPLES_DIR = ROOT / "static" / "samples"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(
    batch_size: int, seed: int, augment: bool, workers: int
) -> tuple[DataLoader, DataLoader, DataLoader, datasets.FashionMNIST]:
    base_transform = transforms.ToTensor()

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomAffine(
                    degrees=7,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                ),
                transforms.ToTensor(),
            ]
        )
    else:
        train_transform = base_transform

    train_full = datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR, train=False, download=True, transform=base_transform
    )

    val_size = 10_000
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        train_full, [train_size, val_size], generator=generator
    )

    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader, test_dataset


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)

            total_loss += loss.item() * images.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += images.size(0)
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    return (
        total_loss / total,
        correct / total,
        np.asarray(all_targets),
        np.asarray(all_predictions),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += images.size(0)

        if batch_index % 200 == 0:
            print(
                f"  эпоха {epoch}/{total_epochs}, "
                f"батч {batch_index}/{len(loader)}, "
                f"loss={running_loss / total:.4f}, "
                f"acc={correct / total:.2%}",
                flush=True,
            )

    return running_loss / total, correct / total


def save_training_plots(history: dict[str, list[float]], metrics: dict) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history["train_accuracy"], label="Обучение", linewidth=2)
    axes[0].plot(epochs, history["val_accuracy"], label="Валидация", linewidth=2)
    axes[0].set(xlabel="Эпоха", ylabel="Accuracy", title="Точность")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["train_loss"], label="Обучение", linewidth=2)
    axes[1].plot(epochs, history["val_loss"], label="Валидация", linewidth=2)
    axes[1].set(xlabel="Эпоха", ylabel="Loss", title="Функция потерь")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(DOCS_DIR / "training_history.png", dpi=160)
    plt.close(figure)

    matrix = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(8.5, 7.2))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=range(10),
        yticks=range(10),
        xticklabels=CLASSES_RU,
        yticklabels=CLASSES_RU,
        xlabel="Предсказанный класс",
        ylabel="Истинный класс",
        title="Матрица ошибок на тестовой выборке",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    for row in range(10):
        for column in range(10):
            value = matrix[row, column]
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > matrix.max() * 0.55 else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(DOCS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def save_prediction_grid(
    model: nn.Module, dataset: datasets.FashionMNIST, device: torch.device
) -> None:
    indices = np.random.default_rng(7).choice(len(dataset), size=16, replace=False)
    figure, axes = plt.subplots(4, 4, figsize=(8, 8.5))
    model.eval()
    with torch.inference_mode():
        for axis, index in zip(axes.flat, indices):
            image, target = dataset[int(index)]
            logits = model(image[None].to(device))
            predicted = int(logits.argmax(dim=1).item())
            axis.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
            color = "#16803c" if predicted == target else "#c62828"
            axis.set_title(
                f"истина: {CLASSES_RU[target]}\n"
                f"прогноз: {CLASSES_RU[predicted]}",
                fontsize=8,
                color=color,
            )
            axis.axis("off")
    figure.suptitle("Примеры предсказаний на тестовой выборке", fontsize=12)
    figure.tight_layout()
    figure.savefig(DOCS_DIR / "prediction_examples.png", dpi=160)
    plt.close(figure)


def save_class_samples(
    model: nn.Module, dataset: datasets.FashionMNIST, device: torch.device
) -> list[str]:
    """Сохранить по одному верно распознанному примеру каждого класса."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    found: set[int] = set()
    model.eval()

    with torch.inference_mode():
        for index in range(len(dataset)):
            if len(found) == 10:
                break
            image, target = dataset[index]
            target = int(target)
            if target in found:
                continue
            predicted = int(model(image[None].to(device)).argmax(dim=1).item())
            if predicted != target:
                continue

            filename = (
                f"{target:02d}_"
                f"{CLASSES_EN[target].lower().replace('/', '_').replace(' ', '_')}.png"
            )
            array = (image.squeeze(0).numpy() * 255).astype(np.uint8)
            preview = Image.fromarray(array, mode="L").resize(
                (140, 140), resample=Image.Resampling.NEAREST
            )
            preview.save(SAMPLES_DIR / filename)
            saved.append(filename)
            found.add(target)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение CNN на Fashion-MNIST")
    parser.add_argument("--epochs", type=int, default=5, help="число эпох")
    parser.add_argument("--batch-size", type=int, default=32, help="размер батча")
    parser.add_argument("--lr", type=float, default=1e-3, help="скорость обучения")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="лёгкая аугментация обучающей выборки",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="число процессов DataLoader (в Windows лучше 0)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(4, torch.get_num_threads()),
        help="число CPU-потоков PyTorch",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    torch.set_num_threads(max(1, args.threads))
    set_seed(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 68)
    print("Обучение CNN на Fashion-MNIST")
    print(f"Устройство: {device}; потоков CPU: {torch.get_num_threads()}")
    print("=" * 68)

    train_loader, val_loader, test_loader, test_dataset = build_loaders(
        args.batch_size, args.seed, args.augment, args.workers
    )

    model = build_model(num_classes=10).to(device)
    parameters = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    best_val_accuracy = 0.0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )
        val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"Эпоха {epoch}/{args.epochs}: "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.2%}; "
            f"val loss={val_loss:.4f}, acc={val_accuracy:.2%}; "
            f"время={time.perf_counter() - epoch_started:.1f} с",
            flush=True,
        )

    training_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    test_loss, test_accuracy, targets, predictions = evaluate(
        model, test_loader, criterion, device
    )

    confusion = np.zeros((10, 10), dtype=int)
    for target, predicted in zip(targets, predictions):
        confusion[int(target), int(predicted)] += 1

    per_class_accuracy = {}
    for class_id in range(10):
        mask = targets == class_id
        per_class_accuracy[CLASSES_RU[class_id]] = float(
            (predictions[mask] == class_id).mean()
        )

    checkpoint = {
        "state_dict": model.state_dict(),
        "classes_ru": CLASSES_RU,
        "classes_en": CLASSES_EN,
        "class_emoji": CLASS_EMOJI,
        "test_accuracy": float(test_accuracy),
    }
    model_path = MODELS_DIR / "fashion_mnist_cnn.pth"
    torch.save(checkpoint, model_path)

    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "Fashion-MNIST",
        "architecture": "Conv32-3x3 -> MaxPool -> Conv64-3x3 -> MaxPool -> Flatten -> Dense128 -> Dense10",
        "parameters": parameters,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "augmentation": args.augment,
        "train_size": 50000,
        "validation_size": 10000,
        "test_size": 10000,
        "training_seconds": round(training_seconds, 1),
        "best_validation_accuracy": float(best_val_accuracy),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion.tolist(),
        "history": history,
        "classes_ru": CLASSES_RU,
        "classes_en": CLASSES_EN,
    }
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (MODELS_DIR / "classes.json").write_text(
        json.dumps(
            [
                {
                    "id": index,
                    "ru": CLASSES_RU[index],
                    "en": CLASSES_EN[index],
                    "emoji": CLASS_EMOJI[index],
                }
                for index in range(10)
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    save_training_plots(history, metrics)
    save_prediction_grid(model, test_dataset, device)
    samples = save_class_samples(model, test_dataset, device)

    print("=" * 68)
    print(f"Тестовая accuracy: {test_accuracy:.4%}")
    print(f"Тестовая loss:     {test_loss:.4f}")
    print(f"Параметров:        {parameters:,}".replace(",", " "))
    print(f"Модель сохранена:  {model_path}")
    print(f"Примеры для сайта: {len(samples)} шт. в {SAMPLES_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
