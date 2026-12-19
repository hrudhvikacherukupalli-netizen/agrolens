
import csv
import json
import time
import random
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent

DATA = ROOT / "apple_tomato_dataset_v2" / "Apple"
BASE = ROOT / "final_models_v1" / "Apple" / "best_model.pth"
OUTPUT = ROOT / "final_models_v2" / "Apple"

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 5
PATIENCE = 2
WORKERS = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "Apple___Apple_Scab",
    "Apple___Black_Rot",
    "Apple___Cedar_Apple_Rust",
    "Apple___Healthy",
]

NEW_SOURCE = "apple_2021"


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(name):
    with (DATA / f"{name}.csv").open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


class AppleDataset(Dataset):
    def __init__(self, rows, classes, transform):
        self.rows = rows
        self.indices = {
            name: index
            for index, name in enumerate(classes)
        }
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        with Image.open(row["absolute_path"]) as image:
            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            image = self.transform(image)

        label = self.indices[row["class"]]

        return image, label


def make_loader(
    rows,
    classes,
    transform,
    sampler=None
):
    return DataLoader(
        AppleDataset(rows, classes, transform),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=WORKERS > 0
    )


def make_sampler(rows):
    source_counts = Counter(
        (row["class"], row["source"])
        for row in rows
    )

    source_weights = {
        "plantvillage": 1.0,
        "plantdoc": 2.0,
        NEW_SOURCE: 3.0,
    }

    weights = []

    for row in rows:
        key = (row["class"], row["source"])

        weight = (
            source_weights.get(row["source"], 1.0)
            / source_counts[key]
        )

        weights.append(weight)

    class_totals = Counter()

    for row, weight in zip(rows, weights):
        class_totals[row["class"]] += weight

    weights = [
        weight / class_totals[row["class"]]
        for row, weight in zip(rows, weights)
    ]

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return WeightedRandomSampler(
        weights,
        num_samples=len(rows),
        replacement=True,
        generator=generator
    )


def evaluate(model, loader, classes):
    model.eval()

    matrix = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64
    )

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(images)
            predictions = logits.argmax(dim=1).cpu()

            for actual, predicted in zip(
                labels.tolist(),
                predictions.tolist()
            ):
                matrix[actual, predicted] += 1

    correct = int(np.trace(matrix))
    total = int(matrix.sum())

    class_metrics = {}
    recalls = []
    f1_values = []

    for index, name in enumerate(classes):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())

        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        class_metrics[name] = {
            "correct": tp,
            "total": support,
            "precision": precision * 100,
            "recall": recall * 100,
            "f1": f1 * 100,
        }

        if support:
            recalls.append(recall)
            f1_values.append(f1)

    return {
        "correct": correct,
        "total": total,
        "accuracy": (
            correct / total * 100 if total else 0.0
        ),
        "balanced_accuracy": (
            float(np.mean(recalls)) * 100
            if recalls else 0.0
        ),
        "macro_f1": (
            float(np.mean(f1_values)) * 100
            if f1_values else 0.0
        ),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix.tolist(),
    }


def print_metrics(name, metrics):
    print(
        f"{name:24s} "
        f"Accuracy={metrics['accuracy']:6.2f}% "
        f"F1={metrics['macro_f1']:6.2f}% "
        f"({metrics['correct']}/{metrics['total']})"
    )


def selection_score(metrics):
    return (
        0.65 * metrics["field_valid"]["macro_f1"]
        + 0.25 * metrics["valid"]["macro_f1"]
        + 0.10 * metrics["field_dev"]["macro_f1"]
    )


def passes_safeguards(candidate, baseline):
    if (
        candidate["field_valid"]["macro_f1"]
        <= baseline["field_valid"]["macro_f1"]
    ):
        return False

    if (
        candidate["valid"]["macro_f1"]
        < baseline["valid"]["macro_f1"] - 5.0
    ):
        return False

    if (
        candidate["field_dev"]["correct"]
        < baseline["field_dev"]["correct"] - 2
    ):
        return False

    rust = "Apple___Cedar_Apple_Rust"

    if (
        candidate["valid"]["class_metrics"][rust]["recall"]
        < baseline["valid"]["class_metrics"][rust]["recall"] - 5.0
    ):
        return False

    return True


def save_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def main():
    set_seed()
    start = time.time()

    print("=" * 70)
    print("AGROLENS APPLE V2 FIELD FINE-TUNING")
    print("=" * 70)
    print("Device:", DEVICE)

    if DEVICE.type != "cuda":
        raise RuntimeError(
            "CUDA unavailable. Training stopped "
            "to avoid a slow CPU run."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    if not BASE.is_file():
        raise FileNotFoundError(BASE)

    original_sha = sha256(BASE)

    checkpoint = torch.load(
        BASE,
        map_location="cpu",
        weights_only=True
    )

    classes = list(checkpoint["class_names"])

    if set(classes) != set(CLASSES):
        raise RuntimeError("Checkpoint class mismatch")

    image_size = int(checkpoint.get("image_size", 224))

    mean = checkpoint.get(
        "mean", [0.485, 0.456, 0.406]
    )

    std = checkpoint.get(
        "std", [0.229, 0.224, 0.225]
    )

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.8, 1.0),
            ratio=(0.85, 1.15)
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15,
            hue=0.02
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size)
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    split_names = [
        "train",
        "valid",
        "test",
        "field_dev",
        "field_valid",
        "field_test",
    ]

    rows = {
        name: read_csv(name)
        for name in split_names
    }

    expected_counts = {
        "train": 3953,
        "valid": 317,
        "test": 317,
        "field_dev": 19,
        "field_valid": 270,
        "field_test": 270,
    }

    for name, expected in expected_counts.items():
        if len(rows[name]) != expected:
            raise RuntimeError(
                f"Unexpected {name} count"
            )

    new_count = sum(
        row["source"] == NEW_SOURCE
        for row in rows["train"]
    )

    if new_count != 1260:
        raise RuntimeError(
            "Unexpected new training image count"
        )

    print("Training images:", len(rows["train"]))
    print("New field training images:", new_count)

    train_loader = make_loader(
        rows["train"],
        classes,
        train_transform,
        make_sampler(rows["train"])
    )

    loaders = {
        name: make_loader(
            rows[name],
            classes,
            eval_transform
        )
        for name in split_names
        if name != "train"
    }

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)

    OUTPUT.mkdir(parents=True)

    selection_splits = [
        "valid",
        "field_valid",
        "field_dev",
    ]

    print("\nBASELINE VALIDATION")

    baseline = {
        name: evaluate(
            model, loaders[name], classes
        )
        for name in selection_splits
    }

    for name, metrics in baseline.items():
        print_metrics(name, metrics)

    baseline_score = selection_score(baseline)
    best_score = baseline_score

    print(
        "Baseline selection score:",
        round(baseline_score, 2)
    )

    save_json(
        OUTPUT / "v1_baseline.json",
        baseline
    )

    optimizer = torch.optim.AdamW([
        {
            "params": model.features.parameters(),
            "lr": 0.00003,
        },
        {
            "params": model.classifier.parameters(),
            "lr": 0.0003,
        },
    ], weight_decay=0.0001)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    scaler = torch.amp.GradScaler("cuda")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    history = []
    best_epoch = None
    stale = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()

        model.train()

        # Preserve existing batch-normalization statistics.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        for step, (images, labels) in enumerate(
            train_loader, 1
        ):
            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            scaler.step(optimizer)
            scaler.update()

            running_loss += (
                loss.item() * labels.size(0)
            )

            correct += (
                logits.argmax(1) == labels
            ).sum().item()

            total += labels.size(0)

            if step % 40 == 0:
                print(
                    f"Epoch {epoch}/{MAX_EPOCHS} "
                    f"Batch {step}/{len(train_loader)}"
                )

        metrics = {
            name: evaluate(
                model, loaders[name], classes
            )
            for name in selection_splits
        }

        score = selection_score(metrics)

        scheduler.step(score)

        safe = passes_safeguards(
            metrics, baseline
        )

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")
        print(
            "Training accuracy:",
            round(correct / total * 100, 2)
        )

        for name, result in metrics.items():
            print_metrics(name, result)

        print("Selection score:", round(score, 2))
        print("Safeguards:", "PASS" if safe else "FAIL")

        history.append({
            "epoch": epoch,
            "train_loss": running_loss / total,
            "train_accuracy": correct / total * 100,
            "selection_score": score,
            "safeguards_passed": safe,
            "validation_metrics": metrics,
            "epoch_seconds": time.time() - epoch_start,
        })

        if safe and score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0

            torch.save({
                "architecture": "efficientnet_b0",
                "crop": "Apple",
                "model_version": "V2",
                "model_state_dict": model.state_dict(),
                "class_names": classes,
                "num_classes": len(classes),
                "image_size": image_size,
                "mean": mean,
                "std": std,
                "epoch": epoch,
                "selection_score": score,
                "validation_metrics": metrics,
                "base_checkpoint": str(BASE),
            }, OUTPUT / "best_model.pth")

            print("New best candidate saved.")

        else:
            stale += 1

        save_json(
            OUTPUT / "training_history.json",
            history
        )

        if stale >= PATIENCE:
            print("Early stopping.")
            break

    print("\nFINAL HELD-OUT COMPARISON")

    # Test sets are evaluated only after model selection.
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    baseline_test = {
        name: evaluate(
            model, loaders[name], classes
        )
        for name in ("test", "field_test")
    }

    candidate_test = None
    accepted = False

    if best_epoch is not None:
        candidate = torch.load(
            OUTPUT / "best_model.pth",
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            candidate["model_state_dict"]
        )

        candidate_test = {
            name: evaluate(
                model, loaders[name], classes
            )
            for name in ("test", "field_test")
        }

        accepted = (
            candidate_test["field_test"]["macro_f1"]
            > baseline_test["field_test"]["macro_f1"]
            and candidate_test["test"]["macro_f1"]
            >= baseline_test["test"]["macro_f1"] - 5.0
        )

    if sha256(BASE) != original_sha:
        raise RuntimeError(
            "Original checkpoint integrity failure"
        )

    for name in ("test", "field_test"):
        print_metrics(
            f"V1 {name}", baseline_test[name]
        )

        if candidate_test:
            print_metrics(
                f"V2 {name}", candidate_test[name]
            )

    report = {
        "crop": "Apple",
        "architecture": "efficientnet_b0",
        "best_epoch": best_epoch,
        "baseline_score": baseline_score,
        "best_score": best_score,
        "baseline_validation": baseline,
        "baseline_test": baseline_test,
        "candidate_test": candidate_test,
        "accepted_for_external_evaluation": accepted,
        "original_checkpoint_unchanged": True,
        "application_modified": False,
        "training_minutes": (
            time.time() - start
        ) / 60,
        "limitations": [
            "No new Cedar Apple Rust training images.",
            "New field test covers only three classes.",
            "Apple field splits are image-level.",
            "Related orchard images may cross splits.",
            "External evaluation still required.",
        ],
    }

    save_json(
        OUTPUT / "evaluation_results.json",
        report
    )

    print("\n" + "=" * 70)
    print("APPLE FINE-TUNING COMPLETE")
    print("=" * 70)

    print("Best epoch:", best_epoch)
    print("Baseline score:", round(baseline_score, 2))
    print("Best score:", round(best_score, 2))

    print(
        "Accepted for external evaluation:",
        accepted
    )

    print(
        "Training minutes:",
        round(report["training_minutes"], 2)
    )

    print("Original checkpoint integrity: PASS")
    print("Application unchanged.")
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
