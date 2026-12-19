import argparse
import csv
import json
import random
import time
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)

from torchvision import transforms
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

ROOT = Path(r"C:\AgroLens\AgroLens")
SPLITS = ROOT / "final_splits_v1"
OUTPUT = ROOT / "final_models_v1"

SEED = 42
IMAGE_SIZE = 224
FIELD_WEIGHT = 3.0
PATIENCE = 5

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_csv(path):
    with path.open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


class PlantDataset(Dataset):

    def __init__(self, rows, class_to_idx, transform):
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        with Image.open(row["absolute_path"]) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")

        image = self.transform(img)
        label = self.class_to_idx[row["class"]]

        return image, label


def get_transforms():

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.75, 1.0),
            ratio=(0.85, 1.15)
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.20,
            hue=0.03
        ),
        transforms.RandomApply([
            transforms.GaussianBlur(
                kernel_size=3,
                sigma=(0.1, 1.0)
            )
        ], p=0.10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    return train_transform, eval_transform


def make_sampler(rows):

    class_totals = Counter()

    for row in rows:

        weight = (
            FIELD_WEIGHT
            if row["source"] == "plantdoc"
            else 1.0
        )

        class_totals[row["class"]] += weight

    weights = []

    for row in rows:

        source_weight = (
            FIELD_WEIGHT
            if row["source"] == "plantdoc"
            else 1.0
        )

        weights.append(
            source_weight
            / class_totals[row["class"]]
        )

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(rows),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED)
    )


def create_model(num_classes):

    model = efficientnet_b0(
        weights=EfficientNet_B0_Weights.DEFAULT
    )

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


def calculate_metrics(confusion):

    confusion = confusion.astype(np.float64)

    tp = np.diag(confusion)
    actual = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros_like(tp),
        where=predicted > 0
    )

    recall = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp),
        where=actual > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0
    )

    present = actual > 0

    accuracy = (
        tp.sum() / max(confusion.sum(), 1)
    )

    macro_f1 = (
        f1[present].mean()
        if present.any()
        else 0.0
    )

    balanced_accuracy = (
        recall[present].mean()
        if present.any()
        else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": actual.astype(int).tolist()
    }


def evaluate(
    model,
    loader,
    criterion,
    device,
    num_classes
):

    model.eval()

    total_loss = 0.0
    total = 0

    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64,
        device=device
    )

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                device, non_blocking=True
            )

            labels = labels.to(
                device, non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            indices = (
                labels * num_classes + predictions
            )

            confusion += torch.bincount(
                indices,
                minlength=num_classes ** 2
            ).reshape(num_classes, num_classes)

            total_loss += (
                loss.item() * labels.size(0)
            )

            total += labels.size(0)

    matrix = confusion.cpu().numpy()
    metrics = calculate_metrics(matrix)

    metrics["loss"] = total_loss / max(total, 1)
    metrics["confusion_matrix"] = matrix.tolist()

    return metrics


def print_metrics(name, metrics, class_names):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy'] * 100:.2f}%"
    )

    print("\nPer-class results:")

    for i, name in enumerate(class_names):

        support = metrics["support"][i]

        if support == 0:
            print(f"{name}: NOT TESTED")
            continue

        print(
            f"{name:40} "
            f"Recall: {metrics['recall'][i]*100:6.2f}% "
            f"F1: {metrics['f1'][i]*100:6.2f}% "
            f"N={support}"
        )


def train_crop(crop, epochs, batch_size, workers):

    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    device = torch.device("cuda")

    crop_dir = SPLITS / crop
    model_dir = OUTPUT / crop

    if model_dir.exists():
        raise RuntimeError(
            f"Model folder already exists: {model_dir}\n"
            "Stopping to protect existing results."
        )

    train_rows = read_csv(crop_dir / "train.csv")
    valid_rows = read_csv(crop_dir / "valid.csv")
    test_rows = read_csv(crop_dir / "test.csv")
    field_rows = read_csv(crop_dir / "field_dev.csv")

    class_names = sorted({
        row["class"] for row in train_rows
    })

    class_to_idx = {
        name: i
        for i, name in enumerate(class_names)
    }

    num_classes = len(class_names)

    train_transform, eval_transform = get_transforms()

    train_dataset = PlantDataset(
        train_rows,
        class_to_idx,
        train_transform
    )

    valid_dataset = PlantDataset(
        valid_rows,
        class_to_idx,
        eval_transform
    )

    sampler = make_sampler(train_rows)

    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": workers > 0
    }

    train_loader = DataLoader(
        train_dataset,
        sampler=sampler,
        **loader_options
    )

    valid_loader = DataLoader(
        valid_dataset,
        shuffle=False,
        **loader_options
    )

    model = create_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    optimizer = torch.optim.AdamW([
        {
            "params": model.features.parameters(),
            "lr": 0.0001
        },
        {
            "params": model.classifier.parameters(),
            "lr": 0.001
        }
    ], weight_decay=0.0001)

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2
        )
    )

    scaler = torch.amp.GradScaler("cuda")

    model_dir.mkdir(parents=True)

    checkpoint_path = model_dir / "best_model.pth"
    history_path = model_dir / "training_history.csv"

    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    start = time.time()

    print("=" * 65)
    print(f"AGROLENS {crop.upper()} CLASSIFIER")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Architecture: EfficientNet-B0")
    print("Classes:", class_names)
    print("Training images:", len(train_rows))
    print("Validation images:", len(valid_rows))
    print("Test images:", len(test_rows))
    print("Field development images:", len(field_rows))
    print("Batch size:", batch_size)
    print("Maximum epochs:", epochs)
    print("Field sampling multiplier:", FIELD_WEIGHT)
    print("Output:", model_dir)

    print("\nTraining class distribution:")

    for name, count in sorted(
        Counter(r["class"] for r in train_rows).items()
    ):
        print(f"{name}: {count}")

    history_fields = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "valid_loss",
        "valid_accuracy",
        "valid_macro_f1",
        "valid_balanced_accuracy",
        "epoch_seconds"
    ]

    with history_path.open(
        "w", encoding="utf-8", newline=""
    ) as history_file:

        writer = csv.DictWriter(
            history_file,
            fieldnames=history_fields
        )

        writer.writeheader()

        for epoch in range(1, epochs + 1):

            epoch_start = time.time()

            model.train()

            running_loss = 0.0
            correct = 0
            total = 0

            for step, (images, labels) in enumerate(
                train_loader, start=1
            ):

                images = images.to(
                    device, non_blocking=True
                )

                labels = labels.to(
                    device, non_blocking=True
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = model(images)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                scaler.step(optimizer)
                scaler.update()

                running_loss += (
                    loss.item() * labels.size(0)
                )

                correct += (
                    logits.argmax(dim=1) == labels
                ).sum().item()

                total += labels.size(0)

                if step % 100 == 0:

                    print(
                        f"Epoch {epoch}/{epochs} | "
                        f"Batch {step}/{len(train_loader)}",
                        flush=True
                    )

            train_loss = running_loss / total
            train_accuracy = correct / total

            valid_metrics = evaluate(
                model,
                valid_loader,
                criterion,
                device,
                num_classes
            )

            valid_f1 = valid_metrics["macro_f1"]

            scheduler.step(valid_f1)

            elapsed = time.time() - epoch_start

            print(
                f"\nEpoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy*100:.2f}% | "
                f"Val Acc: "
                f"{valid_metrics['accuracy']*100:.2f}% | "
                f"Val F1: {valid_f1*100:.2f}% | "
                f"Time: {elapsed:.1f}s",
                flush=True
            )

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "valid_loss": valid_metrics["loss"],
                "valid_accuracy":
                    valid_metrics["accuracy"],
                "valid_macro_f1": valid_f1,
                "valid_balanced_accuracy":
                    valid_metrics["balanced_accuracy"],
                "epoch_seconds": elapsed
            })

            history_file.flush()

            if valid_f1 > best_f1 + 0.0001:

                best_f1 = valid_f1
                best_epoch = epoch
                stale_epochs = 0

                torch.save({
                    "architecture": "efficientnet_b0",
                    "crop": crop,
                    "model_state_dict":
                        model.state_dict(),
                    "class_names": class_names,
                    "num_classes": num_classes,
                    "image_size": IMAGE_SIZE,
                    "mean": MEAN,
                    "std": STD,
                    "epoch": epoch,
                    "validation_metrics":
                        valid_metrics
                }, checkpoint_path)

                print(
                    "BEST CHECKPOINT SAVED",
                    flush=True
                )

            else:

                stale_epochs += 1

                print(
                    f"No improvement: "
                    f"{stale_epochs}/{PATIENCE}"
                )

            if stale_epochs >= PATIENCE:

                print("EARLY STOPPING")
                break

    print("\nLoading best checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    results = {
        "crop": crop,
        "architecture": "efficientnet_b0",
        "class_names": class_names,
        "best_epoch": best_epoch,
        "validation":
            checkpoint["validation_metrics"]
    }

    print_metrics(
        "BEST VALIDATION RESULTS",
        results["validation"],
        class_names
    )

    # Evaluate held-out PlantVillage images.
    test_dataset = PlantDataset(
        test_rows,
        class_to_idx,
        eval_transform
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options
    )

    results["test"] = evaluate(
        model,
        test_loader,
        criterion,
        device,
        num_classes
    )

    print_metrics(
        "HELD-OUT PLANTVILLAGE TEST",
        results["test"],
        class_names
    )

    # Evaluate PlantDoc development images.
    if field_rows:

        field_dataset = PlantDataset(
            field_rows,
            class_to_idx,
            eval_transform
        )

        field_loader = DataLoader(
            field_dataset,
            shuffle=False,
            **loader_options
        )

        results["field_dev"] = evaluate(
            model,
            field_loader,
            criterion,
            device,
            num_classes
        )

        print_metrics(
            "PLANTDOC FIELD DEVELOPMENT TEST",
            results["field_dev"],
            class_names
        )

    results["training_minutes"] = (
        time.time() - start
    ) / 60

    with (model_dir / "evaluation_results.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)

    print("Crop:", crop)
    print("Best epoch:", best_epoch)
    print(f"Best validation F1: {best_f1*100:.2f}%")

    print(
        f"Total time: "
        f"{results['training_minutes']:.2f} minutes"
    )

    print("Checkpoint:", checkpoint_path)
    print("Results:", model_dir / "evaluation_results.json")
    print("=" * 65)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--crop",
        required=True,
        choices=["Potato", "Corn", "Apple", "Tomato"]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2
    )

    args = parser.parse_args()

    train_crop(
        args.crop,
        args.epochs,
        args.batch_size,
        args.workers
    )


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()