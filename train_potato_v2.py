import csv
import json
import time
import random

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

from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"C:\AgroLens\AgroLens")

DATASET = ROOT / "potato_dataset_v2"

OUTPUT = ROOT / "final_models_v2" / "Potato"

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

CLASS_TO_INDEX = {
    name: i for i, name in enumerate(CLASSES)
}

NUM_CLASSES = len(CLASSES)

IMAGE_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 20
PATIENCE = 5
NUM_WORKERS = 2

SEED = 42

FEATURE_LR = 0.0001
CLASSIFIER_LR = 0.001
WEIGHT_DECAY = 0.0001

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

SOURCE_WEIGHTS = {
    "irish_potato": 1.0,
    "plantvillage": 0.5,
    "plantdoc": 2.0
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# DATASET
# ============================================================

def read_manifest(filename):

    path = DATASET / filename

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if not rows:

        raise RuntimeError(
            f"Empty manifest: {path}"
        )

    return rows


class PotatoDataset(Dataset):

    def __init__(self, rows, transform):

        self.rows = rows
        self.transform = transform

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        with Image.open(
            row["absolute_path"]
        ) as img:

            img = ImageOps.exif_transpose(
                img
            ).convert("RGB")

            image = self.transform(img)

        label = CLASS_TO_INDEX[row["class"]]

        return image, label


# ============================================================
# IMAGE TRANSFORMATIONS
# ============================================================

def get_transforms():

    train_transform = transforms.Compose([

        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.75, 1.0),
            ratio=(0.85, 1.15)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomVerticalFlip(
            p=0.3
        ),

        transforms.RandomRotation(20),

        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.20,
            hue=0.03
        ),

        transforms.RandomApply([
            transforms.GaussianBlur(
                kernel_size=3
            )
        ], p=0.1),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )

    ])

    eval_transform = transforms.Compose([

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )

    ])

    return train_transform, eval_transform


# ============================================================
# BALANCED SAMPLING
# ============================================================

def make_sampler(rows):

    raw_weights = []

    class_totals = Counter()

    for row in rows:

        weight = SOURCE_WEIGHTS.get(
            row["source"], 1.0
        )

        raw_weights.append(weight)

        class_totals[
            row["class"]
        ] += weight

    weights = [

        weight / class_totals[row["class"]]

        for row, weight in zip(
            rows, raw_weights
        )

    ]

    return WeightedRandomSampler(

        weights=torch.tensor(
            weights,
            dtype=torch.double
        ),

        num_samples=len(rows),

        replacement=True,

        generator=torch.Generator().manual_seed(
            SEED
        )

    )


def make_loader(
    rows,
    transform,
    training=False
):

    dataset = PotatoDataset(
        rows,
        transform
    )

    sampler = (
        make_sampler(rows)
        if training
        else None
    )

    return DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        sampler=sampler,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True,

        persistent_workers=NUM_WORKERS > 0

    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    targets,
    predictions
):

    matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    for actual, predicted in zip(
        targets, predictions
    ):

        matrix[actual, predicted] += 1

    total = int(matrix.sum())

    correct = int(
        np.trace(matrix)
    )

    accuracy = (
        correct / total
        if total else 0.0
    )

    precision_values = []
    recall_values = []
    f1_values = []

    class_metrics = {}

    for i, class_name in enumerate(CLASSES):

        tp = int(matrix[i, i])

        support = int(
            matrix[i, :].sum()
        )

        predicted_count = int(
            matrix[:, i].sum()
        )

        precision = (
            tp / predicted_count
            if predicted_count else 0.0
        )

        recall = (
            tp / support
            if support else 0.0
        )

        f1 = (

            2 * precision * recall
            / (precision + recall)

            if precision + recall > 0
            else 0.0

        )

        if support > 0:

            precision_values.append(
                precision
            )

            recall_values.append(
                recall
            )

            f1_values.append(f1)

        class_metrics[class_name] = {

            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "correct": tp

        }

    return {

        "accuracy": accuracy,

        "macro_precision": float(
            np.mean(precision_values)
        ) if precision_values else 0.0,

        "balanced_accuracy": float(
            np.mean(recall_values)
        ) if recall_values else 0.0,

        "macro_f1": float(
            np.mean(f1_values)
        ) if f1_values else 0.0,

        "correct": correct,

        "total": total,

        "class_metrics": class_metrics,

        "confusion_matrix": matrix.tolist()

    }


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device
):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        scaler.step(optimizer)
        scaler.update()

        predictions = logits.argmax(
            dim=1
        )

        total_loss += (
            loss.item() * labels.size(0)
        )

        total_correct += int(
            (predictions == labels).sum().item()
        )

        total_images += labels.size(0)

    return {

        "loss": total_loss / total_images,

        "accuracy":
            total_correct / total_images

    }


# ============================================================
# EVALUATION
# ============================================================

@torch.inference_mode()
def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    targets = []
    predictions = []

    total_loss = 0.0
    total_images = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        logits = model(images)

        loss = criterion(
            logits,
            labels
        )

        predicted = logits.argmax(
            dim=1
        )

        targets.extend(
            labels.cpu().tolist()
        )

        predictions.extend(
            predicted.cpu().tolist()
        )

        total_loss += (
            loss.item() * labels.size(0)
        )

        total_images += labels.size(0)

    metrics = calculate_metrics(
        targets,
        predictions
    )

    metrics["loss"] = (
        total_loss / total_images
    )

    return metrics


def print_metrics(title, metrics):

    print("\n" + title)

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

    print(
        f"Correct: {metrics['correct']}"
        f"/{metrics['total']}"
    )

    print("\nClass-wise recall:")

    for name, values in (
        metrics["class_metrics"].items()
    ):

        if values["support"] == 0:

            print(
                name,
                "| Not represented"
            )

            continue

        print(

            name,

            "|",

            f"{values['correct']}"
            f"/{values['support']}",

            f"({values['recall'] * 100:.2f}%)"

        )

    print("\nConfusion matrix:")

    for row in metrics[
        "confusion_matrix"
    ]:

        print(row)


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    set_seed()

    print("=" * 70)
    print("AGROLENS POTATO V2 TRAINING")
    print("=" * 70)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is unavailable."
        )

    device = torch.device("cuda")

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "PyTorch:",
        torch.__version__
    )

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    train_rows = read_manifest(
        "train.csv"
    )

    valid_rows = read_manifest(
        "valid.csv"
    )

    test_rows = read_manifest(
        "test.csv"
    )

    field_dev_rows = read_manifest(
        "field_dev.csv"
    )

    irish_valid_rows = [

        row for row in valid_rows

        if row["source"] == "irish_potato"

    ]

    controlled_valid_rows = [

        row for row in valid_rows

        if row["source"] == "plantvillage"

    ]

    irish_test_rows = [

        row for row in test_rows

        if row["source"] == "irish_potato"

    ]

    controlled_test_rows = [

        row for row in test_rows

        if row["source"] == "plantvillage"

    ]

    print("\nDATASET COUNTS")

    print("Training:", len(train_rows))

    print("Validation:", len(valid_rows))

    print("Testing:", len(test_rows))

    print(
        "Irish validation:",
        len(irish_valid_rows)
    )

    print(
        "Controlled validation:",
        len(controlled_valid_rows)
    )

    print(
        "Irish testing:",
        len(irish_test_rows)
    )

    print(
        "Controlled testing:",
        len(controlled_test_rows)
    )

    print(
        "PlantDoc development:",
        len(field_dev_rows)
    )

    for rows in [
        train_rows,
        irish_valid_rows,
        controlled_valid_rows,
        irish_test_rows,
        controlled_test_rows
    ]:

        if set(
            row["class"] for row in rows
        ) != set(CLASSES):

            raise RuntimeError(
                "A required class is missing."
            )

    train_transform, eval_transform = (
        get_transforms()
    )

    train_loader = make_loader(
        train_rows,
        train_transform,
        training=True
    )

    irish_valid_loader = make_loader(
        irish_valid_rows,
        eval_transform
    )

    controlled_valid_loader = make_loader(
        controlled_valid_rows,
        eval_transform
    )

    print("\nLoading pretrained EfficientNet-B0...")

    model = models.efficientnet_b0(

        weights=models.EfficientNet_B0_Weights.DEFAULT

    )

    input_features = (
        model.classifier[1].in_features
    )

    model.classifier[1] = nn.Linear(
        input_features,
        NUM_CLASSES
    )

    model = model.to(device)

    optimizer = torch.optim.AdamW(

        [

            {

                "params":
                    model.features.parameters(),

                "lr": FEATURE_LR

            },

            {

                "params":
                    model.classifier.parameters(),

                "lr": CLASSIFIER_LR

            }

        ],

        weight_decay=WEIGHT_DECAY

    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="max",

            factor=0.5,

            patience=2

        )
    )

    train_criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    eval_criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda"
    )

    OUTPUT.mkdir(
        parents=True
    )

    checkpoint_path = (
        OUTPUT / "best_model.pth"
    )

    history_path = (
        OUTPUT / "training_history.csv"
    )

    history_fields = [

        "epoch",

        "train_loss",

        "train_accuracy",

        "irish_valid_accuracy",

        "irish_valid_macro_f1",

        "controlled_valid_accuracy",

        "controlled_valid_macro_f1",

        "selection_score",

        "validation_loss",

        "feature_lr",

        "classifier_lr",

        "epoch_seconds"

    ]

    best_score = -1.0

    best_loss = float("inf")

    best_epoch = 0

    no_improvement = 0

    print("\nTRAINING CONFIGURATION")

    print("Architecture: EfficientNet-B0")

    print("Image size:", IMAGE_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("Maximum epochs:", MAX_EPOCHS)

    print("Early stopping patience:", PATIENCE)

    print("Mixed precision: Enabled")

    print(
        "Selection: 80% Irish macro F1"
        " + 20% controlled macro F1"
    )

    print("\nStarting training...\n")

    with history_path.open(

        "w",
        encoding="utf-8",
        newline=""

    ) as history_file:

        writer = csv.DictWriter(

            history_file,

            fieldnames=history_fields

        )

        writer.writeheader()

        for epoch in range(
            1, MAX_EPOCHS + 1
        ):

            epoch_start = time.time()

            train_metrics = train_one_epoch(

                model,

                train_loader,

                optimizer,

                train_criterion,

                scaler,

                device

            )

            irish_metrics = evaluate(

                model,

                irish_valid_loader,

                eval_criterion,

                device

            )

            controlled_metrics = evaluate(

                model,

                controlled_valid_loader,

                eval_criterion,

                device

            )

            selection_score = (

                0.80 * irish_metrics["macro_f1"]

                + 0.20 * controlled_metrics["macro_f1"]

            )

            validation_loss = (

                0.80 * irish_metrics["loss"]

                + 0.20 * controlled_metrics["loss"]

            )

            scheduler.step(
                selection_score
            )

            elapsed = (
                time.time() - epoch_start
            )

            improved = (

                selection_score > best_score + 0.0001

                or (

                    abs(
                        selection_score - best_score
                    ) <= 0.0001

                    and validation_loss
                    < best_loss - 0.0001

                )

            )

            if improved:

                best_score = selection_score

                best_loss = validation_loss

                best_epoch = epoch

                no_improvement = 0

                checkpoint = {

                    "architecture":
                        "efficientnet_b0",

                    "crop": "Potato",

                    "model_version":
                        "potato_v2",

                    "model_state_dict":
                        model.state_dict(),

                    "class_names":
                        CLASSES,

                    "num_classes":
                        NUM_CLASSES,

                    "image_size":
                        IMAGE_SIZE,

                    "mean": MEAN,

                    "std": STD,

                    "epoch": epoch,

                    "selection_score":
                        selection_score,

                    "validation_metrics": {

                        "irish_potato":
                            irish_metrics,

                        "plantvillage":
                            controlled_metrics

                    }

                }

                torch.save(
                    checkpoint,
                    checkpoint_path
                )

                status = "BEST MODEL SAVED"

            else:

                no_improvement += 1

                status = (

                    f"No improvement "
                    f"{no_improvement}/{PATIENCE}"

                )

            writer.writerow({

                "epoch": epoch,

                "train_loss":
                    train_metrics["loss"],

                "train_accuracy":
                    train_metrics["accuracy"],

                "irish_valid_accuracy":
                    irish_metrics["accuracy"],

                "irish_valid_macro_f1":
                    irish_metrics["macro_f1"],

                "controlled_valid_accuracy":
                    controlled_metrics["accuracy"],

                "controlled_valid_macro_f1":
                    controlled_metrics["macro_f1"],

                "selection_score":
                    selection_score,

                "validation_loss":
                    validation_loss,

                "feature_lr":
                    optimizer.param_groups[0]["lr"],

                "classifier_lr":
                    optimizer.param_groups[1]["lr"],

                "epoch_seconds":
                    elapsed

            })

            history_file.flush()

            print(

                f"Epoch {epoch:02d}/{MAX_EPOCHS} | "

                f"Train Acc "
                f"{train_metrics['accuracy'] * 100:.2f}% | "

                f"Irish Val Acc "
                f"{irish_metrics['accuracy'] * 100:.2f}% | "

                f"Irish F1 "
                f"{irish_metrics['macro_f1'] * 100:.2f}% | "

                f"Controlled F1 "
                f"{controlled_metrics['macro_f1'] * 100:.2f}% | "

                f"Score "
                f"{selection_score * 100:.2f}% | "

                f"{elapsed:.1f}s | "

                f"{status}",

                flush=True

            )

            if no_improvement >= PATIENCE:

                print(
                    "\nEarly stopping activated."
                )

                break

    print("\n" + "=" * 70)
    print("FINAL MODEL EVALUATION")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    checkpoint = torch.load(

        checkpoint_path,

        map_location=device,

        weights_only=True

    )

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    evaluation_sets = {

        "irish_validation":
            irish_valid_rows,

        "controlled_validation":
            controlled_valid_rows,

        "combined_validation":
            valid_rows,

        "irish_test":
            irish_test_rows,

        "controlled_test":
            controlled_test_rows,

        "combined_test":
            test_rows,

        "plantdoc_field_dev":
            field_dev_rows

    }

    results = {}

    for name, rows in (
        evaluation_sets.items()
    ):

        loader = make_loader(

            rows,

            eval_transform

        )

        metrics = evaluate(

            model,

            loader,

            eval_criterion,

            device

        )

        results[name] = metrics

        print_metrics(

            name.upper(),

            metrics

        )

        del loader

    total_minutes = (

        time.time() - start_time

    ) / 60

    summary = {

        "crop": "Potato",

        "model_version":
            "potato_v2",

        "architecture":
            "efficientnet_b0",

        "class_names":
            CLASSES,

        "best_epoch":
            best_epoch,

        "best_selection_score":
            best_score,

        "training_images":
            len(train_rows),

        "validation_images":
            len(valid_rows),

        "testing_images":
            len(test_rows),

        "field_dev_images":
            len(field_dev_rows),

        "training_minutes":
            total_minutes,

        "configuration": {

            "image_size":
                IMAGE_SIZE,

            "batch_size":
                BATCH_SIZE,

            "maximum_epochs":
                MAX_EPOCHS,

            "patience":
                PATIENCE,

            "feature_lr":
                FEATURE_LR,

            "classifier_lr":
                CLASSIFIER_LR,

            "weight_decay":
                WEIGHT_DECAY,

            "source_weights":
                SOURCE_WEIGHTS,

            "selection_weights": {

                "irish_potato": 0.8,

                "plantvillage": 0.2

            },

            "random_seed":
                SEED

        },

        "results":
            results

    }

    with (

        OUTPUT / "evaluation_results.json"

    ).open(

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    print(

        "Best selection score:",

        f"{best_score * 100:.2f}%"

    )

    print(

        "Irish test accuracy:",

        f"{results['irish_test']['accuracy'] * 100:.2f}%"

    )

    print(

        "Controlled test accuracy:",

        f"{results['controlled_test']['accuracy'] * 100:.2f}%"

    )

    print(

        "Combined test accuracy:",

        f"{results['combined_test']['accuracy'] * 100:.2f}%"

    )

    print(

        "PlantDoc field development accuracy:",

        f"{results['plantdoc_field_dev']['accuracy'] * 100:.2f}%"

    )

    print(

        "Total training time:",

        f"{total_minutes:.2f} minutes"

    )

    print("\nSaved model:", checkpoint_path)

    print("Training history:", history_path)

    print(

        "Evaluation report:",

        OUTPUT / "evaluation_results.json"

    )

    print("\nOriginal models preserved.")
    print("Original application preserved.")
    print("TRAINING COMPLETE")


if __name__ == "__main__":

    main()