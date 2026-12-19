
import csv
import json
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np

from PIL import Image, ImageOps

import torch
from torch import nn
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)

from torchvision import models, transforms


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(r"C:\AgroLens\AgroLens")

DATASET = ROOT / "potato_dataset_v3"

BASE_MODEL = (
    ROOT / "final_models_v2"
    / "Potato" / "best_model.pth"
)

OUTPUT = (
    ROOT / "final_models_v3" / "Potato"
)

GOOGLE_DEV = (
    ROOT / "final_independent_test"
)

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

CLASS_TO_INDEX = {
    name: i
    for i, name in enumerate(CLASSES)
}

NUM_CLASSES = len(CLASSES)

IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

SEED = 42

BATCH_SIZE = 32
NUM_WORKERS = 2

MAX_EPOCHS = 8
PATIENCE = 3

FEATURE_LR = 1e-5
CLASSIFIER_LR = 1e-4

WEIGHT_DECAY = 1e-4

SOURCE_WEIGHTS = {
    "irish_potato": 1.0,
    "plantvillage": 0.5,
    "plantdoc": 2.0,
    "targeted_healthy": 30.0
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff", ".jfif"
}


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================================================
# DATA LOADING
# ==================================================

def read_manifest(filename):

    path = DATASET / filename

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def load_google_development():

    rows = []

    for class_name in CLASSES:

        folder = GOOGLE_DEV / class_name

        if not folder.is_dir():

            raise FileNotFoundError(folder)

        for path in sorted(folder.iterdir()):

            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            rows.append({

                "absolute_path": str(path),

                "class": class_name,

                "source": "google_development"

            })

    counts = Counter(
        row["class"] for row in rows
    )

    expected = {
        CLASSES[0]: 10,
        CLASSES[1]: 10,
        CLASSES[2]: 9
    }

    if dict(counts) != expected:

        raise ValueError(
            f"Unexpected Google counts: {counts}"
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

        path = row["absolute_path"]

        with Image.open(path) as img:

            image = ImageOps.exif_transpose(
                img
            ).convert("RGB")

        image = self.transform(image)

        label = CLASS_TO_INDEX[
            row["class"]
        ]

        return image, label


# ==================================================
# IMAGE TRANSFORMS
# ==================================================

def make_transforms():

    train_transform = transforms.Compose([

        transforms.RandomResizedCrop(

            IMAGE_SIZE,

            scale=(0.80, 1.0),

            ratio=(0.85, 1.15)

        ),

        transforms.RandomHorizontalFlip(),

        transforms.RandomVerticalFlip(p=0.2),

        transforms.RandomRotation(15),

        transforms.ColorJitter(

            brightness=0.20,

            contrast=0.20,

            saturation=0.15,

            hue=0.02

        ),

        transforms.RandomApply(

            [
                transforms.GaussianBlur(
                    kernel_size=3
                )
            ],

            p=0.1

        ),

        transforms.ToTensor(),

        transforms.Normalize(MEAN, STD)

    ])

    eval_transform = transforms.Compose([

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(MEAN, STD)

    ])

    return train_transform, eval_transform


# ==================================================
# CLASS AND SOURCE BALANCED SAMPLING
# ==================================================

def make_sampler(rows):

    class_weight_totals = Counter()

    for row in rows:

        source_weight = SOURCE_WEIGHTS[
            row["source"]
        ]

        class_weight_totals[
            row["class"]
        ] += source_weight

    weights = []

    expected_sources = Counter()

    for row in rows:

        weight = (

            SOURCE_WEIGHTS[row["source"]]

            / class_weight_totals[row["class"]]

        )

        weights.append(weight)

        expected_sources[
            row["source"]
        ] += weight

    total_weight = sum(weights)

    print("\nEXPECTED SAMPLING DISTRIBUTION")

    for source, weight in sorted(
        expected_sources.items()
    ):

        probability = weight / total_weight

        expected_count = (
            probability * len(rows)
        )

        print(

            f"{source:25s}"

            f"{probability * 100:7.2f}%"

            f" | {expected_count:7.1f}"

            f" samples/epoch"

        )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return WeightedRandomSampler(

        weights=torch.tensor(
            weights,
            dtype=torch.double
        ),

        num_samples=len(rows),

        replacement=True,

        generator=generator

    )


def make_loader(
    rows,
    transform,
    sampler=None
):

    dataset = PotatoDataset(
        rows,
        transform
    )

    return DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        sampler=sampler,

        num_workers=NUM_WORKERS,

        pin_memory=True,

        persistent_workers=(
            NUM_WORKERS > 0
        )

    )


# ==================================================
# METRICS
# ==================================================

def calculate_metrics(
    actual,
    predicted,
    loss
):

    matrix = np.zeros(

        (NUM_CLASSES, NUM_CLASSES),

        dtype=np.int64

    )

    for a, p in zip(actual, predicted):

        matrix[a, p] += 1

    class_metrics = {}

    recalls = []
    precisions = []
    f1_scores = []

    for i, class_name in enumerate(CLASSES):

        tp = int(matrix[i, i])

        support = int(matrix[i, :].sum())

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

            if precision + recall else 0.0

        )

        class_metrics[class_name] = {

            "correct": tp,

            "support": support,

            "precision": precision,

            "recall": recall,

            "f1": f1

        }

        if support:

            recalls.append(recall)
            precisions.append(precision)
            f1_scores.append(f1)

    correct = int(np.trace(matrix))

    total = int(matrix.sum())

    return {

        "accuracy": (
            correct / total if total else 0.0
        ),

        "balanced_accuracy": float(
            np.mean(recalls)
        ) if recalls else 0.0,

        "macro_precision": float(
            np.mean(precisions)
        ) if precisions else 0.0,

        "macro_f1": float(
            np.mean(f1_scores)
        ) if f1_scores else 0.0,

        "correct": correct,

        "total": total,

        "loss": float(loss),

        "class_metrics": class_metrics,

        "confusion_matrix": matrix.tolist()

    }


# ==================================================
# MODEL EVALUATION
# ==================================================

@torch.inference_mode()
def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    actual = []
    predicted = []

    running_loss = 0.0
    total = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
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

        predictions = logits.argmax(dim=1)

        actual.extend(
            labels.cpu().tolist()
        )

        predicted.extend(
            predictions.cpu().tolist()
        )

        running_loss += (
            loss.item() * labels.size(0)
        )

        total += labels.size(0)

    return calculate_metrics(

        actual,

        predicted,

        running_loss / total

    )


def evaluate_validation(
    model,
    loaders,
    criterion,
    device
):

    return {

        name: evaluate(

            model,

            loaders[name],

            criterion,

            device

        )

        for name in [

            "irish_validation",

            "controlled_validation",

            "plantdoc_field_dev",

            "google_development"

        ]

    }


# ==================================================
# CHECKPOINT SELECTION
# ==================================================

def selection_score(results):

    return (

        0.50 * results[
            "google_development"
        ]["macro_f1"]

        + 0.20 * results[
            "plantdoc_field_dev"
        ]["macro_f1"]

        + 0.20 * results[
            "irish_validation"
        ]["macro_f1"]

        + 0.10 * results[
            "controlled_validation"
        ]["macro_f1"]

    )


def passes_safeguards(
    results,
    baseline
):

    google = results[
        "google_development"
    ]

    base_google = baseline[
        "google_development"
    ]

    healthy = google[
        "class_metrics"
    ][CLASSES[1]]["correct"]

    base_healthy = base_google[
        "class_metrics"
    ][CLASSES[1]]["correct"]

    disease_correct = sum(

        google["class_metrics"][name][
            "correct"
        ]

        for name in [CLASSES[0], CLASSES[2]]

    )

    base_disease_correct = sum(

        base_google["class_metrics"][name][
            "correct"
        ]

        for name in [CLASSES[0], CLASSES[2]]

    )

    reasons = []

    if healthy <= base_healthy:

        reasons.append(
            "Healthy recognition did not improve"
        )

    if disease_correct < base_disease_correct - 2:

        reasons.append(
            "Too many disease predictions lost"
        )

    if google["correct"] <= base_google["correct"]:

        reasons.append(
            "Google overall accuracy did not improve"
        )

    if google["macro_f1"] <= base_google["macro_f1"]:

        reasons.append(
            "Google macro F1 did not improve"
        )

    for name in [

        "irish_validation",

        "controlled_validation"

    ]:

        if (

            results[name]["macro_f1"]

            < baseline[name]["macro_f1"] - 0.05

        ):

            reasons.append(
                f"{name} dropped by over 5 points"
            )

    return len(reasons) == 0, reasons


# ==================================================
# TRAINING
# ==================================================

def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device
):

    model.train()

    # Preserve existing BatchNorm running
    # statistics during targeted fine-tuning.

    for module in model.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm
        ):

            module.eval()

    total = 0
    correct = 0

    running_loss = 0.0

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

        running_loss += (
            loss.item() * labels.size(0)
        )

        correct += (

            logits.argmax(dim=1) == labels

        ).sum().item()

        total += labels.size(0)

    return {

        "loss": running_loss / total,

        "accuracy": correct / total

    }


# ==================================================
# SAVE RESULTS
# ==================================================

def save_json(path, data):

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2
        )


def save_history(history):

    if not history:
        return

    with (
        OUTPUT / "training_history.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(
                history[0].keys()
            )

        )

        writer.writeheader()

        writer.writerows(history)


def save_checkpoint(
    model,
    epoch,
    score,
    results
):

    checkpoint = {

        "architecture": "efficientnet_b0",

        "crop": "Potato",

        "model_version": "V3",

        "model_state_dict": {

            key: value.detach().cpu()

            for key, value in
            model.state_dict().items()

        },

        "class_names": CLASSES,

        "num_classes": NUM_CLASSES,

        "image_size": IMAGE_SIZE,

        "mean": MEAN,

        "std": STD,

        "epoch": epoch,

        "selection_score": score,

        "validation_metrics": results,

        "base_checkpoint": str(BASE_MODEL),

        "source_weights": SOURCE_WEIGHTS

    }

    temporary = OUTPUT / "best_model.tmp"

    torch.save(
        checkpoint,
        temporary
    )

    temporary.replace(
        OUTPUT / "best_model.pth"
    )


def print_metrics(name, metrics):

    print(f"\n{name}")

    print(

        f"Accuracy: "

        f"{metrics['accuracy'] * 100:.2f}%"

        f" ({metrics['correct']}"

        f"/{metrics['total']})"

    )

    print(

        f"Macro F1: "

        f"{metrics['macro_f1'] * 100:.2f}%"

    )

    print(

        f"Balanced accuracy: "

        f"{metrics['balanced_accuracy'] * 100:.2f}%"

    )

    for class_name in CLASSES:

        values = metrics[
            "class_metrics"
        ][class_name]

        if not values["support"]:
            continue

        short_name = class_name.replace(
            "Potato___", ""
        )

        print(

            f"  {short_name:15s}"

            f"{values['correct']}"

            f"/{values['support']}"

        )

    print("Confusion matrix:")

    for row in metrics["confusion_matrix"]:

        print(row)


# ==================================================
# MAIN
# ==================================================

def main():

    start = time.perf_counter()

    print("=" * 75)
    print("AGROLENS POTATO V3 TARGETED FINE-TUNING")
    print("=" * 75)

    set_seed()

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    if not BASE_MODEL.is_file():

        raise FileNotFoundError(BASE_MODEL)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable. Training stopped."
        )

    device = torch.device("cuda")

    print("\nGPU:", torch.cuda.get_device_name(0))

    print("Base checkpoint:", BASE_MODEL)

    train_rows = read_manifest("train.csv")

    valid_rows = read_manifest("valid.csv")

    test_rows = read_manifest("test.csv")

    field_rows = read_manifest("field_dev.csv")

    google_rows = load_google_development()

    expected = {

        "train": 7931,

        "valid": 1115,

        "test": 1115,

        "field": 14,

        "google": 29

    }

    actual = {

        "train": len(train_rows),

        "valid": len(valid_rows),

        "test": len(test_rows),

        "field": len(field_rows),

        "google": len(google_rows)

    }

    if actual != expected:

        raise ValueError(
            f"Unexpected dataset counts: {actual}"
        )

    targeted_count = sum(

        row["source"] == "targeted_healthy"

        for row in train_rows

    )

    if targeted_count != 23:

        raise ValueError(
            f"Expected 23 targeted images, "
            f"found {targeted_count}"
        )

    print("\nDATASET COUNTS")

    for name, count in actual.items():

        print(f"{name:15s}: {count:,}")

    print("Targeted healthy:", targeted_count)

    train_transform, eval_transform = (
        make_transforms()
    )

    sampler = make_sampler(train_rows)

    train_loader = make_loader(

        train_rows,

        train_transform,

        sampler=sampler

    )

    irish_valid = [

        row for row in valid_rows

        if row["source"] == "irish_potato"

    ]

    controlled_valid = [

        row for row in valid_rows

        if row["source"] == "plantvillage"

    ]

    irish_test = [

        row for row in test_rows

        if row["source"] == "irish_potato"

    ]

    controlled_test = [

        row for row in test_rows

        if row["source"] == "plantvillage"

    ]

    if (

        len(irish_valid) != 900

        or len(controlled_valid) != 215

        or len(irish_test) != 900

        or len(controlled_test) != 215

    ):

        raise ValueError(
            "Unexpected source-specific split counts"
        )

    loaders = {

        "irish_validation": make_loader(

            irish_valid,
            eval_transform

        ),

        "controlled_validation": make_loader(

            controlled_valid,
            eval_transform

        ),

        "plantdoc_field_dev": make_loader(

            field_rows,
            eval_transform

        ),

        "google_development": make_loader(

            google_rows,
            eval_transform

        )

    }

    checkpoint = torch.load(

        BASE_MODEL,

        map_location="cpu",

        weights_only=True

    )

    if checkpoint["class_names"] != CLASSES:

        raise ValueError(
            "Checkpoint class order mismatch"
        )

    if checkpoint["architecture"] != "efficientnet_b0":

        raise ValueError(
            "Unexpected model architecture"
        )

    if checkpoint["image_size"] != IMAGE_SIZE:

        raise ValueError(
            "Unexpected checkpoint image size"
        )

    if (

        list(checkpoint["mean"]) != MEAN

        or list(checkpoint["std"]) != STD

    ):

        raise ValueError(
            "Checkpoint normalization mismatch"
        )

    model = models.efficientnet_b0(
        weights=None
    )

    model.classifier[1] = nn.Linear(

        model.classifier[1].in_features,

        NUM_CLASSES

    )

    model.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True

    )

    model.to(device)

    del checkpoint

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

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    scaler = torch.amp.GradScaler("cuda")

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="max",

            factor=0.5,

            patience=1

        )
    )

    OUTPUT.mkdir(parents=True)

    print("\n" + "=" * 75)
    print("V2 BASELINE EVALUATION")
    print("=" * 75)

    baseline = evaluate_validation(

        model,

        loaders,

        criterion,

        device

    )

    baseline_score = selection_score(
        baseline
    )

    for name, metrics in baseline.items():

        print_metrics(name, metrics)

    save_json(

        OUTPUT / "v2_baseline.json",

        baseline

    )

    print(

        f"\nBaseline selection score: "

        f"{baseline_score * 100:.2f}%"

    )

    best_score = baseline_score

    best_epoch = None

    epochs_without_improvement = 0

    history = []

    print("\n" + "=" * 75)
    print("STARTING TARGETED FINE-TUNING")
    print("=" * 75)

    for epoch in range(
        1, MAX_EPOCHS + 1
    ):

        epoch_start = time.perf_counter()

        train_result = train_epoch(

            model,

            train_loader,

            criterion,

            optimizer,

            scaler,

            device

        )

        results = evaluate_validation(

            model,

            loaders,

            criterion,

            device

        )

        score = selection_score(results)

        passed, reasons = passes_safeguards(

            results,

            baseline

        )

        google = results[
            "google_development"
        ]

        early = google[
            "class_metrics"
        ][CLASSES[0]]["correct"]

        healthy = google[
            "class_metrics"
        ][CLASSES[1]]["correct"]

        late = google[
            "class_metrics"
        ][CLASSES[2]]["correct"]

        improved = (

            passed

            and score > best_score + 0.0001

        )

        if improved:

            best_score = score
            best_epoch = epoch

            epochs_without_improvement = 0

            save_checkpoint(

                model,

                epoch,

                score,

                results

            )

            status = "CHECKPOINT SAVED"

        else:

            epochs_without_improvement += 1

            status = "NOT SAVED"

        scheduler.step(score)

        seconds = (
            time.perf_counter()
            - epoch_start
        )

        print(

            f"\nEpoch {epoch}/{MAX_EPOCHS}"

            f" | {seconds:.1f}s"

        )

        print(

            f"Train accuracy: "

            f"{train_result['accuracy'] * 100:.2f}%"

        )

        print(

            f"Irish validation F1: "

            f"{results['irish_validation']['macro_f1'] * 100:.2f}%"

        )

        print(

            f"Controlled validation F1: "

            f"{results['controlled_validation']['macro_f1'] * 100:.2f}%"

        )

        print(

            f"PlantDoc field F1: "

            f"{results['plantdoc_field_dev']['macro_f1'] * 100:.2f}%"

        )

        print(

            f"Google accuracy: "

            f"{google['accuracy'] * 100:.2f}%"

        )

        print(

            f"Google Early: {early}/10"

            f" | Healthy: {healthy}/10"

            f" | Late: {late}/9"

        )

        print(

            f"Google macro F1: "

            f"{google['macro_f1'] * 100:.2f}%"

        )

        print(

            f"Selection score: "

            f"{score * 100:.2f}%"

        )

        print("Status:", status)

        if reasons:

            for reason in reasons:

                print("  Safeguard:", reason)

        elif not improved:

            print(
                "  Selection score did not improve"
            )

        history.append({

            "epoch": epoch,

            "train_loss":
                train_result["loss"],

            "train_accuracy":
                train_result["accuracy"],

            "irish_validation_f1":
                results[
                    "irish_validation"
                ]["macro_f1"],

            "controlled_validation_f1":
                results[
                    "controlled_validation"
                ]["macro_f1"],

            "plantdoc_field_f1":
                results[
                    "plantdoc_field_dev"
                ]["macro_f1"],

            "google_accuracy":
                google["accuracy"],

            "google_macro_f1":
                google["macro_f1"],

            "google_early_correct": early,

            "google_healthy_correct": healthy,

            "google_late_correct": late,

            "selection_score": score,

            "safeguards_passed": passed,

            "checkpoint_saved": improved,

            "rejection_reasons":
                "; ".join(reasons),

            "epoch_seconds": seconds

        })

        save_history(history)

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    print("\n" + "=" * 75)
    print("FINAL V3 TRAINING SUMMARY")
    print("=" * 75)

    if best_epoch is None:

        print(
            "No V3 checkpoint met the safeguards."
        )

        print(
            "Potato V2 remains the preferred candidate."
        )

        save_json(

            OUTPUT / "evaluation_results.json",

            {

                "accepted": False,

                "reason":
                    "No checkpoint met selection safeguards",

                "baseline": baseline,

                "baseline_selection_score":
                    baseline_score,

                "epochs_completed":
                    len(history),

                "training_minutes": (

                    time.perf_counter() - start

                ) / 60

            }

        )

    else:

        best = torch.load(

            OUTPUT / "best_model.pth",

            map_location="cpu",

            weights_only=True

        )

        model.load_state_dict(
            best["model_state_dict"]
        )

        model.to(device)

        del best

        final_results = evaluate_validation(

            model,

            loaders,

            criterion,

            device

        )

        final_results["irish_test"] = evaluate(

            model,

            make_loader(
                irish_test,
                eval_transform
            ),

            criterion,

            device

        )

        final_results["controlled_test"] = evaluate(

            model,

            make_loader(
                controlled_test,
                eval_transform
            ),

            criterion,

            device

        )

        final_results["combined_test"] = evaluate(

            model,

            make_loader(
                test_rows,
                eval_transform
            ),

            criterion,

            device

        )

        print("Accepted checkpoint epoch:", best_epoch)

        print(

            f"Baseline selection score: "

            f"{baseline_score * 100:.2f}%"

        )

        print(

            f"Best V3 selection score: "

            f"{best_score * 100:.2f}%"

        )

        for name, metrics in final_results.items():

            print_metrics(name, metrics)

        print("\n" + "=" * 75)
        print("V2 VS V3 GOOGLE DEVELOPMENT COMPARISON")
        print("=" * 75)

        old = baseline["google_development"]

        new = final_results["google_development"]

        print(

            f"{'Class':20s}"

            f"{'V2':>12s}"

            f"{'V3':>12s}"

        )

        for class_name in CLASSES:

            a = old["class_metrics"][class_name]

            b = new["class_metrics"][class_name]

            short_name = class_name.replace(
                "Potato___", ""
            )

            old_count = (
                f"{a['correct']}/{a['support']}"
            )

            new_count = (
                f"{b['correct']}/{b['support']}"
            )

            print(

                f"{short_name:20s}"

                f"{old_count:>12s}"

                f"{new_count:>12s}"

            )

        print(

            f"V2 accuracy: "

            f"{old['accuracy'] * 100:.2f}%"

        )

        print(

            f"V3 accuracy: "

            f"{new['accuracy'] * 100:.2f}%"

        )

        save_json(

            OUTPUT / "evaluation_results.json",

            {

                "accepted": True,

                "architecture": "efficientnet_b0",

                "crop": "Potato",

                "model_version": "V3",

                "best_epoch": best_epoch,

                "baseline": baseline,

                "baseline_selection_score":
                    baseline_score,

                "best_selection_score":
                    best_score,

                "results": final_results,

                "epochs_completed":
                    len(history),

                "training_minutes": (

                    time.perf_counter() - start

                ) / 60

            }

        )

        print(

            "\nGoogle development was used "

            "for checkpoint selection."

        )

        print(

            "Fresh external testing is required "

            "before deployment."

        )

    minutes = (
        time.perf_counter() - start
    ) / 60

    print(f"\nTraining time: {minutes:.2f} minutes")

    print("Output folder:", OUTPUT)

    print("\nAll previous checkpoints preserved.")
    print("All original datasets preserved.")
    print("Original application preserved.")

    print("\nPOTATO V3 TRAINING COMPLETE")


if __name__ == "__main__":

    main()
