
import csv
import json
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from torchvision import models, transforms
from torch.utils.data import WeightedRandomSampler

import train_apple_v2 as common


ROOT = Path(__file__).resolve().parent

DATA = ROOT / "tomato_dataset_v2"

BASE = (
    ROOT / "final_models_v1"
    / "Tomato" / "best_model.pth"
)

OUTPUT = ROOT / "final_models_v2" / "Tomato"

SEED = 42
MAX_EPOCHS = 5
PATIENCE = 2
SAMPLES_PER_EPOCH = 6000

DEVICE = common.DEVICE

CLASSES = [
    "Tomato___Bacterial_Spot",
    "Tomato___Early_Blight",
    "Tomato___Healthy",
    "Tomato___Late_Blight",
    "Tomato___Leaf_Mold",
    "Tomato___Mosaic_Virus",
    "Tomato___Septoria_Leaf_Spot",
    "Tomato___Spider_Mites",
    "Tomato___Target_Spot",
    "Tomato___Yellow_Leaf_Curl_Virus",
]

NEW_SOURCE = "tomato_2025"

EXPECTED_COUNTS = {
    "train": 15523,
    "valid": 1813,
    "test": 1813,
    "field_dev": 63,
    "field_valid": 48,
    "field_test": 52,
}

SELECTION_SPLITS = [
    "valid",
    "field_valid",
    "field_dev",
]


def read_csv(name):
    with (DATA / f"{name}.csv").open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def is_new(row):
    return row.get("label_status") == (
        "corroborated_experimental_mapping"
    )


def make_sampler(rows):
    groups = []

    for row in rows:
        if is_new(row):
            source = "new_field"
        else:
            source = row["source"].lower()

        groups.append(
            (row["class"], source)
        )

    counts = Counter(groups)
    weights = []

    for row, key in zip(rows, groups):
        class_name, source = key

        if source == "new_field":
            count = counts[key]

            # Avoid excessively repeating tiny datasets.
            if count < 5:
                source_weight = 0.15
            elif count < 20:
                source_weight = 1.5
            else:
                source_weight = 3.0

        elif "plantdoc" in source:
            source_weight = 2.0

        else:
            source_weight = 1.0

        weights.append(
            source_weight / counts[key]
        )

    class_totals = Counter()

    for row, weight in zip(rows, weights):
        class_totals[row["class"]] += weight

    weights = [
        weight / class_totals[row["class"]]
        for row, weight in zip(rows, weights)
    ]

    total_weight = sum(weights)

    expected_new_draws = (
        sum(
            weight
            for row, weight in zip(rows, weights)
            if is_new(row)
        )
        / total_weight
        * SAMPLES_PER_EPOCH
    )

    print(
        "Expected new field draws per epoch:",
        round(expected_new_draws)
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return WeightedRandomSampler(
        weights,
        num_samples=SAMPLES_PER_EPOCH,
        replacement=True,
        generator=generator
    )


def selection_score(metrics):
    return (
        0.50 * metrics["field_valid"]["macro_f1"]
        + 0.30 * metrics["field_dev"]["macro_f1"]
        + 0.20 * metrics["valid"]["macro_f1"]
    )


def passes_safeguards(candidate, baseline):
    reasons = []

    if (
        candidate["field_valid"]["macro_f1"]
        <= baseline["field_valid"]["macro_f1"]
    ):
        reasons.append(
            "New field macro F1 did not improve"
        )

    if (
        candidate["valid"]["macro_f1"]
        < baseline["valid"]["macro_f1"] - 5.0
    ):
        reasons.append(
            "Original validation F1 degraded"
        )

    if (
        candidate["field_dev"]["correct"]
        < baseline["field_dev"]["correct"] - 3
    ):
        reasons.append(
            "PlantDoc development performance degraded"
        )

    for name in CLASSES:
        old_recall = baseline["valid"][
            "class_metrics"
        ][name]["recall"]

        new_recall = candidate["valid"][
            "class_metrics"
        ][name]["recall"]

        if new_recall < old_recall - 10.0:
            reasons.append(
                f"Original recall degraded: {name}"
            )

    return not reasons, reasons


def save_json(path, data):
    with path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(data, file, indent=4)


def print_class_comparison(old, new):
    print("\nFIELD TEST PER-CLASS RESULTS")
    print("-" * 75)

    for name in CLASSES:
        a = old["class_metrics"][name]
        b = new["class_metrics"][name]

        if a["total"] == 0:
            print(
                f"{name:42s} Not represented"
            )
        else:
            print(
                f"{name:42s} "
                f"V1={a['correct']}/{a['total']} "
                f"V2={b['correct']}/{b['total']}"
            )


def main():
    common.set_seed()
    start = time.time()

    print("=" * 70)
    print("AGROLENS TOMATO V2 FIELD FINE-TUNING")
    print("=" * 70)
    print("Device:", DEVICE)

    if DEVICE.type != "cuda":
        raise RuntimeError(
            "CUDA unavailable. Training stopped."
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    if not BASE.is_file():
        raise FileNotFoundError(BASE)

    original_sha = common.sha256(BASE)

    checkpoint = torch.load(
        BASE,
        map_location="cpu",
        weights_only=True
    )

    classes = list(
        checkpoint["class_names"]
    )

    if set(classes) != set(CLASSES):
        raise RuntimeError(
            "Checkpoint class mismatch"
        )

    image_size = int(
        checkpoint.get("image_size", 224)
    )

    mean = checkpoint.get(
        "mean",
        [0.485, 0.456, 0.406]
    )

    std = checkpoint.get(
        "std",
        [0.229, 0.224, 0.225]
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

    rows = {
        name: read_csv(name)
        for name in EXPECTED_COUNTS
    }

    for name, expected in EXPECTED_COUNTS.items():
        if len(rows[name]) != expected:
            raise RuntimeError(
                f"Unexpected {name} count: "
                f"{len(rows[name])}"
            )

    new_count = sum(
        is_new(row)
        for row in rows["train"]
    )

    if new_count != 434:
        raise RuntimeError(
            f"Expected 434 new images, "
            f"found {new_count}"
        )

    print("Training pool:", len(rows["train"]))
    print("New field images:", new_count)
    print("Training draws per epoch:", SAMPLES_PER_EPOCH)

    train_loader = common.make_loader(
        rows["train"],
        classes,
        train_transform,
        make_sampler(rows["train"])
    )

    loaders = {
        name: common.make_loader(
            rows[name],
            classes,
            eval_transform
        )
        for name in EXPECTED_COUNTS
        if name != "train"
    }

    model = models.efficientnet_b0(
        weights=None
    )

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

    print("\nBASELINE VALIDATION")

    baseline = {
        name: common.evaluate(
            model, loaders[name], classes
        )
        for name in SELECTION_SPLITS
    }

    for name, result in baseline.items():
        common.print_metrics(name, result)

    baseline_score = selection_score(
        baseline
    )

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

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=1
        )
    )

    history = []
    best_epoch = None
    stale = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()

        model.train()

        # Preserve V1 batch-normalization statistics.
        for module in model.modules():
            if isinstance(
                module, nn.BatchNorm2d
            ):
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

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                logits = model(images)

                loss = criterion(
                    logits, labels
                )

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
            name: common.evaluate(
                model, loaders[name], classes
            )
            for name in SELECTION_SPLITS
        }

        score = selection_score(metrics)

        scheduler.step(score)

        safe, reasons = passes_safeguards(
            metrics, baseline
        )

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")

        print(
            "Training accuracy:",
            round(correct / total * 100, 2)
        )

        for name, result in metrics.items():
            common.print_metrics(
                name, result
            )

        print(
            "Selection score:",
            round(score, 2)
        )

        print(
            "Safeguards:",
            "PASS" if safe else "FAIL"
        )

        for reason in reasons:
            print(" -", reason)

        history.append({
            "epoch": epoch,
            "train_loss": running_loss / total,
            "train_accuracy": correct / total * 100,
            "selection_score": score,
            "safeguards_passed": safe,
            "safeguard_reasons": reasons,
            "validation_metrics": metrics,
            "epoch_seconds": (
                time.time() - epoch_start
            ),
        })

        if safe and score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0

            torch.save({
                "architecture": "efficientnet_b0",
                "crop": "Tomato",
                "model_version": "V2",
                "model_state_dict": (
                    model.state_dict()
                ),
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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    baseline_test = {
        name: common.evaluate(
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
            name: common.evaluate(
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

    if common.sha256(BASE) != original_sha:
        raise RuntimeError(
            "Original checkpoint integrity failure"
        )

    for name in ("test", "field_test"):
        common.print_metrics(
            f"V1 {name}",
            baseline_test[name]
        )

        if candidate_test:
            common.print_metrics(
                f"V2 {name}",
                candidate_test[name]
            )

    if candidate_test:
        print_class_comparison(
            baseline_test["field_test"],
            candidate_test["field_test"]
        )

    report = {
        "crop": "Tomato",
        "architecture": "efficientnet_b0",
        "best_epoch": best_epoch,
        "baseline_score": baseline_score,
        "best_score": best_score,
        "training_pool": len(rows["train"]),
        "new_training_images": new_count,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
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
            "New dataset mapping remains provisional.",
            "No new Bacterial Spot or Target Spot images.",
            "Only three new Septoria training images.",
            "Small field validation and test datasets.",
            "Weighted sampling repeats some field images.",
            "Related plants may remain across splits.",
            "External evaluation still required.",
        ],
    }

    save_json(
        OUTPUT / "evaluation_results.json",
        report
    )

    print("\n" + "=" * 70)
    print("TOMATO FINE-TUNING COMPLETE")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    print(
        "Baseline score:",
        round(baseline_score, 2)
    )

    print(
        "Best score:",
        round(best_score, 2)
    )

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
