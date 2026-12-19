
import csv
import json
import hashlib
from pathlib import Path

import torch
from PIL import Image, ImageOps

import evaluate_tomato_external as base

ROOT = base.ROOT
CHECKPOINT = base.CHECKPOINT
CLASSES = base.CLASSES
DEVICE = base.DEVICE

OUTPUT = ROOT / "tomato_multiview_evaluation"

METHODS = [
    "Baseline",
    "MultiView",
    "MultiViewFlip"
]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_views(image):

    width, height = image.size

    views = [image]

    # Two central crops
    for scale in (0.75, 0.50):

        cw = max(1, round(width * scale))
        ch = max(1, round(height * scale))

        x = (width - cw) // 2
        y = (height - ch) // 2

        views.append(
            image.crop((x, y, x + cw, y + ch))
        )

    # Four overlapping corner crops
    cw = max(1, round(width * 0.75))
    ch = max(1, round(height * 0.75))

    positions = [
        (0, 0),
        (width - cw, 0),
        (0, height - ch),
        (width - cw, height - ch)
    ]

    for x, y in positions:

        views.append(
            image.crop((x, y, x + cw, y + ch))
        )

    return views


@torch.inference_mode()
def predict_views(image, model, transform, indices):

    views = make_views(image)

    flipped = [
        ImageOps.mirror(view)
        for view in views
    ]

    all_views = views + flipped

    batch = torch.stack([
        transform(view)
        for view in all_views
    ]).to(DEVICE)

    logits = model(batch)

    probabilities = torch.softmax(
        logits[:, indices],
        dim=1
    )

    if not torch.isfinite(probabilities).all():
        raise ValueError("Non-finite model scores")

    scores = {
        "Baseline": probabilities[0],
        "MultiView": probabilities[:7].mean(dim=0),
        "MultiViewFlip": probabilities.mean(dim=0)
    }

    results = {}

    for method, values in scores.items():

        index = int(values.argmax().item())

        results[method] = {
            "prediction": CLASSES[index],
            "confidence": float(values[index].item()),
            "scores": {
                name: float(values[i].item())
                for i, name in enumerate(CLASSES)
            }
        }

    return results


def calculate_metrics(rows, method):

    matrix = [
        [0 for _ in CLASSES]
        for _ in CLASSES
    ]

    for row in rows:

        actual = CLASSES.index(row["actual"])

        predicted = CLASSES.index(
            row[method + "_prediction"]
        )

        matrix[actual][predicted] += 1

    class_metrics = {}

    recalls = []
    precisions = []
    f1_scores = []

    for i, name in enumerate(CLASSES):

        tp = matrix[i][i]
        support = sum(matrix[i])

        predicted_count = sum(
            matrix[j][i]
            for j in range(len(CLASSES))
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
            2 * precision * recall /
            (precision + recall)
            if precision + recall else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        class_metrics[name] = {
            "correct": tp,
            "total": support,
            "precision": precision * 100,
            "recall": recall * 100,
            "f1": f1 * 100
        }

    correct = sum(
        matrix[i][i]
        for i in range(len(CLASSES))
    )

    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": 100 * correct / len(rows),
        "balanced_accuracy":
            100 * sum(recalls) / len(CLASSES),
        "macro_precision":
            100 * sum(precisions) / len(CLASSES),
        "macro_f1":
            100 * sum(f1_scores) / len(CLASSES),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix
    }


def paired_comparison(rows, method):

    improved = 0
    regressed = 0
    both_correct = 0
    both_wrong = 0

    for row in rows:

        baseline = row["Baseline_correct"]
        candidate = row[method + "_correct"]

        if candidate and not baseline:
            improved += 1

        elif baseline and not candidate:
            regressed += 1

        elif baseline and candidate:
            both_correct += 1

        else:
            both_wrong += 1

    return {
        "improved": improved,
        "regressed": regressed,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "net_gain": improved - regressed
    }


def summarize(rows, title):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    metrics = {
        method: calculate_metrics(rows, method)
        for method in METHODS
    }

    print(
        f"{'Method':20s}"
        f"{'Correct':12s}"
        f"{'Accuracy':12s}"
        f"{'Balanced':12s}"
        f"{'Macro F1':12s}"
    )

    for method in METHODS:

        m = metrics[method]

        count = f"{m['correct']}/{m['total']}"

        print(
            f"{method:20s}"
            f"{count:12s}"
            f"{m['accuracy']:10.2f}% "
            f"{m['balanced_accuracy']:10.2f}% "
            f"{m['macro_f1']:10.2f}%"
        )

    print("\nPER-CLASS CORRECT PREDICTIONS")

    print(
        f"{'Condition':32s}"
        f"{'Baseline':14s}"
        f"{'MultiView':14s}"
        f"{'MultiViewFlip':14s}"
    )

    for name in CLASSES:

        short_name = name.replace(
            "Tomato___", ""
        ).replace("_", " ")

        counts = []

        for method in METHODS:

            m = metrics[method]["class_metrics"][name]

            counts.append(
                f"{m['correct']}/{m['total']}"
            )

        print(
            f"{short_name:32s}"
            f"{counts[0]:14s}"
            f"{counts[1]:14s}"
            f"{counts[2]:14s}"
        )

    comparisons = {}

    print("\nPAIRED COMPARISON")

    for method in METHODS[1:]:

        comparison = paired_comparison(
            rows, method
        )

        comparisons[method] = comparison

        print(
            f"{method}: "
            f"Improved={comparison['improved']}, "
            f"Regressed={comparison['regressed']}, "
            f"Net gain={comparison['net_gain']}"
        )

    return {
        "metrics": metrics,
        "paired_comparisons": comparisons
    }


def write_csv(path, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 90)
    print("AGROLENS TOMATO MULTI-VIEW EXPERIMENT")
    print("=" * 90)

    print("Device:", DEVICE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    checkpoint_hash = file_hash(CHECKPOINT)

    rows = base.load_images()

    print("\nLoading existing Tomato model...")

    model, transform, indices = (
        base.evaluator.load_model(
            "V1",
            CHECKPOINT
        )
    )

    model.eval()

    predictions = []
    baseline_mismatches = []

    print("\nRUNNING THREE INFERENCE METHODS")

    for number, row in enumerate(rows, 1):

        path = Path(row["absolute_path"])
        actual = row["class"]

        with Image.open(path) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        results = predict_views(
            image,
            model,
            transform,
            indices
        )

        # Check against the existing evaluator.
        old_prediction, old_confidence = (
            base.evaluator.predict(
                image,
                model,
                transform,
                indices
            )
        )

        new_baseline = results["Baseline"]

        if (
            old_prediction != new_baseline["prediction"]
            or abs(
                float(old_confidence)
                - new_baseline["confidence"]
            ) > 0.001
        ):

            baseline_mismatches.append(
                row["image"]
            )

        uncertain = (
            actual,
            path.name
        ) in base.UNCERTAIN_LABELS

        record = {
            "image": row["image"],
            "actual": actual,
            "visual_label_concern": uncertain
        }

        print(
            f"\n[{number}/{len(rows)}] "
            f"{row['image']}"
        )

        for method in METHODS:

            result = results[method]

            prediction = result["prediction"]
            confidence = result["confidence"]

            correct = prediction == actual

            record[method + "_prediction"] = prediction
            record[method + "_confidence"] = confidence
            record[method + "_correct"] = correct

            record[method + "_scores"] = json.dumps(
                result["scores"]
            )

            short_name = prediction.replace(
                "Tomato___", ""
            )

            status = (
                "CORRECT" if correct
                else "INCORRECT"
            )

            print(
                f"  {method:16s}: "
                f"{short_name} "
                f"{confidence:.2%} "
                f"[{status}]"
            )

        predictions.append(record)

    if baseline_mismatches:

        raise RuntimeError(
            "Baseline does not match the original "
            f"evaluator: {baseline_mismatches}"
        )

    plausible = [
        row for row in predictions
        if not row["visual_label_concern"]
    ]

    if len(plausible) != base.EXPECTED_SUBSET:

        raise ValueError(
            "Unexpected plausible subset size"
        )

    all_results = summarize(
        predictions,
        "ALL 54 DEVELOPMENT PHOTOGRAPHS"
    )

    subset_results = summarize(
        plausible,
        "38 VISUALLY PLAUSIBLE PHOTOGRAPHS"
    )

    # Check historical baseline reproduction.
    baseline_all = all_results["metrics"]["Baseline"]
    baseline_subset = subset_results["metrics"]["Baseline"]

    if (
        baseline_all["correct"] != 18
        or baseline_subset["correct"] != 15
    ):

        raise RuntimeError(
            "Historical baseline not reproduced. "
            "Investigate before comparing methods."
        )

    if file_hash(CHECKPOINT) != checkpoint_hash:

        raise RuntimeError(
            "Checkpoint hash changed unexpectedly"
        )

    report = {
        "crop": "Tomato",
        "architecture": "efficientnet_b0",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_hash,
        "evaluation_type":
            "Multi-view inference development experiment",
        "source_labels_verified": False,
        "baseline_reproduced": True,
        "checkpoint_unchanged": True,
        "views": {
            "Baseline": 1,
            "MultiView": 7,
            "MultiViewFlip": 14
        },
        "aggregation": "Mean softmax probabilities",
        "all_54_images": all_results,
        "visually_plausible_38_images": subset_results,
        "limitations": [
            "Previously examined development images.",
            "Assigned disease labels not independently verified.",
            "Small and unequal class sample sizes.",
            "Cropped views may omit relevant symptoms.",
            "Independent testing required before deployment."
        ]
    }

    OUTPUT.mkdir(parents=True)

    write_csv(
        OUTPUT / "predictions.csv",
        predictions
    )

    write_csv(
        OUTPUT / "plausible_subset_predictions.csv",
        plausible
    )

    with (
        OUTPUT / "comparison_results.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(report, f, indent=2)

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETE")
    print("=" * 90)

    print("Baseline reproduction: PASS")
    print("Checkpoint integrity: PASS")
    print("Reports saved to:", OUTPUT)

    print("No training performed.")
    print("No checkpoint modified.")
    print("No application modified.")
    print("No inference method automatically deployed.")

    print(
        "\nIMPORTANT: These are development results, "
        "not independent final accuracy measurements."
    )


if __name__ == "__main__":
    main()
