
import csv
import json
import hashlib
from pathlib import Path

from PIL import Image, ImageOps

import compare_potato_external as evaluator


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(r"C:\AgroLens\AgroLens")

MANIFEST = (
    ROOT / "apple_external_verification"
    / "passed_images.csv"
)

CHECKPOINT = (
    ROOT / "final_models_v1"
    / "Apple" / "best_model.pth"
)

OUTPUT = ROOT / "apple_external_evaluation"

CLASSES = [
    "Apple___Apple_Scab",
    "Apple___Black_Rot",
    "Apple___Cedar_Apple_Rust",
    "Apple___Healthy"
]

MANUAL_EXCLUSIONS = {
    ("Apple___Black_Rot", "5.jpg"):
        "Cropped duplicate of quarantined images"
}

UNCERTAIN_LABELS = {
    ("Apple___Apple_Scab", "1.jpg"),
    ("Apple___Apple_Scab", "6.jpg"),
    ("Apple___Healthy", "3.jpg"),
    ("Apple___Healthy", "4.jpg")
}

# Configure reusable evaluation functions.

evaluator.CLASSES = CLASSES

DEVICE = evaluator.DEVICE


# ==================================================
# LOAD AND VERIFY PHOTOGRAPHS
# ==================================================

def load_images():

    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if len(rows) != 18:

        raise ValueError(
            f"Expected 18 manifest records, "
            f"found {len(rows)}"
        )

    retained = []
    excluded = []

    for row in rows:

        path = Path(row["absolute_path"])

        key = (
            row["class"],
            path.name
        )

        if key in MANUAL_EXCLUSIONS:

            excluded.append({
                "image": row["image"],
                "class": row["class"],
                "reason": MANUAL_EXCLUSIONS[key]
            })

            print(
                f"Manually excluded: {row['image']}"
            )

            continue

        if not path.is_file():

            raise FileNotFoundError(path)

        if row["class"] not in CLASSES:

            raise ValueError(row["class"])

        if row["status"] != "PASS":

            raise ValueError(
                f"Unverified image: {path}"
            )

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != row["sha256"]:

            raise ValueError(
                f"Image changed after verification: "
                f"{path}"
            )

        retained.append(row)

    if len(retained) != 17:

        raise ValueError(
            f"Expected 17 retained photographs, "
            f"found {len(retained)}"
        )

    if len(excluded) != 1:

        raise ValueError(
            "Expected one manual exclusion."
        )

    return retained, excluded


# ==================================================
# PRINT EVALUATION RESULTS
# ==================================================

def print_results(title, rows):

    metrics = evaluator.calculate_metrics(
        rows,
        "V1"
    )

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)

    print(
        f"{'Class':25s}"
        f"{'Correct':>12s}"
        f"{'Recall':>12s}"
        f"{'F1':>12s}"
    )

    for class_name in CLASSES:

        result = metrics[
            "class_metrics"
        ][class_name]

        correct_text = (
            f"{result['correct']}"
            f"/{result['total']}"
        )

        print(
            f"{class_name.split('___')[1]:25s}"
            f"{correct_text:>12s}"
            f"{result['recall']:>12.2%}"
            f"{result['f1']:>12.2%}"
        )

    print(
        f"\nCorrect: {metrics['correct']}"
        f"/{metrics['total']}"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.2%}"
    )

    print(
        f"Macro precision: "
        f"{metrics['macro_precision']:.2%}"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro_f1']:.2%}"
    )

    print("\nConfusion matrix:")

    for matrix_row in metrics[
        "confusion_matrix"
    ]:

        print(matrix_row)

    print("\nMISCLASSIFIED PHOTOGRAPHS")

    for row in rows:

        if not row["V1_correct"]:

            print(
                f"{row['image']}"
                f" -> {row['V1_prediction']}"
                f" | {row['V1_confidence']:.2%}"
            )

    return metrics


# ==================================================
# SAVE CSV REPORT
# ==================================================

def write_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 75)

    print("AGROLENS APPLE EXTERNAL MODEL EVALUATION")

    print("=" * 75)

    print("Device:", DEVICE)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    rows, excluded = load_images()

    print(
        f"\nVerified unchanged images: {len(rows)}"
    )

    print("\nCLASS COUNTS")

    for class_name in CLASSES:

        count = sum(
            row["class"] == class_name
            for row in rows
        )

        print(
            f"{class_name:35s}: {count}"
        )

    print("\nLoading Apple EfficientNet-B0...")

    model, transform, indices = (
        evaluator.load_model(
            "V1",
            CHECKPOINT
        )
    )

    predictions = []

    print("\nRUNNING PREDICTIONS")

    for row in rows:

        path = Path(row["absolute_path"])

        actual = row["class"]

        with Image.open(path) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        prediction, confidence = (
            evaluator.predict(
                image,
                model,
                transform,
                indices
            )
        )

        uncertain = (
            actual,
            path.name
        ) in UNCERTAIN_LABELS

        correct = prediction == actual

        result = {
            "image": row["image"],
            "actual": actual,
            "visual_label_concern": uncertain,
            "V1_prediction": prediction,
            "V1_confidence": confidence,
            "V1_correct": correct
        }

        predictions.append(result)

        status = (
            "CORRECT" if correct
            else "INCORRECT"
        )

        print(f"\n{row['image']}")

        print(
            f"  Prediction: {prediction}"
        )

        print(
            f"  Confidence: {confidence:.2%}"
        )

        print(f"  Result: {status}")

    plausible = [
        row for row in predictions
        if not row["visual_label_concern"]
    ]

    if len(plausible) != 13:

        raise ValueError(
            f"Expected 13 visually plausible "
            f"images, found {len(plausible)}"
        )

    all_results = print_results(
        "ALL 17 EXTERNAL PHOTOGRAPHS",
        predictions
    )

    subset_results = print_results(
        "13 VISUALLY PLAUSIBLE PHOTOGRAPHS",
        plausible
    )

    OUTPUT.mkdir(parents=True)

    write_csv(
        OUTPUT / "predictions.csv",
        predictions
    )

    write_csv(
        OUTPUT / "manual_exclusions.csv",
        excluded
    )

    report = {
        "crop": "Apple",

        "architecture": "efficientnet_b0",

        "model_version": "V1",

        "checkpoint": str(CHECKPOINT),

        "evaluation_type":
            "Preliminary external screening",

        "source_labels_verified": False,

        "class_names": CLASSES,

        "originally_collected": 23,

        "automatically_flagged": 5,

        "manually_excluded": 1,

        "retained_images": 17,

        "visually_plausible_images": 13,

        "all_17_images":
            all_results,

        "visually_plausible_13_images":
            subset_results,

        "manual_exclusions":
            excluded,

        "limitations": [
            "Small external evaluation sample.",
            "Unequal class sample sizes.",
            "Source labels not independently verified.",
            "Visual review is not diagnostic proof.",
            "Hash checks cannot detect all duplicates.",
            "One cropped duplicate manually excluded.",
            "Original model does not support Apple.",
            "Results used for model selection are "
            "not independent final test results."
        ]
    }

    with (
        OUTPUT / "evaluation_results.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )

    print("\n" + "=" * 75)

    print("APPLE EXTERNAL EVALUATION COMPLETE")

    print("=" * 75)

    print("Reports saved to:", OUTPUT)

    print("No training performed.")

    print("No checkpoints modified.")

    print("No photographs modified.")

    print("Potato and Corn reports preserved.")

    print("Original application preserved.")

    print(
        "IMPORTANT: Results measure agreement "
        "with unverified assigned labels."
    )


if __name__ == "__main__":

    main()

