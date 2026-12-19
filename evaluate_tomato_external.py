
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
    ROOT / "tomato_external_verification"
    / "passed_images.csv"
)

CHECKPOINT = (
    ROOT / "final_models_v1"
    / "Tomato" / "best_model.pth"
)

OUTPUT = ROOT / "tomato_external_evaluation"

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
    "Tomato___Yellow_Leaf_Curl_Virus"
]

EXPECTED_COUNTS = {
    "Tomato___Bacterial_Spot": 6,
    "Tomato___Early_Blight": 5,
    "Tomato___Healthy": 5,
    "Tomato___Late_Blight": 3,
    "Tomato___Leaf_Mold": 4,
    "Tomato___Mosaic_Virus": 7,
    "Tomato___Septoria_Leaf_Spot": 5,
    "Tomato___Spider_Mites": 7,
    "Tomato___Target_Spot": 6,
    "Tomato___Yellow_Leaf_Curl_Virus": 6
}

UNCERTAIN_LABELS = {
    ("Tomato___Bacterial_Spot", "1.jpg"),
    ("Tomato___Bacterial_Spot", "3.jpg"),

    ("Tomato___Early_Blight", "2.jpg"),
    ("Tomato___Early_Blight", "5.jpg"),
    ("Tomato___Early_Blight", "6.jpg"),

    ("Tomato___Late_Blight", "4.jpg"),

    ("Tomato___Leaf_Mold", "6.jpg"),

    ("Tomato___Mosaic_Virus", "2.jpg"),
    ("Tomato___Mosaic_Virus", "4.jpg"),

    ("Tomato___Septoria_Leaf_Spot", "1.jpg"),
    ("Tomato___Septoria_Leaf_Spot", "2.jpg"),
    ("Tomato___Septoria_Leaf_Spot", "6.jpg"),

    ("Tomato___Spider_Mites", "5.jpg"),

    ("Tomato___Target_Spot", "2.jpg"),
    ("Tomato___Target_Spot", "4.jpg"),

    ("Tomato___Yellow_Leaf_Curl_Virus", "6.jpg")
}

EXPECTED_TOTAL = 54

EXPECTED_SUBSET = 38

evaluator.CLASSES = CLASSES

DEVICE = evaluator.DEVICE


# ==================================================
# VERIFY EVALUATION PHOTOGRAPHS
# ==================================================

def load_images():

    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if len(rows) != EXPECTED_TOTAL:

        raise ValueError(
            f"Expected {EXPECTED_TOTAL} records, "
            f"found {len(rows)}"
        )

    seen_paths = set()

    seen_hashes = set()

    seen_uncertain = set()

    counts = {
        name: 0 for name in CLASSES
    }

    for row in rows:

        path = Path(row["absolute_path"])

        class_name = row["class"]

        if class_name not in CLASSES:

            raise ValueError(
                f"Unexpected class: {class_name}"
            )

        if row["status"] != "PASS":

            raise ValueError(
                f"Unverified image: {path}"
            )

        if not path.is_file():

            raise FileNotFoundError(path)

        expected_folder = (
            ROOT / "final_external_test"
            / class_name
        ).resolve()

        if path.resolve().parent != expected_folder:

            raise ValueError(
                f"Unexpected image location: {path}"
            )

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != row["sha256"]:

            raise ValueError(
                f"Image changed after verification: "
                f"{path}"
            )

        if path.resolve() in seen_paths:

            raise ValueError(
                f"Repeated image path: {path}"
            )

        if actual_hash in seen_hashes:

            raise ValueError(
                f"Repeated image hash: {path}"
            )

        seen_paths.add(path.resolve())

        seen_hashes.add(actual_hash)

        counts[class_name] += 1

        key = (class_name, path.name)

        if key in UNCERTAIN_LABELS:

            seen_uncertain.add(key)

    if counts != EXPECTED_COUNTS:

        raise ValueError(
            f"Unexpected class counts: {counts}"
        )

    if seen_uncertain != UNCERTAIN_LABELS:

        raise ValueError(
            "Uncertainty list does not match "
            "the retained photographs."
        )

    print("\nVERIFIED CLASS COUNTS")

    for name in CLASSES:

        print(
            f"{name:40s}: {counts[name]}"
        )

    print(
        f"\nVerified unchanged images: {len(rows)}"
    )

    print(
        f"Uncertain labels: {len(seen_uncertain)}"
    )

    return rows


# ==================================================
# PRINT EVALUATION METRICS
# ==================================================

def print_results(title, rows):

    metrics = evaluator.calculate_metrics(
        rows,
        "V1"
    )

    print("\n" + "=" * 85)

    print(title)

    print("=" * 85)

    print(
        f"{'Class':30s}"
        f"{'Correct':>10s}"
        f"{'Precision':>12s}"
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
            f"{class_name.split('___')[1]:30s}"
            f"{correct_text:>10s}"
            f"{result['precision']:>12.2%}"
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

    print("\nCONFUSION MATRIX CLASS ORDER")

    for i, name in enumerate(CLASSES):

        print(
            f"{i}: {name.split('___')[1]}"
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
# ADDITIONAL CONFIDENCE ANALYSIS
# ==================================================

def confidence_analysis(rows):

    incorrect = [
        row for row in rows
        if not row["V1_correct"]
    ]

    high_confidence_errors = [
        row for row in incorrect
        if row["V1_confidence"] >= 0.90
    ]

    prediction_counts = {
        name: 0 for name in CLASSES
    }

    for row in rows:

        prediction_counts[
            row["V1_prediction"]
        ] += 1

    never_predicted = [
        name for name in CLASSES
        if prediction_counts[name] == 0
    ]

    print("\nPREDICTION DISTRIBUTION")

    for name, count in (
        prediction_counts.items()
    ):

        print(
            f"{name:40s}: {count}"
        )

    print("\nCLASSES NEVER PREDICTED")

    if not never_predicted:

        print("None")

    for name in never_predicted:

        print(name)

    print("\nHIGH-CONFIDENCE ERRORS (90% OR ABOVE)")

    print(
        f"Count: {len(high_confidence_errors)}"
    )

    for row in high_confidence_errors:

        print(
            f"{row['image']}"
            f" -> {row['V1_prediction']}"
            f" | {row['V1_confidence']:.2%}"
        )

    return {
        "prediction_counts": prediction_counts,

        "never_predicted_classes": never_predicted,

        "incorrect_predictions": len(incorrect),

        "high_confidence_error_count": len(
            high_confidence_errors
        ),

        "high_confidence_errors":
            high_confidence_errors
    }


# ==================================================
# CSV REPORT HELPER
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
# MAIN EVALUATION
# ==================================================

def main():

    print("=" * 85)

    print("AGROLENS TOMATO EXTERNAL MODEL EVALUATION")

    print("=" * 85)

    print("Device:", DEVICE)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    rows = load_images()

    print("\nLoading Tomato EfficientNet-B0...")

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

        confidence = float(confidence)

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

        print(
            f"\n{row['image']}"
        )

        print(
            f"  Prediction: {prediction}"
        )

        print(
            f"  Confidence: {confidence:.2%}"
        )

        print(
            f"  Result: {status}"
        )

    plausible = [
        row for row in predictions
        if not row["visual_label_concern"]
    ]

    if len(plausible) != EXPECTED_SUBSET:

        raise ValueError(
            f"Expected {EXPECTED_SUBSET} plausible "
            f"images, found {len(plausible)}"
        )

    all_results = print_results(
        "ALL 54 EXTERNAL PHOTOGRAPHS",
        predictions
    )

    subset_results = print_results(
        "38 VISUALLY PLAUSIBLE PHOTOGRAPHS",
        plausible
    )

    print("\n" + "=" * 85)

    print("FULL DATASET CONFIDENCE ANALYSIS")

    print("=" * 85)

    confidence_results = confidence_analysis(
        predictions
    )

    OUTPUT.mkdir(parents=True)

    write_csv(
        OUTPUT / "predictions.csv",
        predictions
    )

    write_csv(
        OUTPUT / "plausible_subset_predictions.csv",
        plausible
    )

    uncertainty_rows = [
        {
            "class": name,
            "filename": filename
        }
        for name, filename
        in sorted(UNCERTAIN_LABELS)
    ]

    write_csv(
        OUTPUT / "uncertain_labels.csv",
        uncertainty_rows
    )

    report = {
        "crop": "Tomato",

        "architecture": "efficientnet_b0",

        "model_version": "V1",

        "checkpoint": str(CHECKPOINT),

        "evaluation_type":
            "Preliminary external screening",

        "source_labels_verified": False,

        "class_names": CLASSES,

        "originally_collected": 66,

        "quarantined_images": 12,

        "retained_images": 54,

        "uncertain_labels": 16,

        "visually_plausible_images": 38,

        "uncertainty_list_fixed_before_predictions":
            True,

        "all_54_images":
            all_results,

        "visually_plausible_38_images":
            subset_results,

        "confidence_analysis":
            confidence_results,

        "limitations": [
            "Small and unequal class sample sizes.",

            "Source labels not independently verified.",

            "Visual review is subjective and "
            "does not confirm disease identity.",

            "Hash verification cannot detect "
            "all transformed duplicates.",

            "Original model does not support Tomato.",

            "Softmax confidence does not establish "
            "diagnostic reliability.",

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

    print("\n" + "=" * 85)

    print("TOMATO EXTERNAL EVALUATION COMPLETE")

    print("=" * 85)

    print("Reports saved to:", OUTPUT)

    print("No training performed.")

    print("No checkpoints modified.")

    print("No photographs modified.")

    print("Previous crop reports preserved.")

    print("Original application preserved.")

    print(
        "IMPORTANT: Results measure agreement "
        "with unverified assigned labels."
    )


if __name__ == "__main__":

    main()
