
import csv
import json
import hashlib
from pathlib import Path

import torch
import evaluate_apple_external as apple
import compare_potato_external as evaluator

ROOT = Path(__file__).resolve().parent

V1 = ROOT / "final_models_v1" / "Apple" / "best_model.pth"
V2 = ROOT / "final_models_v2" / "Apple" / "best_model.pth"

PREVIOUS = (
    ROOT / "apple_external_evaluation" / "predictions.csv"
)

OUTPUT = ROOT / "apple_external_comparison_v2"

CLASSES = [
    "Apple___Apple_Scab",
    "Apple___Black_Rot",
    "Apple___Cedar_Apple_Rust",
    "Apple___Healthy",
]

evaluator.CLASSES = CLASSES

DEVICE = evaluator.DEVICE


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def find_value(row, keys):
    for key in keys:
        value = row.get(key)

        if value is not None and str(value).strip():
            return str(value).strip()

    raise KeyError(
        f"Missing expected columns: {keys}. "
        f"Available columns: {list(row)}"
    )


def resolve_image(row):
    value = find_value(row, [
        "absolute_path",
        "image",
        "image_path",
        "filename",
        "path",
    ])

    actual = find_value(row, [
        "actual",
        "class",
        "actual_class",
        "true_label",
        "assigned_class",
    ])

    path = Path(value)

    options = [
        path,
        ROOT / path,
        ROOT / "final_external_test" / path,
        ROOT / "final_external_test" / actual / path.name,
    ]

    for option in options:
        if option.is_file():
            return option.resolve()

    raise FileNotFoundError(value)


def is_uncertain(row):
    for key in (
        "visual_label_concern",
        "label_concern",
        "uncertain_label",
        "label_uncertain",
        "visual_uncertainty",
        "uncertain",
    ):
        if key in row:
            value = str(row[key]).strip().lower()

            return value not in (
                "", "false", "no", "0",
                "none", "nan", "pass"
            )

    return None


def calculate_metrics(rows, version):
    matrix = [
        [0 for _ in CLASSES]
        for _ in CLASSES
    ]

    for row in rows:
        actual = CLASSES.index(row["actual"])

        predicted = CLASSES.index(
            row[f"{version}_prediction"]
        )

        matrix[actual][predicted] += 1

    correct = sum(
        matrix[i][i]
        for i in range(len(CLASSES))
    )

    class_metrics = {}
    recalls = []
    f1_values = []

    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        support = sum(matrix[i])

        predicted = sum(
            row[i] for row in matrix
        )

        precision = tp / predicted if predicted else 0
        recall = tp / support if support else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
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
        "total": len(rows),
        "accuracy": (
            correct / len(rows) * 100
            if rows else 0
        ),
        "balanced_accuracy": (
            sum(recalls) / len(recalls) * 100
            if recalls else 0
        ),
        "macro_f1": (
            sum(f1_values) / len(f1_values) * 100
            if f1_values else 0
        ),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix,
    }


def compare(rows):
    improved = []
    regressed = []

    for row in rows:
        v1 = row["V1_correct"]
        v2 = row["V2_correct"]

        if not v1 and v2:
            improved.append(row["image"])

        if v1 and not v2:
            regressed.append(row["image"])

    return {
        "V1": calculate_metrics(rows, "V1"),
        "V2": calculate_metrics(rows, "V2"),
        "improved": improved,
        "regressed": regressed,
        "net_improvement": (
            len(improved) - len(regressed)
        ),
    }


def print_comparison(title, result):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for version in ("V1", "V2"):
        metrics = result[version]

        print(
            f"{version}: "
            f"{metrics['correct']}/{metrics['total']} "
            f"Accuracy={metrics['accuracy']:.2f}% "
            f"Macro F1={metrics['macro_f1']:.2f}% "
            f"Balanced accuracy="
            f"{metrics['balanced_accuracy']:.2f}%"
        )

    print("\nPER-CLASS CORRECT PREDICTIONS")

    for name in CLASSES:
        a = result["V1"]["class_metrics"][name]
        b = result["V2"]["class_metrics"][name]

        print(
            f"{name:30s} "
            f"V1={a['correct']}/{a['total']} "
            f"V2={b['correct']}/{b['total']}"
        )

    print("\nImproved:", len(result["improved"]))
    print("Regressed:", len(result["regressed"]))
    print("Net improvement:", result["net_improvement"])


def main():
    from PIL import Image, ImageOps

    print("=" * 70)
    print("AGROLENS APPLE V1 VS V2 EXTERNAL COMPARISON")
    print("=" * 70)
    print("Device:", DEVICE)

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    original_hashes = {
        "V1": sha256(V1),
        "V2": sha256(V2),
    }

    previous_rows = read_csv(PREVIOUS)

    if len(previous_rows) != 17:
        raise RuntimeError(
            f"Expected 17 images, found {len(previous_rows)}"
        )

    model_v1, transform_v1, indices_v1 = (
        evaluator.load_model("V1", V1)
    )

    model_v2, transform_v2, indices_v2 = (
        evaluator.load_model("V2", V2)
    )

    rows = []
    seen = set()

    for number, old in enumerate(previous_rows, 1):
        path = resolve_image(old)

        actual = find_value(old, [
            "actual",
            "class",
            "actual_class",
            "true_label",
            "assigned_class",
        ])

        if actual not in CLASSES:
            raise RuntimeError(
                f"Unexpected class: {actual}"
            )

        image_hash = sha256(path)

        if image_hash in seen:
            raise RuntimeError(
                f"Duplicate image: {path}"
            )

        seen.add(image_hash)

        with Image.open(path) as source:
            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        label_v1, confidence_v1 = evaluator.predict(
            image,
            model_v1,
            transform_v1,
            indices_v1
        )

        label_v2, confidence_v2 = evaluator.predict(
            image,
            model_v2,
            transform_v2,
            indices_v2
        )

        row = {
            "image": f"{actual}/{path.name}",
            "absolute_path": str(path),
            "actual": actual,
            "sha256": image_hash,
            "visual_label_concern": is_uncertain(old),
            "V1_prediction": label_v1,
            "V1_confidence": float(confidence_v1) * 100,
            "V1_correct": label_v1 == actual,
            "V2_prediction": label_v2,
            "V2_confidence": float(confidence_v2) * 100,
            "V2_correct": label_v2 == actual,
        }

        rows.append(row)

        print(
            f"[{number:02d}/17] {path.name} | "
            f"V1={'PASS' if row['V1_correct'] else 'FAIL'} | "
            f"V2={'PASS' if row['V2_correct'] else 'FAIL'}"
        )

    full = compare(rows)

    if full["V1"]["correct"] != 10:
        raise RuntimeError(
            "Baseline reproduction failed. "
            "Expected V1 to classify 10/17 correctly."
        )

    print("\nBaseline reproduction: PASS")

    plausible = [
        row for row in rows
        if row["visual_label_concern"] is False
    ]

    subset = None

    if len(plausible) == 13:
        subset = compare(plausible)

        if subset["V1"]["correct"] != 6:
            raise RuntimeError(
                "Plausible subset baseline mismatch."
            )

    else:
        print(
            "WARNING: Could not reproduce the "
            "13-image plausible subset automatically."
        )

    print_comparison(
        "ALL 17 EXTERNAL IMAGES",
        full
    )

    if subset is not None:
        print_comparison(
            "VISUALLY PLAUSIBLE 13-IMAGE SUBSET",
            subset
        )

    for name, path in (("V1", V1), ("V2", V2)):
        if sha256(path) != original_hashes[name]:
            raise RuntimeError(
                f"{name} checkpoint integrity failure"
            )

    full_improved = (
        full["V2"]["accuracy"]
        > full["V1"]["accuracy"]
        and full["V2"]["macro_f1"]
        > full["V1"]["macro_f1"]
    )

    subset_improved = (
        subset is not None
        and subset["V2"]["accuracy"]
        > subset["V1"]["accuracy"]
        and subset["V2"]["macro_f1"]
        > subset["V1"]["macro_f1"]
    )

    rust = "Apple___Cedar_Apple_Rust"

    rust_preserved = (
        full["V2"]["class_metrics"][rust]["correct"]
        >= full["V1"]["class_metrics"][rust]["correct"]
    )

    recommended = (
        full_improved
        and subset_improved
        and rust_preserved
    )

    OUTPUT.mkdir(parents=True)

    with (OUTPUT / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    report = {
        "crop": "Apple",
        "all_17_images": full,
        "visually_plausible_13_images": subset,
        "baseline_reproduction": True,
        "checkpoint_integrity": True,
        "recommended_for_deployment_review": recommended,
        "source_labels_verified": False,
        "application_modified": False,
        "limitations": [
            "Small external development dataset.",
            "Assigned labels are not expert verified.",
            "External images previously used for development.",
            "No new Cedar Apple Rust training images.",
            "Results are not a general accuracy guarantee."
        ],
    }

    with (OUTPUT / "comparison_results.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 70)
    print("APPLE EXTERNAL COMPARISON COMPLETE")
    print("=" * 70)

    print("Baseline reproduction: PASS")
    print("Checkpoint integrity: PASS")

    print(
        "Recommended for deployment review:",
        recommended
    )

    print("Application unchanged.")
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
