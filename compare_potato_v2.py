import csv
import json
from pathlib import Path

import numpy as np

from PIL import Image, ImageOps

import torch
import torch.nn as nn

from torchvision import models, transforms


ROOT = Path(r"C:\AgroLens\AgroLens")

TEST_DIR = ROOT / "final_independent_test"

OUTPUT = ROOT / "potato_three_model_comparison"

MODEL_PATHS = {
    "Original": ROOT / "plant_disease_model.pth",

    "V1": ROOT / "final_models_v1"
    / "Potato" / "best_model.pth",

    "V2": ROOT / "final_models_v2"
    / "Potato" / "best_model.pth"
}

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".webp", ".bmp", ".tif", ".tiff"
}


def load_model(name, path):

    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = list(
        checkpoint["class_names"]
    )

    if name == "Original":

        model = models.mobilenet_v2(
            weights=None
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(class_names)
        )

        transform = (
            models.MobileNet_V2_Weights
            .IMAGENET1K_V1.transforms()
        )

    else:

        model = models.efficientnet_b0(
            weights=None
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(class_names)
        )

        image_size = checkpoint.get(
            "image_size", 224
        )

        transform = transforms.Compose([

            transforms.Resize(
                (image_size, image_size)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=checkpoint.get(
                    "mean",
                    [0.485, 0.456, 0.406]
                ),
                std=checkpoint.get(
                    "std",
                    [0.229, 0.224, 0.225]
                )
            )

        ])

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    indices = [
        class_names.index(name)
        for name in CLASSES
    ]

    print(
        f"{name} loaded successfully | "
        f"Classes: {len(class_names)}"
    )

    return model, transform, indices


@torch.inference_mode()
def predict(model_info, image):

    model, transform, indices = model_info

    tensor = transform(image)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    logits = model(tensor)[0]

    potato_logits = logits[indices]

    probabilities = torch.softmax(
        potato_logits,
        dim=0
    )

    index = int(
        probabilities.argmax().item()
    )

    return (
        CLASSES[index],
        float(probabilities[index].item())
    )


def collect_images():

    images = []

    for class_name in CLASSES:

        folder = TEST_DIR / class_name

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in sorted(folder.rglob("*")):

            if (
                path.is_file()
                and path.suffix.lower()
                in EXTENSIONS
            ):

                images.append(
                    (path, class_name)
                )

    expected = {
        CLASSES[0]: 10,
        CLASSES[1]: 10,
        CLASSES[2]: 9
    }

    actual = {
        name: sum(
            label == name
            for _, label in images
        )
        for name in CLASSES
    }

    print("\nGOOGLE DEVELOPMENT DATASET")

    for name, count in actual.items():

        print(name, "|", count)

    if actual != expected:

        raise RuntimeError(
            "Dataset counts have changed. "
            f"Expected {expected}, got {actual}"
        )

    print("Dataset count verification: PASSED")

    return images


def calculate_metrics(rows, model_name):

    matrix = np.zeros(
        (3, 3),
        dtype=np.int64
    )

    for row in rows:

        actual = CLASSES.index(
            row["actual"]
        )

        predicted = CLASSES.index(
            row[f"{model_name}_prediction"]
        )

        matrix[actual, predicted] += 1

    recalls = []
    f1_values = []

    class_metrics = {}

    for i, name in enumerate(CLASSES):

        tp = int(matrix[i, i])

        support = int(
            matrix[i, :].sum()
        )

        predicted_count = int(
            matrix[:, i].sum()
        )

        recall = (
            tp / support
            if support else 0.0
        )

        precision = (
            tp / predicted_count
            if predicted_count else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall
            else 0.0
        )

        recalls.append(recall)
        f1_values.append(f1)

        class_metrics[name] = {
            "correct": tp,
            "support": support,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "predicted_count": predicted_count
        }

    correct = int(np.trace(matrix))
    total = int(matrix.sum())

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "balanced_accuracy": float(
            np.mean(recalls)
        ),
        "macro_f1": float(
            np.mean(f1_values)
        ),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix.tolist()
    }


def print_metrics(name, metrics):

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    print(
        f"Correct: {metrics['correct']}"
        f"/{metrics['total']}"
    )

    print("\nClass-wise recall:")

    for name, values in (
        metrics["class_metrics"].items()
    ):

        print(
            name,
            "|",
            f"{values['correct']}"
            f"/{values['support']}",
            f"({values['recall'] * 100:.2f}%)"
        )

    print("\nPrediction distribution:")

    for name, values in (
        metrics["class_metrics"].items()
    ):

        print(
            name,
            "|",
            values["predicted_count"]
        )

    print("\nConfusion matrix:")

    for row in metrics["confusion_matrix"]:
        print(row)


def main():

    print("=" * 65)
    print("AGROLENS POTATO THREE-MODEL COMPARISON")
    print("=" * 65)

    print("Device:", DEVICE)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    images = collect_images()

    print("\nLoading model checkpoints...")

    loaded_models = {
        name: load_model(name, path)
        for name, path in MODEL_PATHS.items()
    }

    rows = []

    print("\nIMAGE-BY-IMAGE COMPARISON")

    for i, (path, actual) in enumerate(
        images, 1
    ):

        with Image.open(path) as img:

            image = ImageOps.exif_transpose(
                img
            ).convert("RGB")

        row = {
            "image": str(path),
            "actual": actual
        }

        print(
            f"\nImage {i}/{len(images)}"
            f" | {path.name}"
        )

        print(
            "Actual:",
            actual.replace("Potato___", "")
        )

        for name, model_info in (
            loaded_models.items()
        ):

            predicted, confidence = predict(
                model_info,
                image
            )

            correct = predicted == actual

            row[f"{name}_prediction"] = (
                predicted
            )

            row[f"{name}_confidence"] = (
                confidence
            )

            row[f"{name}_correct"] = correct

            status = (
                "CORRECT"
                if correct
                else "WRONG"
            )

            print(
                f"{name:8s} | "
                f"{predicted.replace('Potato___', '')}"
                f" | {confidence * 100:.2f}%"
                f" | {status}"
            )

        rows.append(row)

    results = {}

    for name in MODEL_PATHS:

        results[name] = calculate_metrics(
            rows,
            name
        )

        print_metrics(
            name,
            results[name]
        )

    print("\n" + "=" * 65)
    print("FINAL THREE-MODEL COMPARISON")
    print("=" * 65)

    print(
        f"{'Class':25s}"
        f"{'Original':>12s}"
        f"{'V1':>12s}"
        f"{'V2':>12s}"
    )

    for class_name in CLASSES:

        label = class_name.replace(
            "Potato___", ""
        )

        values = []

        for name in MODEL_PATHS:

            metrics = results[name][
                "class_metrics"
            ][class_name]

            values.append(
                f"{metrics['correct']}"
                f"/{metrics['support']}"
            )

        print(
            f"{label:25s}"
            f"{values[0]:>12s}"
            f"{values[1]:>12s}"
            f"{values[2]:>12s}"
        )

    accuracies = [
        f"{results[name]['accuracy'] * 100:.2f}%"
        for name in MODEL_PATHS
    ]

    print("-" * 65)

    print(
        f"{'Overall accuracy':25s}"
        f"{accuracies[0]:>12s}"
        f"{accuracies[1]:>12s}"
        f"{accuracies[2]:>12s}"
    )

    print("\nPAIRED MODEL COMPARISONS")

    paired_results = {}

    for first, second in [
        ("Original", "V2"),
        ("V1", "V2")
    ]:

        counts = {
            "both_correct": 0,
            "first_only_correct": 0,
            "second_only_correct": 0,
            "both_wrong": 0
        }

        for row in rows:

            a = row[f"{first}_correct"]
            b = row[f"{second}_correct"]

            if a and b:
                counts["both_correct"] += 1

            elif a:
                counts["first_only_correct"] += 1

            elif b:
                counts["second_only_correct"] += 1

            else:
                counts["both_wrong"] += 1

        paired_results[
            f"{first}_vs_{second}"
        ] = counts

        print(f"\n{first} vs {second}")

        print(
            "Both correct:",
            counts["both_correct"]
        )

        print(
            f"Only {first} correct:",
            counts["first_only_correct"]
        )

        print(
            f"Only {second} correct:",
            counts["second_only_correct"]
        )

        print(
            "Both wrong:",
            counts["both_wrong"]
        )

    OUTPUT.mkdir()

    with (
        OUTPUT / "predictions.csv"
    ).open(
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

    summary = {
        "dataset_type": "google_development",
        "total_images": len(images),
        "class_names": CLASSES,
        "results": results,
        "paired_comparisons": paired_results,
        "model_paths": {
            name: str(path)
            for name, path in MODEL_PATHS.items()
        }
    }

    with (
        OUTPUT / "comparison_results.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=2)

    print("\nOutput folder:", OUTPUT)

    print("\nAll model checkpoints preserved.")
    print("All test photographs preserved.")
    print("Original application preserved.")

    print("\nCOMPARISON COMPLETE")


if __name__ == "__main__":
    main()