
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import models, transforms
from torch import nn


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(r"C:\AgroLens\AgroLens")

ORIGINAL_CHECKPOINT = (
    ROOT / "plant_disease_model.pth"
)

NEW_CHECKPOINT = (
    ROOT / "final_models_v1"
    / "Corn" / "best_model.pth"
)

MANIFEST = (
    ROOT / "corn_external_verification"
    / "passed_images.csv"
)

OUTPUT = ROOT / "corn_external_comparison"

CLASSES = [
    "Corn___Common_Rust",
    "Corn___Gray_Leaf_Spot",
    "Corn___Healthy",
    "Corn___Northern_Leaf_Blight"
]

UNCERTAIN_LABELS = {
    ("Corn___Common_Rust", "5.jpg"),
    ("Corn___Gray_Leaf_Spot", "3.jpg"),
    ("Corn___Gray_Leaf_Spot", "4.jpg"),
    ("Corn___Gray_Leaf_Spot", "5.jpg"),
    ("Corn___Northern_Leaf_Blight", "5.jpg")
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==================================================
# LOAD EXTERNAL PHOTOGRAPHS
# ==================================================

def load_images():

    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if len(rows) != 18:
        raise ValueError(
            f"Expected 18 images, found {len(rows)}"
        )

    for row in rows:

        path = Path(row["absolute_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if row["class"] not in CLASSES:
            raise ValueError(row["class"])

    return rows


# ==================================================
# LOAD ORIGINAL MOBILENETV2
# ==================================================

def load_original_model():

    checkpoint = torch.load(
        ORIGINAL_CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    class_names = list(
        checkpoint["class_names"]
    )

    model = models.mobilenet_v2(
        weights=None
    )

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    indices = [
        class_names.index(name)
        for name in CLASSES
    ]

    transform = (
        models.MobileNet_V2_Weights
        .IMAGENET1K_V1.transforms()
    )

    return model, transform, indices


# ==================================================
# LOAD NEW EFFICIENTNET-B0
# ==================================================

def load_new_model():

    checkpoint = torch.load(
        NEW_CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    class_names = list(
        checkpoint["class_names"]
    )

    if set(class_names) != set(CLASSES):
        raise ValueError(
            "New model class names do not match."
        )

    model = models.efficientnet_b0(
        weights=None
    )

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    size = checkpoint["image_size"]

    if isinstance(size, int):
        size = (size, size)
    else:
        size = tuple(size)

    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=checkpoint["mean"],
            std=checkpoint["std"]
        )
    ])

    indices = [
        class_names.index(name)
        for name in CLASSES
    ]

    return model, transform, indices


# ==================================================
# PREDICTION
# ==================================================

@torch.inference_mode()
def predict(image, model, transform, indices):

    tensor = transform(image)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    logits = model(tensor)[0]

    crop_logits = logits[indices]

    probabilities = torch.softmax(
        crop_logits,
        dim=0
    )

    confidence, index = probabilities.max(
        dim=0
    )

    return (
        CLASSES[index.item()],
        confidence.item()
    )


# ==================================================
# EVALUATION METRICS
# ==================================================

def calculate_metrics(rows, model_name):

    total = len(rows)

    matrix = [
        [0 for _ in CLASSES]
        for _ in CLASSES
    ]

    correct = 0

    for row in rows:

        actual = row["actual"]

        predicted = row[
            f"{model_name}_prediction"
        ]

        actual_index = CLASSES.index(actual)

        predicted_index = CLASSES.index(
            predicted
        )

        matrix[actual_index][predicted_index] += 1

        correct += int(actual == predicted)

    class_metrics = {}

    f1_scores = []
    recalls = []
    precisions = []

    for i, class_name in enumerate(CLASSES):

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
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0.0
        )

        class_metrics[class_name] = {
            "correct": tp,
            "total": support,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

        if support:

            f1_scores.append(f1)
            recalls.append(recall)
            precisions.append(precision)

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "macro_precision": (
            sum(precisions) / len(precisions)
        ),
        "balanced_accuracy": (
            sum(recalls) / len(recalls)
        ),
        "macro_f1": (
            sum(f1_scores) / len(f1_scores)
        ),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix
    }


# ==================================================
# COMPARISON SUMMARY
# ==================================================

def compare_results(rows):

    original = calculate_metrics(
        rows, "Original"
    )

    new = calculate_metrics(
        rows, "V1"
    )

    paired = {
        "both_correct": 0,
        "only_original_correct": 0,
        "only_v1_correct": 0,
        "both_wrong": 0
    }

    for row in rows:

        old_correct = row["Original_correct"]

        new_correct = row["V1_correct"]

        if old_correct and new_correct:
            paired["both_correct"] += 1

        elif old_correct:
            paired["only_original_correct"] += 1

        elif new_correct:
            paired["only_v1_correct"] += 1

        else:
            paired["both_wrong"] += 1

    return {
        "Original": original,
        "V1": new,
        "paired_comparison": paired
    }


def print_comparison(title, results):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)

    print(
        f"{'Class':30s}"
        f"{'Original':>15s}"
        f"{'V1':>15s}"
    )

    for class_name in CLASSES:

        old = results["Original"][
            "class_metrics"
        ][class_name]

        new = results["V1"][
            "class_metrics"
        ][class_name]

        old_text = (
            f"{old['correct']}/{old['total']}"
        )

        new_text = (
            f"{new['correct']}/{new['total']}"
        )

        print(
            f"{class_name.split('___')[1]:30s}"
            f"{old_text:>15s}"
            f"{new_text:>15s}"
        )

    for name in ["Original", "V1"]:

        metrics = results[name]

        print(f"\n{name} MODEL")

        print(
            f"Correct: {metrics['correct']}"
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
            f"Macro F1: "
            f"{metrics['macro_f1']:.2%}"
        )

        print("Confusion matrix:")

        for matrix_row in metrics[
            "confusion_matrix"
        ]:
            print(matrix_row)

    print("\nPAIRED COMPARISON")

    for key, value in results[
        "paired_comparison"
    ].items():

        print(f"{key}: {value}")


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 75)

    print("AGROLENS CORN EXTERNAL MODEL COMPARISON")

    print("=" * 75)

    print("Device:", DEVICE)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    images = load_images()

    print(
        f"External photographs: {len(images)}"
    )

    print("\nLoading original MobileNetV2...")

    original_model, original_transform, \
        original_indices = load_original_model()

    print("Loading new EfficientNet-B0...")

    new_model, new_transform, \
        new_indices = load_new_model()

    predictions = []

    print("\nRUNNING PREDICTIONS")

    for row in images:

        path = Path(row["absolute_path"])

        actual = row["class"]

        with Image.open(path) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        old_prediction, old_confidence = predict(
            image,
            original_model,
            original_transform,
            original_indices
        )

        new_prediction, new_confidence = predict(
            image,
            new_model,
            new_transform,
            new_indices
        )

        uncertain = (
            actual, path.name
        ) in UNCERTAIN_LABELS

        result = {
            "image": row["image"],
            "actual": actual,
            "visual_label_concern": uncertain,
            "Original_prediction": old_prediction,
            "Original_confidence": old_confidence,
            "Original_correct": (
                old_prediction == actual
            ),
            "V1_prediction": new_prediction,
            "V1_confidence": new_confidence,
            "V1_correct": (
                new_prediction == actual
            )
        }

        predictions.append(result)

        print(
            f"\n{row['image']}"
        )

        print(
            f"  Original: {old_prediction}"
            f" | {old_confidence:.2%}"
        )

        print(
            f"  V1:       {new_prediction}"
            f" | {new_confidence:.2%}"
        )

    visually_plausible = [
        row for row in predictions
        if not row["visual_label_concern"]
    ]

    if len(visually_plausible) != 13:

        raise ValueError(
            "Expected 13 visually plausible images."
        )

    all_results = compare_results(
        predictions
    )

    subset_results = compare_results(
        visually_plausible
    )

    print_comparison(
        "ALL 18 EXTERNAL PHOTOGRAPHS",
        all_results
    )

    print_comparison(
        "13 VISUALLY PLAUSIBLE PHOTOGRAPHS",
        subset_results
    )

    OUTPUT.mkdir(parents=True)

    with (
        OUTPUT / "predictions.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                predictions[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(predictions)

    report = {
        "crop": "Corn",
        "evaluation_type":
            "Preliminary external screening",
        "label_source":
            "Google Images assigned labels",
        "source_labels_verified": False,
        "class_names": CLASSES,
        "all_18_images": all_results,
        "visually_plausible_13_images":
            subset_results,
        "limitations": [
            "Small external sample.",
            "Original source labels unverified.",
            "Visual review is not diagnostic proof.",
            "Hash checks cannot detect every duplicate.",
            "Results used for model selection are "
            "not independent final test results."
        ]
    }

    with (
        OUTPUT / "comparison_results.json"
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

    print("CORN EXTERNAL COMPARISON COMPLETE")

    print("=" * 75)

    print("Reports saved to:", OUTPUT)

    print("No model training performed.")

    print("No checkpoints modified.")

    print("No photographs modified.")

    print("Original application preserved.")

    print(
        "IMPORTANT: Results measure agreement "
        "with unverified assigned labels."
    )


if __name__ == "__main__":

    main()
