
import csv
import json
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(r"C:\AgroLens\AgroLens")

MANIFEST = (
    ROOT / "final_external_verification"
    / "passed_images.csv"
)

OUTPUT = ROOT / "potato_external_comparison"

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

CHECKPOINTS = {
    "Original":
        ROOT / "plant_disease_model.pth",

    "V1":
        ROOT / "final_models_v1"
        / "Potato" / "best_model.pth",

    "V2":
        ROOT / "final_models_v2"
        / "Potato" / "best_model.pth",

    "V3":
        ROOT / "final_models_v3"
        / "Potato" / "best_model.pth"
}

UNCERTAIN_LABELS = {
    ("Potato___Early_Blight", "3.jpg"),
    ("Potato___Early_Blight", "5.jpg"),
    ("Potato___Early_Blight", "10.jpg"),
    ("Potato___Healthy", "3.jpg")
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==================================================
# VERIFY EXTERNAL IMAGES
# ==================================================

def load_images():

    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if len(rows) != 20:

        raise ValueError(
            f"Expected 20 photographs, "
            f"found {len(rows)}"
        )

    for row in rows:

        path = Path(row["absolute_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if row["class"] not in CLASSES:
            raise ValueError(row["class"])

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != row["sha256"]:

            raise ValueError(
                f"Image changed after verification: "
                f"{path}"
            )

    return rows


# ==================================================
# LOAD MODEL
# ==================================================

def load_model(name, path):

    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    class_names = list(
        checkpoint["class_names"]
    )

    if name == "Original":

        model = models.mobilenet_v2(
            weights=None
        )

        transform = (
            models.MobileNet_V2_Weights
            .IMAGENET1K_V1.transforms()
        )

    else:

        if set(class_names) != set(CLASSES):

            raise ValueError(
                f"{name}: Incorrect class names"
            )

        model = models.efficientnet_b0(
            weights=None
        )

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

    return model, transform, indices


# ==================================================
# PREDICTION
# ==================================================

@torch.inference_mode()
def predict(image, model, transform, indices):

    tensor = transform(image)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    logits = model(tensor)[0]

    probabilities = torch.softmax(
        logits[indices],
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
# CALCULATE METRICS
# ==================================================

def calculate_metrics(rows, model_name):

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

        i = CLASSES.index(actual)

        j = CLASSES.index(predicted)

        matrix[i][j] += 1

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
        "total": len(rows),

        "accuracy":
            correct / len(rows),

        "balanced_accuracy":
            sum(recalls) / len(recalls),

        "macro_precision":
            sum(precisions) / len(precisions),

        "macro_f1":
            sum(f1_scores) / len(f1_scores),

        "class_metrics":
            class_metrics,

        "confusion_matrix":
            matrix
    }


# ==================================================
# PAIRED MODEL COMPARISON
# ==================================================

def paired_comparison(rows, first, second):

    results = {
        "both_correct": 0,
        f"only_{first}_correct": 0,
        f"only_{second}_correct": 0,
        "both_wrong": 0
    }

    for row in rows:

        a = row[f"{first}_correct"]

        b = row[f"{second}_correct"]

        if a and b:

            results["both_correct"] += 1

        elif a:

            results[
                f"only_{first}_correct"
            ] += 1

        elif b:

            results[
                f"only_{second}_correct"
            ] += 1

        else:

            results["both_wrong"] += 1

    return results


# ==================================================
# PRINT RESULTS
# ==================================================

def evaluate_and_print(title, rows):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)

    results = {
        name: calculate_metrics(rows, name)
        for name in CHECKPOINTS
    }

    print(
        f"{'Class':22s}"
        + "".join(
            f"{name:>12s}"
            for name in CHECKPOINTS
        )
    )

    for class_name in CLASSES:

        line = (
            f"{class_name.split('___')[1]:22s}"
        )

        for name in CHECKPOINTS:

            metric = results[name][
                "class_metrics"
            ][class_name]

            value = (
                f"{metric['correct']}"
                f"/{metric['total']}"
            )

            line += f"{value:>12s}"

        print(line)

    for metric_name in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1"
    ]:

        line = (
            f"{metric_name:22s}"
        )

        for name in CHECKPOINTS:

            value = (
                f"{results[name][metric_name]:.2%}"
            )

            line += f"{value:>12s}"

        print(line)

    for name in CHECKPOINTS:

        metric = results[name]

        print(f"\n{name} MODEL")

        print(
            f"Correct: {metric['correct']}"
            f"/{metric['total']}"
        )

        print("Confusion matrix:")

        for matrix_row in metric[
            "confusion_matrix"
        ]:

            print(matrix_row)

    paired = {}

    print("\nPAIRED COMPARISONS")

    for name in ["Original", "V1", "V2"]:

        key = f"{name}_vs_V3"

        paired[key] = paired_comparison(
            rows,
            name,
            "V3"
        )

        print(f"\n{key}")

        for k, v in paired[key].items():

            print(f"  {k}: {v}")

    return {
        "model_metrics": results,
        "paired_comparisons": paired
    }


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 75)

    print(
        "AGROLENS POTATO EXTERNAL "
        "FOUR-MODEL COMPARISON"
    )

    print("=" * 75)

    print("Device:", DEVICE)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    rows = load_images()

    print(
        f"Verified unchanged images: {len(rows)}"
    )

    loaded_models = {}

    for name, path in CHECKPOINTS.items():

        print(f"Loading {name}...")

        loaded_models[name] = load_model(
            name,
            path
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

        uncertain = (
            actual, path.name
        ) in UNCERTAIN_LABELS

        result = {
            "image": row["image"],
            "actual": actual,
            "visual_label_concern": uncertain
        }

        print(f"\n{row['image']}")

        for name, loaded in loaded_models.items():

            model, transform, indices = loaded

            prediction, confidence = predict(
                image,
                model,
                transform,
                indices
            )

            result[
                f"{name}_prediction"
            ] = prediction

            result[
                f"{name}_confidence"
            ] = confidence

            result[
                f"{name}_correct"
            ] = prediction == actual

            print(
                f"  {name:8s}: "
                f"{prediction}"
                f" | {confidence:.2%}"
            )

        predictions.append(result)

    plausible = [
        row for row in predictions
        if not row["visual_label_concern"]
    ]

    if len(plausible) != 16:

        raise ValueError(
            f"Expected 16 visually plausible "
            f"images, found {len(plausible)}"
        )

    all_results = evaluate_and_print(
        "ALL 20 EXTERNAL PHOTOGRAPHS",
        predictions
    )

    subset_results = evaluate_and_print(
        "16 VISUALLY PLAUSIBLE PHOTOGRAPHS",
        plausible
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
        "crop": "Potato",

        "evaluation_type":
            "Preliminary external screening",

        "source_labels_verified": False,

        "class_names": CLASSES,

        "checkpoints": {
            name: str(path)
            for name, path in CHECKPOINTS.items()
        },

        "all_20_images":
            all_results,

        "visually_plausible_16_images":
            subset_results,

        "limitations": [
            "Small external evaluation sample.",
            "Source labels not independently verified.",
            "Visual review is not diagnostic proof.",
            "Hash checks cannot detect all duplicates.",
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

    print(
        "POTATO EXTERNAL COMPARISON COMPLETE"
    )

    print("=" * 75)

    print("Reports saved to:", OUTPUT)

    print("All four checkpoints preserved.")

    print("No training performed.")

    print("No photographs modified.")

    print("Original application preserved.")

    print(
        "IMPORTANT: Results measure agreement "
        "with unverified assigned labels."
    )


if __name__ == "__main__":

    main()
