import csv
import json
import hashlib
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageOps
import imagehash


ROOT = Path(r"C:\AgroLens\AgroLens")

CROP = "Potato"

TEST_DIR = ROOT / "final_independent_test"

ORIGINAL_MODEL = ROOT / "plant_disease_model.pth"

NEW_MODEL = (
    ROOT / "final_models_v1"
    / CROP / "best_model.pth"
)

ORIGINAL_DATA = ROOT / "plant_data"

REPORT_DIR = ROOT / "independent_comparison"

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

HASH_THRESHOLD = 6

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(65536), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_image(path):

    with Image.open(path) as img:

        return ImageOps.exif_transpose(
            img
        ).convert("RGB")


def image_hashes(path):

    img = load_image(path)

    return (
        sha256_file(path),
        int(str(imagehash.phash(img)), 16)
    )


def collect_test_images():

    rows = []

    for label in CLASSES:

        folder = TEST_DIR / label

        if not folder.is_dir():
            raise RuntimeError(
                f"Missing folder: {folder}"
            )

        for path in sorted(folder.iterdir()):

            if (
                path.is_file()
                and path.suffix.lower() in EXTENSIONS
            ):

                sha, phash = image_hashes(path)

                rows.append({
                    "path": path,
                    "label": label,
                    "sha256": sha,
                    "phash": phash
                })

    return rows


def check_original_overlap(rows):

    print("\n" + "=" * 65)
    print("CHECKING ORIGINAL DATASET OVERLAP")
    print("=" * 65)

    if not ORIGINAL_DATA.is_dir():

        raise RuntimeError(
            "Original plant_data folder not found."
        )

    old_files = sorted(
        p for p in ORIGINAL_DATA.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    if not old_files:

        raise RuntimeError(
            "No original dataset images found."
        )

    print("Original dataset images:", len(old_files))

    flagged = set()
    overlaps = []
    unreadable = []

    for index, path in enumerate(old_files, 1):

        try:

            sha, phash = image_hashes(path)

        except Exception as e:

            unreadable.append({
                "path": str(path),
                "error": str(e)
            })

            continue

        for row in rows:

            distance = (
                row["phash"] ^ phash
            ).bit_count()

            exact = row["sha256"] == sha

            if exact or distance <= HASH_THRESHOLD:

                flagged.add(str(row["path"]))

                overlaps.append({
                    "evaluation_image": str(row["path"]),
                    "evaluation_class": row["label"],
                    "original_image": str(path),
                    "exact_duplicate": exact,
                    "hash_distance": distance
                })

        if index % 250 == 0:

            print(
                f"Checked {index}/{len(old_files)}",
                end="\r",
                flush=True
            )

    print(
        f"\nChecked {len(old_files)} original images."
    )

    eligible = [
        row for row in rows
        if str(row["path"]) not in flagged
    ]

    print("Unreadable original images:", len(unreadable))
    print("Flagged evaluation images:", len(flagged))
    print("Eligible evaluation images:", len(eligible))

    for path in sorted(flagged):

        print("EXCLUDED:", path)

    REPORT_DIR.mkdir(exist_ok=True)

    with (
        REPORT_DIR / "Potato_original_overlap.json"
    ).open("w", encoding="utf-8") as f:

        json.dump({
            "overlaps": overlaps,
            "unreadable_original_images": unreadable
        }, f, indent=2)

    return eligible


def load_original_model():

    checkpoint = torch.load(
        ORIGINAL_MODEL,
        map_location="cpu",
        weights_only=True
    )

    names = list(checkpoint["class_names"])

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    transform = (
        models.MobileNet_V2_Weights
        .IMAGENET1K_V1.transforms()
    )

    indices = [
        names.index(label)
        for label in CLASSES
    ]

    return model, transform, indices


def load_new_model():

    checkpoint = torch.load(
        NEW_MODEL,
        map_location="cpu",
        weights_only=True
    )

    names = list(checkpoint["class_names"])

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    size = checkpoint.get("image_size", 224)

    if isinstance(size, int):
        size = (size, size)

    transform = transforms.Compose([
        transforms.Resize(tuple(size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=checkpoint["mean"],
            std=checkpoint["std"]
        )
    ])

    indices = [
        names.index(label)
        for label in CLASSES
    ]

    return model, transform, indices


@torch.inference_mode()
def predict(model, transform, indices, img):

    tensor = transform(img).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    logits = model(tensor)

    selected_logits = logits[:, indices]

    probabilities = torch.softmax(
        selected_logits, dim=1
    )[0]

    confidence, index = probabilities.max(dim=0)

    return (
        CLASSES[index.item()],
        confidence.item()
    )


def calculate_metrics(actual, predicted):

    n = len(CLASSES)

    matrix = [
        [0 for _ in range(n)]
        for _ in range(n)
    ]

    for a, p in zip(actual, predicted):

        matrix[CLASSES.index(a)][CLASSES.index(p)] += 1

    correct = sum(
        matrix[i][i] for i in range(n)
    )

    total = len(actual)

    per_class = {}

    recalls = []
    f1_scores = []

    for i, label in enumerate(CLASSES):

        tp = matrix[i][i]

        support = sum(matrix[i])

        predicted_count = sum(
            matrix[j][i] for j in range(n)
        )

        precision = (
            tp / predicted_count
            if predicted_count else 0.0
        )

        recall = (
            tp / support
            if support else None
        )

        f1 = (
            2 * tp / (support + predicted_count)
            if support + predicted_count else 0.0
        )

        if support:

            recalls.append(recall)
            f1_scores.append(f1)

        per_class[label] = {
            "correct": tp,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "balanced_accuracy": (
            sum(recalls) / len(recalls)
        ),
        "macro_f1": (
            sum(f1_scores) / len(f1_scores)
        ),
        "per_class": per_class,
        "confusion_matrix": matrix
    }


def print_metrics(title, metrics):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    print(
        f"Correct: {metrics['correct']}"
        f"/{metrics['total']}"
    )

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

    print("\nPer-class results:")

    for label, values in metrics["per_class"].items():

        if values["support"] == 0:

            print(label, "NOT TESTED")

            continue

        print(
            f"{label:30} "
            f"{values['correct']}/{values['support']} "
            f"Recall: {values['recall'] * 100:.2f}% "
            f"F1: {values['f1'] * 100:.2f}%"
        )

    print("\nConfusion matrix:")
    print("Class order:", CLASSES)

    for label, row in zip(
        CLASSES, metrics["confusion_matrix"]
    ):

        print(label, row)


def main():

    print("=" * 65)
    print("AGROLENS INDEPENDENT POTATO MODEL COMPARISON")
    print("=" * 65)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    for path in [ORIGINAL_MODEL, NEW_MODEL]:

        if not path.is_file():

            raise FileNotFoundError(path)

    rows = collect_test_images()

    print("\nCollected evaluation images:", len(rows))

    counts = Counter(
        row["label"] for row in rows
    )

    for label in CLASSES:

        print(label, counts[label])

    rows = check_original_overlap(rows)

    if not rows:

        raise RuntimeError(
            "No eligible evaluation images remain."
        )

    print("\nFinal evaluation distribution:")

    counts = Counter(
        row["label"] for row in rows
    )

    for label in CLASSES:

        print(label, counts[label])

    print("\nLoading original MobileNetV2...")

    old_model, old_transform, old_indices = (
        load_original_model()
    )

    print("Loading new EfficientNet-B0...")

    new_model, new_transform, new_indices = (
        load_new_model()
    )

    results = []

    print("\nEvaluating both models...")

    for index, row in enumerate(rows, 1):

        img = load_image(row["path"])

        old_pred, old_conf = predict(
            old_model,
            old_transform,
            old_indices,
            img
        )

        new_pred, new_conf = predict(
            new_model,
            new_transform,
            new_indices,
            img
        )

        results.append({
            "image": str(row["path"]),
            "actual": row["label"],
            "original_prediction": old_pred,
            "original_confidence": old_conf,
            "original_correct": old_pred == row["label"],
            "new_prediction": new_pred,
            "new_confidence": new_conf,
            "new_correct": new_pred == row["label"]
        })

        print(
            f"[{index}/{len(rows)}] "
            f"{row['path'].name} | "
            f"Original: "
            f"{'CORRECT' if old_pred == row['label'] else 'WRONG'}"
            f" | New: "
            f"{'CORRECT' if new_pred == row['label'] else 'WRONG'}"
        )

    actual = [
        row["actual"] for row in results
    ]

    original_predictions = [
        row["original_prediction"]
        for row in results
    ]

    new_predictions = [
        row["new_prediction"]
        for row in results
    ]

    old_metrics = calculate_metrics(
        actual, original_predictions
    )

    new_metrics = calculate_metrics(
        actual, new_predictions
    )

    print_metrics(
        "ORIGINAL MOBILENETV2",
        old_metrics
    )

    print_metrics(
        "NEW EFFICIENTNET-B0",
        new_metrics
    )

    both_correct = sum(
        r["original_correct"] and r["new_correct"]
        for r in results
    )

    only_original = sum(
        r["original_correct"] and not r["new_correct"]
        for r in results
    )

    only_new = sum(
        not r["original_correct"] and r["new_correct"]
        for r in results
    )

    both_wrong = sum(
        not r["original_correct"] and not r["new_correct"]
        for r in results
    )

    difference = (
        new_metrics["accuracy"]
        - old_metrics["accuracy"]
    ) * 100

    print("\n" + "=" * 65)
    print("HEAD-TO-HEAD COMPARISON")
    print("=" * 65)

    print("Both correct:", both_correct)
    print("Only original correct:", only_original)
    print("Only new correct:", only_new)
    print("Both wrong:", both_wrong)

    print(
        f"New minus original accuracy: "
        f"{difference:+.2f} percentage points"
    )

    if difference > 0:

        print("Higher observed accuracy: EfficientNet-B0")

    elif difference < 0:

        print("Higher observed accuracy: MobileNetV2")

    else:

        print("Observed accuracy: TIED")

    print("\n" + "=" * 65)
    print("INCORRECT PREDICTIONS")
    print("=" * 65)

    for row in results:

        if (
            row["original_correct"]
            and row["new_correct"]
        ):
            continue

        print("\nImage:", row["image"])
        print("Actual:", row["actual"])

        print(
            "Original:",
            row["original_prediction"],
            f"({row['original_confidence'] * 100:.2f}%)"
        )

        print(
            "New:",
            row["new_prediction"],
            f"({row['new_confidence'] * 100:.2f}%)"
        )

    REPORT_DIR.mkdir(exist_ok=True)

    csv_path = (
        REPORT_DIR / "Potato_predictions.csv"
    )

    json_path = (
        REPORT_DIR / "Potato_comparison.json"
    )

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    with json_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump({
            "crop": CROP,
            "class_names": CLASSES,
            "original_model": old_metrics,
            "new_model": new_metrics,
            "accuracy_difference_pp": difference,
            "both_correct": both_correct,
            "only_original_correct": only_original,
            "only_new_correct": only_new,
            "both_wrong": both_wrong
        }, f, indent=2)

    print("\nPrediction report:", csv_path)
    print("Comparison report:", json_path)

    print("\nNo model checkpoints modified.")
    print("No evaluation images modified or deleted.")
    print("COMPARISON COMPLETE")


if __name__ == "__main__":
    main()