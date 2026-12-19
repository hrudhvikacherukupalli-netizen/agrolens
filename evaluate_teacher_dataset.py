
from pathlib import Path
from collections import defaultdict
import csv

import torch
from torch import nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

MODEL_PATH = Path("plant_disease_model.pth")
DATASET_PATH = Path("AgroLens_Evaluation_Dataset")
REPORT_PATH = Path("teacher_evaluation_results.csv")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ------------------------------------------------------------
# LOAD MODEL - SAME AS app.py
# ------------------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]
num_classes = checkpoint["num_classes"]

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

transform = MobileNet_V2_Weights.IMAGENET1K_V1.transforms()


# ------------------------------------------------------------
# EVALUATE DATASET
# ------------------------------------------------------------

if not DATASET_PATH.is_dir():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

results = []
class_stats = defaultdict(lambda: [0, 0])
crop_stats = defaultdict(lambda: [0, 0])

folders = sorted(
    p for p in DATASET_PATH.iterdir()
    if p.is_dir()
)

with torch.inference_mode():

    for folder in folders:

        actual_class = folder.name

        if actual_class not in class_names:
            raise ValueError(
                f"Unknown class folder: {actual_class}"
            )

        crop = actual_class.split("___", 1)[0]

        allowed_indices = [
            i for i, name in enumerate(class_names)
            if name.startswith(crop + "___")
        ]

        images = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = transform(image).unsqueeze(0).to(device)

            output = model(tensor)

            # Same crop filtering as the Streamlit app.
            filtered_output = torch.full_like(
                output, float("-inf")
            )
            filtered_output[:, allowed_indices] = (
                output[:, allowed_indices]
            )

            probabilities = torch.softmax(
                filtered_output, dim=1
            )

            confidence, predicted_index = (
                probabilities.max(dim=1)
            )

            predicted_class = class_names[
                predicted_index.item()
            ]

            confidence_percent = (
                confidence.item() * 100
            )

            correct = predicted_class == actual_class

            class_stats[actual_class][1] += 1
            crop_stats[crop][1] += 1

            if correct:
                class_stats[actual_class][0] += 1
                crop_stats[crop][0] += 1

            results.append({
                "image": str(image_path),
                "crop": crop,
                "actual_class": actual_class,
                "predicted_class": predicted_class,
                "confidence_percent": round(
                    confidence_percent, 2
                ),
                "correct": correct
            })


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

total = len(results)
correct_total = sum(r["correct"] for r in results)

if total == 0:
    raise RuntimeError("No evaluation images found.")

print("\n" + "=" * 55)
print("AGROLENS TEACHER DATASET EVALUATION")
print("=" * 55)

print(
    f"\nOverall: {correct_total}/{total} "
    f"({100 * correct_total / total:.2f}%)"
)

print("\nACCURACY BY CROP")
print("-" * 55)

for crop, (correct, count) in sorted(crop_stats.items()):
    print(
        f"{crop:10s} {correct:3d}/{count:<3d} "
        f"{100 * correct / count:6.2f}%"
    )

print("\nACCURACY BY CLASS")
print("-" * 55)

for name, (correct, count) in sorted(class_stats.items()):
    print(
        f"{name:32s} {correct:2d}/{count:<2d} "
        f"{100 * correct / count:6.2f}%"
    )

print("\nINCORRECT PREDICTIONS")
print("-" * 55)

mistakes = [r for r in results if not r["correct"]]

if not mistakes:
    print("None")
else:
    for r in mistakes:
        print(
            f"{r['image']} | "
            f"Predicted: {r['predicted_class']} | "
            f"Confidence: {r['confidence_percent']:.2f}%"
        )


# ------------------------------------------------------------
# SAVE CSV REPORT
# ------------------------------------------------------------

with REPORT_PATH.open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "crop",
            "actual_class",
            "predicted_class",
            "confidence_percent",
            "correct"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print(f"\nCSV report saved: {REPORT_PATH}")
print("Original model and images were not modified.")
