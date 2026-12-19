
import torch
import torch.nn as nn

from pathlib import Path
from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader


# ==========================================
# SETTINGS
# ==========================================

DATA_DIR = "real_world_test"

MODEL_PATHS = {
    "Original": "plant_disease_model.pth",
    "V4": "plant_disease_model_v4.pth"
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# LOAD REAL-WORLD IMAGES
# ==========================================

dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=MobileNet_V2_Weights.IMAGENET1K_V1.transforms(),
    allow_empty=True
)

class_names = dataset.classes

wheat_indices = {
    i for i, name in enumerate(class_names)
    if name.startswith("Wheat___")
}

wheat_samples = [
    (path, label)
    for path, label in dataset.samples
    if label in wheat_indices
]

print("Real-world Wheat images:", len(wheat_samples))

if not wheat_samples:
    raise ValueError("No Wheat images found")


# ==========================================
# LOAD MODEL
# ==========================================

def load_model(model_path):
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["class_names"] != class_names:
        raise ValueError(
            f"Class order mismatch: {model_path}"
        )

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        checkpoint["num_classes"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model


# ==========================================
# EVALUATE EACH IMAGE
# ==========================================

for model_name, model_path in MODEL_PATHS.items():

    print("\n" + "=" * 75)
    print("MODEL:", model_name)
    print("=" * 75)

    model = load_model(model_path)

    correct = 0
    total = 0

    per_class = {
        name: {"correct": 0, "total": 0}
        for name in class_names
        if name.startswith("Wheat___")
    }

    with torch.no_grad():
        for path, actual_idx in wheat_samples:

            image, _ = dataset[
                dataset.samples.index((path, actual_idx))
            ]

            image = image.unsqueeze(0).to(device)

            outputs = model(image)
            probabilities = torch.softmax(
                outputs, dim=1
            )[0]

            confidence, predicted_idx = (
                probabilities.max(dim=0)
            )

            predicted_idx = predicted_idx.item()
            confidence = confidence.item() * 100

            actual_name = class_names[actual_idx]
            predicted_name = class_names[predicted_idx]

            is_correct = predicted_idx == actual_idx

            total += 1
            per_class[actual_name]["total"] += 1

            if is_correct:
                correct += 1
                per_class[actual_name]["correct"] += 1

            status = "CORRECT" if is_correct else "WRONG"

            print(f"\nImage: {Path(path).name}")
            print(f"Actual: {actual_name}")
            print(f"Predicted: {predicted_name}")
            print(f"Confidence: {confidence:.2f}%")
            print(f"Result: {status}")

    print("\n" + "-" * 75)
    print("SUMMARY")
    print("-" * 75)

    print(f"Overall: {correct}/{total} correct")

    for name, results in per_class.items():
        if results["total"] > 0:
            print(
                f"{name}: "
                f"{results['correct']}/{results['total']} correct"
            )

print("\nReal-world Wheat evaluation complete.")
