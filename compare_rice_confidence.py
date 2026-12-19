
import torch
import torch.nn as nn

from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader


VALID_DIR = "plant_data/valid"

MODEL_PATHS = {
    "Original": "plant_disease_model.pth",
    "V4": "plant_disease_model_v4.pth"
}

BATCH_SIZE = 32

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

weights = MobileNet_V2_Weights.IMAGENET1K_V1

dataset = datasets.ImageFolder(
    VALID_DIR,
    transform=weights.transforms()
)

class_names = dataset.classes

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

brown_idx = class_names.index("Rice___Brown_Spot")
healthy_idx = class_names.index("Rice___Healthy")
blast_idx = class_names.index("Rice___Leaf_Blast")

rice_indices = [brown_idx, healthy_idx, blast_idx]
disease_indices = [brown_idx, blast_idx]


def load_model(path):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["class_names"] != class_names:
        raise ValueError(
            f"Class order mismatch: {path}"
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


def collect_predictions(model):
    all_probabilities = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            all_probabilities.append(
                probabilities.cpu()
            )

            all_labels.append(labels)

    return (
        torch.cat(all_probabilities),
        torch.cat(all_labels)
    )


def evaluate_rice(probabilities, labels, threshold=0.0):
    # Start with ordinary 14-class predictions.
    predictions = probabilities.argmax(dim=1).clone()

    # Threshold adjustment applies ONLY when the
    # original top prediction is Rice Healthy.
    #
    # If the top Rice disease probability is high
    # enough, allow that disease to replace Healthy.
    #
    # A threshold of 0.0 means no adjustment.
    if threshold > 0:
        for i in range(len(predictions)):
            if predictions[i].item() != healthy_idx:
                continue

            disease_probs = probabilities[
                i, disease_indices
            ]

            max_disease_prob, disease_pos = (
                disease_probs.max(dim=0)
            )

            healthy_prob = probabilities[
                i, healthy_idx
            ]

            # Disease-to-Healthy probability ratio.
            ratio = (
                max_disease_prob.item()
                / max(healthy_prob.item(), 1e-8)
            )

            if ratio >= threshold:
                predictions[i] = disease_indices[
                    disease_pos.item()
                ]

    rice_mask = torch.zeros(
        len(labels), dtype=torch.bool
    )

    for idx in rice_indices:
        rice_mask |= labels == idx

    actual = labels[rice_mask]
    predicted = predictions[rice_mask]

    correct = (actual == predicted).sum().item()

    false_healthy = sum(
        (
            (actual == idx)
            & (predicted == healthy_idx)
        ).sum().item()
        for idx in disease_indices
    )

    false_disease = (
        (actual == healthy_idx)
        & (
            (predicted == brown_idx)
            | (predicted == blast_idx)
        )
    ).sum().item()

    disease_total = sum(
        (actual == idx).sum().item()
        for idx in disease_indices
    )

    disease_correct = sum(
        (
            (actual == idx)
            & (predicted == idx)
        ).sum().item()
        for idx in disease_indices
    )

    return {
        "accuracy": correct / len(actual),
        "disease_recall":
            disease_correct / disease_total,
        "false_healthy": false_healthy,
        "false_disease": false_disease
    }


print("\nRICE CONFIDENCE ANALYSIS")
print("=" * 70)

for model_name, model_path in MODEL_PATHS.items():
    print(f"\nMODEL: {model_name}")

    model = load_model(model_path)

    probabilities, labels = collect_predictions(model)

    print(
        "\nThreshold | Accuracy | Disease Recall "
        "| Missed Disease | False Alarms"
    )

    print("-" * 70)

    for threshold in [
        0.0, 0.3, 0.5, 0.7, 0.9
    ]:
        metrics = evaluate_rice(
            probabilities,
            labels,
            threshold
        )

        print(
            f"{threshold:9.1f} | "
            f"{metrics['accuracy'] * 100:7.2f}% | "
            f"{metrics['disease_recall'] * 100:12.2f}% | "
            f"{metrics['false_healthy']:14d} | "
            f"{metrics['false_disease']:12d}"
        )

print("\nAnalysis complete.")

# ==========================================
# REVERSE THRESHOLD ANALYSIS — V4 ONLY
# ==========================================

print("\nV4 REVERSE THRESHOLD ANALYSIS")
print("=" * 70)

v4_model = load_model(MODEL_PATHS["V4"])
probabilities, labels = collect_predictions(v4_model)

print(
    "Threshold | Accuracy | Disease Recall "
    "| Missed Disease | False Alarms"
)
print("-" * 70)

for threshold in [0.0, 1.0, 1.2, 1.5, 2.0, 3.0]:

    predictions = probabilities.argmax(dim=1).clone()

    if threshold > 0:
        for i in range(len(predictions)):
            predicted = predictions[i].item()

            # Only reconsider Rice Brown Spot
            # and Rice Leaf Blast predictions.
            if predicted not in disease_indices:
                continue

            disease_prob = probabilities[i, predicted].item()
            healthy_prob = probabilities[i, healthy_idx].item()

            ratio = disease_prob / max(healthy_prob, 1e-8)

            if ratio < threshold:
                predictions[i] = healthy_idx

    rice_mask = torch.zeros(
        len(labels), dtype=torch.bool
    )

    for idx in rice_indices:
        rice_mask |= labels == idx

    actual = labels[rice_mask]
    predicted = predictions[rice_mask]

    correct = (actual == predicted).sum().item()

    false_healthy = sum(
        (
            (actual == idx)
            & (predicted == healthy_idx)
        ).sum().item()
        for idx in disease_indices
    )

    false_disease = (
        (actual == healthy_idx)
        & (
            (predicted == brown_idx)
            | (predicted == blast_idx)
        )
    ).sum().item()

    disease_total = sum(
        (actual == idx).sum().item()
        for idx in disease_indices
    )

    disease_correct = sum(
        (
            (actual == idx)
            & (predicted == idx)
        ).sum().item()
        for idx in disease_indices
    )

    print(
        f"{threshold:9.1f} | "
        f"{100 * correct / len(actual):7.2f}% | "
        f"{100 * disease_correct / disease_total:12.2f}% | "
        f"{false_healthy:14d} | "
        f"{false_disease:12d}"
    )

print("\nReverse analysis complete.")
