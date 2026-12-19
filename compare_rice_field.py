
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader


# ============================================================
# SETTINGS
# ============================================================

TEST_DIR = Path("rice_independent_test")

MODELS = {
    "ORIGINAL": "plant_disease_model.pth",
    "V5": "plant_disease_model_v5.pth",
}

RICE_CLASSES = [
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast",
    "Rice___Neck_Blast",
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# PREPROCESSING
# ============================================================

class PadToSquare:
    def __call__(self, image):
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        width, height = image.size
        side = max(width, height)

        left = (side - width) // 2
        top = (side - height) // 2
        right = side - width - left
        bottom = side - height - top

        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=(128, 128, 128),
        )


original_transform = (
    MobileNet_V2_Weights.IMAGENET1K_V1.transforms()
)

v5_transform = transforms.Compose([
    PadToSquare(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model_name, model_path, transform):

    print("\n" + "=" * 65)
    print(f"{model_name} — INDEPENDENT RICE FIELD TEST")
    print("=" * 65)

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        checkpoint["num_classes"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    dataset = datasets.ImageFolder(
        str(TEST_DIR),
        transform=transform,
    )

    print("Test folders:", dataset.classes)
    print("Images:", len(dataset))

    # Dataset has only 3 Rice classes, but model has 14.
    # Map labels by CLASS NAME, not by numeric index.

    for folder_name in dataset.classes:
        if folder_name not in class_names:
            raise ValueError(
                f"Unknown class: {folder_name}"
            )

    rice_indices = [
        class_names.index(name)
        for name in RICE_CLASSES
    ]

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    correct = Counter()
    total = Counter()
    mistakes = Counter()

    with torch.inference_mode():

        for images, labels in loader:

            outputs = model(images.to(device))

            # Match AgroLens crop selection:
            # Only Rice conditions can be predicted.

            rice_outputs = outputs[:, rice_indices]

            predicted_positions = (
                rice_outputs.argmax(dim=1)
                .cpu()
                .tolist()
            )

            for actual_idx, predicted_pos in zip(
                labels.tolist(),
                predicted_positions,
            ):

                # Convert ImageFolder index to class name.
                actual_name = dataset.classes[actual_idx]

                # Convert Rice-only position to class name.
                predicted_name = RICE_CLASSES[predicted_pos]

                total[actual_name] += 1

                if actual_name == predicted_name:
                    correct[actual_name] += 1
                else:
                    mistakes[
                        (actual_name, predicted_name)
                    ] += 1

    print("\nRESULTS BY CLASS")
    print("-" * 65)

    for name in dataset.classes:

        hits = correct[name]
        count = total[name]

        accuracy = (
            100.0 * hits / count
            if count else 0.0
        )

        print(
            f"{name}: "
            f"{hits}/{count} "
            f"({accuracy:.2f}%)"
        )

    total_hits = sum(correct.values())
    total_images = sum(total.values())

    overall_accuracy = (
        100.0 * total_hits / total_images
        if total_images else 0.0
    )

    print("\nOVERALL")
    print("-" * 65)

    print(
        f"{total_hits}/{total_images} "
        f"({overall_accuracy:.2f}%)"
    )

    print("\nMISCLASSIFICATIONS")
    print("-" * 65)

    if not mistakes:
        print("None")
    else:
        for (actual, predicted), count in (
            mistakes.most_common()
        ):
            print(
                f"{actual} -> {predicted}: {count}"
            )

    return overall_accuracy


# ============================================================
# RUN COMPARISON
# ============================================================

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Missing test directory: {TEST_DIR}"
    )

print("\nAGROLENS — INDEPENDENT RICE FIELD COMPARISON")

original_accuracy = evaluate_model(
    "ORIGINAL",
    MODELS["ORIGINAL"],
    original_transform,
)

v5_accuracy = evaluate_model(
    "V5",
    MODELS["V5"],
    v5_transform,
)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

print(f"Original: {original_accuracy:.2f}%")
print(f"V5:       {v5_accuracy:.2f}%")
print(
    f"Difference: "
    f"{v5_accuracy - original_accuracy:+.2f} percentage points"
)

print("\nNo app, training data, or model files were modified.")
