
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V2_Weights


VALID_DIR = "plant_data/valid"

MODELS = {
    "ORIGINAL": "plant_disease_model.pth",
    "V5": "plant_disease_model_v5.pth"
}

RICE_CLASSES = [
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast",
    "Rice___Neck_Blast"
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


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
            fill=(128, 128, 128)
        )


v5_transform = transforms.Compose([
    PadToSquare(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

original_transform = (
    MobileNet_V2_Weights.IMAGENET1K_V1.transforms()
)


def evaluate_model(model_name, model_path, transform):

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    dataset = datasets.ImageFolder(
        VALID_DIR,
        transform=transform
    )

    if dataset.classes != class_names:
        raise ValueError(
            f"{model_name}: class order mismatch"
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

    rice_indices = [
        class_names.index(name)
        for name in RICE_CLASSES
    ]

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    correct = Counter()
    total = Counter()
    mistakes = Counter()

    with torch.inference_mode():

        for images, labels in loader:

            outputs = model(images.to(device))

            # Match the app's crop selection:
            # compare Rice classes only.
            rice_outputs = outputs[:, rice_indices]

            predicted_positions = (
                rice_outputs.argmax(dim=1).cpu().tolist()
            )

            for actual_idx, predicted_pos in zip(
                labels.tolist(),
                predicted_positions
            ):

                actual_name = class_names[actual_idx]

                if actual_name not in RICE_CLASSES:
                    continue

                predicted_name = RICE_CLASSES[
                    predicted_pos
                ]

                total[actual_name] += 1

                if actual_name == predicted_name:
                    correct[actual_name] += 1
                else:
                    mistakes[
                        (actual_name, predicted_name)
                    ] += 1

    print("\n" + "=" * 60)
    print(model_name, "RICE VALIDATION")
    print("=" * 60)

    for name in RICE_CLASSES:
        count = total[name]
        hits = correct[name]

        accuracy = (
            100 * hits / count
            if count else 0
        )

        print(
            f"{name}: {hits}/{count} "
            f"({accuracy:.2f}%)"
        )

    total_hits = sum(correct.values())
    total_images = sum(total.values())

    print(
        f"\nOverall Rice accuracy: "
        f"{total_hits}/{total_images} "
        f"({100 * total_hits / total_images:.2f}%)"
    )

    print("\nMost common mistakes:")

    for (actual, predicted), count in (
        mistakes.most_common(10)
    ):
        print(
            f"{actual} -> {predicted}: {count}"
        )


print("\nAGROLENS RICE MODEL COMPARISON")

evaluate_model(
    "ORIGINAL",
    MODELS["ORIGINAL"],
    original_transform
)

evaluate_model(
    "V5",
    MODELS["V5"],
    v5_transform
)

print("\nComparison complete.")
print("No models or app files were modified.")
