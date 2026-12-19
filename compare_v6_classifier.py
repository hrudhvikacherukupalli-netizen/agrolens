
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models


# ==========================================
# AGROLENS MODEL COMPARISON
# ==========================================

ROOT = Path(r"C:\AgroLens\AgroLens")

MODEL_PATHS = {
    "Original": ROOT / "plant_disease_model.pth",
    "V6 Classifier": (
        ROOT / "plant_disease_model_v6_classifier.pth"
    ),
}

DATASETS = {
    "Teacher evaluation": (
        ROOT / "AgroLens_Evaluation_Dataset"
    ),
    "Rice Google photos": (
        ROOT / "rice_google_test"
    ),
    "Rice field": (
        ROOT / "rice_independent_test"
    ),
}

# We will discover the Wheat folder below.
WHEAT_CANDIDATES = [
    ROOT / "real_world_test",
    ROOT / "wheat_real_world_test",
    ROOT / "wheat_field_test",
    ROOT / "wheat_real_world",
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

transform = (
    models.MobileNet_V2_Weights
    .IMAGENET1K_V1.transforms()
)


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(class_names),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, class_names


def get_images(folder):
    if not folder.is_dir():
        print("MISSING DATASET:", folder)
        return []

    samples = []

    for class_folder in sorted(folder.iterdir()):
        if not class_folder.is_dir():
            continue

        class_name = class_folder.name

        for path in sorted(class_folder.rglob("*")):
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            ):
                samples.append((path, class_name))

    return samples


@torch.no_grad()
def predict(model, class_names, image_path, crop):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0)

    tensor = tensor.to(device)

    logits = model(tensor)[0]

    # Match app behavior: select only classes
    # belonging to the chosen crop.
    allowed_indices = [
        index
        for index, name in enumerate(class_names)
        if name.startswith(crop + "___")
    ]

    if not allowed_indices:
        raise ValueError(
            f"No classes found for crop: {crop}"
        )

    selected_logits = logits[allowed_indices]
    selected_index = selected_logits.argmax().item()

    return class_names[
        allowed_indices[selected_index]
    ]


def evaluate_dataset(
    dataset_name,
    samples,
    models_loaded,
):
    print(
        f"\n{'=' * 60}\n"
        f"{dataset_name}: {len(samples)} images\n"
        f"{'=' * 60}"
    )

    if not samples:
        return

    for model_name, (model, class_names) in (
        models_loaded.items()
    ):
        correct = 0
        per_class = Counter()
        per_class_correct = Counter()

        for image_path, true_class in samples:
            if true_class not in class_names:
                print(
                    "Skipping unknown class:",
                    true_class,
                )
                continue

            crop = true_class.split("___")[0]

            predicted = predict(
                model,
                class_names,
                image_path,
                crop,
            )

            per_class[true_class] += 1

            if predicted == true_class:
                correct += 1
                per_class_correct[true_class] += 1

        total = sum(per_class.values())

        print(f"\nMODEL: {model_name}")
        print(
            f"Overall: {correct}/{total} = "
            f"{100 * correct / max(1, total):.2f}%"
        )

        for class_name in sorted(per_class):
            class_total = per_class[class_name]
            class_correct = (
                per_class_correct[class_name]
            )

            print(
                f"  {class_name}: "
                f"{class_correct}/{class_total} = "
                f"{100 * class_correct / class_total:.2f}%"
            )


def main():
    models_loaded = {
        name: load_model(path)
        for name, path in MODEL_PATHS.items()
    }

    original_classes = models_loaded[
        "Original"
    ][1]

    v6_classes = models_loaded[
        "V6 Classifier"
    ][1]

    if original_classes != v6_classes:
        raise ValueError(
            "Model class orders do not match."
        )

    # Locate Wheat data, if available.
    for folder in WHEAT_CANDIDATES:
        if folder.is_dir():
            DATASETS["Wheat field"] = folder
            break

    if "Wheat field" not in DATASETS:
        print(
            "\nWheat field folder not found under "
            "the expected names."
        )
        print(
            "We will evaluate the other datasets "
            "first."
        )

    for dataset_name, folder in DATASETS.items():
        samples = get_images(folder)

        evaluate_dataset(
            dataset_name,
            samples,
            models_loaded,
        )

    print(
        "\nComparison finished. "
        "No model or dataset files were modified."
    )


if __name__ == "__main__":
    main()

