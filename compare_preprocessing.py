
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageOps

import torch
from torch import nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights


MODEL_PATH = Path("plant_disease_model.pth")

DATASETS = {
    "Teacher held-out": Path("AgroLens_Evaluation_Dataset"),
    "Independent Rice": Path("rice_independent_test"),
    "Internet Wheat": Path("real_world_test"),
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------
# IMAGE PREPROCESSING
# ------------------------------------------------------------

def pad_to_square(image):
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


preprocessing = {
    "Current app": MobileNet_V2_Weights.IMAGENET1K_V1.transforms(),

    "Square padding": transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),

    "Direct resize": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
}


# ------------------------------------------------------------
# LOAD ORIGINAL MODEL
# ------------------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    checkpoint["num_classes"]
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

allowed_by_crop = {}

for crop in ["Corn", "Potato", "Rice", "Wheat"]:
    allowed_by_crop[crop] = [
        i for i, name in enumerate(class_names)
        if name.startswith(crop + "___")
    ]


# ------------------------------------------------------------
# COLLECT IMAGES
# ------------------------------------------------------------

def collect_images(root, wheat_only=False):
    samples = []

    if not root.is_dir():
        print("WARNING: Dataset not found:", root)
        return samples

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        actual_class = folder.name

        if actual_class not in class_names:
            continue

        crop = actual_class.split("___", 1)[0]

        if wheat_only and crop != "Wheat":
            continue

        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                samples.append((path, actual_class, crop))

    return samples


# ------------------------------------------------------------
# RUN COMPARISON
# ------------------------------------------------------------

all_results = {}

with torch.inference_mode():

    for dataset_name, dataset_path in DATASETS.items():

        samples = collect_images(
            dataset_path,
            wheat_only=(dataset_name == "Internet Wheat")
        )

        print("\n" + "=" * 65)
        print("DATASET:", dataset_name)
        print("Images:", len(samples))
        print("=" * 65)

        if not samples:
            continue

        all_results[dataset_name] = {}

        for method_name, transform in preprocessing.items():

            correct = 0
            total = 0

            crop_stats = defaultdict(lambda: [0, 0])
            class_stats = defaultdict(lambda: [0, 0])

            for image_path, actual_class, crop in samples:

                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    tensor = transform(image).unsqueeze(0).to(device)

                output = model(tensor)

                # Restrict predictions to the selected crop.
                allowed = allowed_by_crop[crop]

                filtered = torch.full_like(
                    output, float("-inf")
                )

                filtered[:, allowed] = output[:, allowed]

                predicted_index = filtered.argmax(dim=1).item()
                predicted_class = class_names[predicted_index]

                is_correct = predicted_class == actual_class

                total += 1
                crop_stats[crop][1] += 1
                class_stats[actual_class][1] += 1

                if is_correct:
                    correct += 1
                    crop_stats[crop][0] += 1
                    class_stats[actual_class][0] += 1

            accuracy = 100 * correct / total

            all_results[dataset_name][method_name] = (
                correct, total, accuracy
            )

            print(
                f"\n{method_name}: "
                f"{correct}/{total} = {accuracy:.2f}%"
            )

            for crop, (c, n) in sorted(crop_stats.items()):
                print(
                    f"  {crop}: {c}/{n} "
                    f"({100 * c / n:.2f}%)"
                )

            if dataset_name != "Teacher held-out":
                print("  Class breakdown:")

                for name, (c, n) in sorted(class_stats.items()):
                    print(
                        f"    {name}: {c}/{n} "
                        f"({100 * c / n:.2f}%)"
                    )


# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL PREPROCESSING COMPARISON")
print("=" * 65)

for dataset_name, methods in all_results.items():

    print("\n" + dataset_name)

    for method_name, (correct, total, accuracy) in methods.items():
        print(
            f"  {method_name:16s} "
            f"{correct:3d}/{total:<3d} "
            f"{accuracy:6.2f}%"
        )

print("\nNo model checkpoints or app files were modified.")
