
from pathlib import Path
from collections import Counter

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps


MODEL_PATH = Path("plant_disease_model_v5.pth")
DATA_DIR = Path("real_world_test")

EXPECTED_CLASSES = [
    "Wheat___Brown_Rust",
    "Wheat___Yellow_Rust"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# Match V5 validation preprocessing.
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


transform = transforms.Compose([
    PadToSquare(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Load V5 without modifying the checkpoint.
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

class_names = checkpoint["class_names"]
num_classes = checkpoint["num_classes"]

if num_classes != 14 or len(class_names) != 14:
    raise RuntimeError("Expected 14 model classes")

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


print("\nAGROLENS V5 REAL-WORLD WHEAT TEST")
print("=" * 65)

overall_correct = 0
overall_total = 0

for expected_class in EXPECTED_CLASSES:

    folder = DATA_DIR / expected_class

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    paths = sorted(
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    if not paths:
        raise RuntimeError(
            f"No images found in {folder}"
        )

    print(f"\nEXPECTED: {expected_class}")
    print("-" * 65)

    correct = 0
    predictions = Counter()

    with torch.inference_mode():
        for path in paths:

            with Image.open(path) as image:
                tensor = transform(image).unsqueeze(0)

            tensor = tensor.to(device)

            output = model(tensor)
            probabilities = torch.softmax(output, dim=1)[0]

            predicted_idx = probabilities.argmax().item()
            predicted_class = class_names[predicted_idx]
            confidence = probabilities[predicted_idx].item() * 100

            predictions[predicted_class] += 1

            is_correct = predicted_class == expected_class

            if is_correct:
                correct += 1

            status = "CORRECT" if is_correct else "WRONG"

            print(
                f"{path.name} | {status} | "
                f"{predicted_class} | {confidence:.2f}%"
            )

    total = len(paths)
    overall_correct += correct
    overall_total += total

    print(f"\nResult: {correct}/{total} correct")
    print("Predictions:", dict(predictions))


print("\n" + "=" * 65)
print(
    f"TOTAL: {overall_correct}/{overall_total} correct "
    f"({100 * overall_correct / overall_total:.2f}%)"
)
print("=" * 65)

print("\nNo model weights or images were modified.")
