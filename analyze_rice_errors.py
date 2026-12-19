
import torch
import torch.nn as nn

from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader
from collections import Counter

MODEL_PATH = "plant_disease_model_v3.pth"
VALID_DIR = "plant_data/valid"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]

dataset = datasets.ImageFolder(
    VALID_DIR,
    transform=MobileNet_V2_Weights.IMAGENET1K_V1.transforms()
)

if dataset.classes != class_names:
    raise ValueError("Validation class order does not match model!")

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    checkpoint["num_classes"]
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False
)

rice_classes = [
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast"
]

mistakes = Counter()
correct = Counter()
total = Counter()

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(device))
        predictions = outputs.argmax(1).cpu()

        for actual, predicted in zip(
            labels.tolist(),
            predictions.tolist()
        ):
            actual_name = class_names[actual]
            predicted_name = class_names[predicted]

            if actual_name not in rice_classes:
                continue

            total[actual_name] += 1

            if actual == predicted:
                correct[actual_name] += 1
            else:
                mistakes[(actual_name, predicted_name)] += 1

print("\nRICE VALIDATION RESULTS")
print("=" * 50)

for name in rice_classes:
    print(
        f"{name}: {correct[name]}/{total[name]} correct"
    )

print("\nMISCLASSIFICATIONS")
print("=" * 50)

for (actual, predicted), count in sorted(
    mistakes.items(),
    key=lambda item: -item[1]
):
    print(f"{actual} -> {predicted}: {count}")

print("\nAnalysis complete!")
