
from pathlib import Path
from collections import Counter

import torch
from torch import nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = Path("plant_disease_model_v4.pth")
DATA_PATH = Path("improvement_data")
BATCH_SIZE = 32

# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# ==========================================
# LOAD THE ORIGINAL CLASS NAMES
# ==========================================

original_data = datasets.ImageFolder(
    "plant_data/train"
)

class_names = original_data.classes

print("Original model classes:", len(class_names))

if len(class_names) != 14:
    raise RuntimeError(
        f"Expected 14 classes, found {len(class_names)}"
    )

# ==========================================
# PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ==========================================
# LOAD NEW WHEAT IMAGES
# ==========================================

dataset = datasets.ImageFolder(
    DATA_PATH,
    transform=transform,
    allow_empty=True
)

print("New images:", len(dataset))

if len(dataset) != 367:
    raise RuntimeError(
        f"Expected 367 images, found {len(dataset)}"
    )

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# LOAD ORIGINAL MODEL
# ==========================================

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(class_names)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

# Support both raw state dictionaries and
# checkpoints containing a model_state_dict.

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model = model.to(device)
model.eval()

# ==========================================
# EVALUATE
# ==========================================

results = {
    "Wheat___Brown_Rust": Counter(),
    "Wheat___Yellow_Rust": Counter()
}

correct = Counter()
total = Counter()
confidences = {
    "Wheat___Brown_Rust": [],
    "Wheat___Yellow_Rust": []
}

with torch.inference_mode():

    for images, labels in loader:

        images = images.to(device)

        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)

        confidence, predictions = probabilities.max(dim=1)

        for label_idx, pred_idx, conf in zip(
            labels.tolist(),
            predictions.cpu().tolist(),
            confidence.cpu().tolist()
        ):

            true_class = dataset.classes[label_idx]
            predicted_class = class_names[pred_idx]

            results[true_class][predicted_class] += 1

            total[true_class] += 1

            if true_class == predicted_class:
                correct[true_class] += 1

            confidences[true_class].append(conf)

# ==========================================
# REPORT
# ==========================================

print("\n" + "=" * 65)
print("ORIGINAL MODEL — NEW WHEAT DATASET BASELINE")
print("=" * 65)

for true_class in [
    "Wheat___Brown_Rust",
    "Wheat___Yellow_Rust"
]:

    count = total[true_class]
    hits = correct[true_class]

    accuracy = 100 * hits / count if count else 0

    avg_conf = (
        100 * sum(confidences[true_class]) / count
        if count else 0
    )

    print()
    print("True class:", true_class)
    print(f"Correct: {hits}/{count}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Average prediction confidence: {avg_conf:.2f}%")

    print("Predictions:")

    for predicted_class, prediction_count in (
        results[true_class].most_common()
    ):
        print(
            f"  {predicted_class}: {prediction_count}"
        )

overall_correct = sum(correct.values())
overall_total = sum(total.values())

print("\n" + "-" * 65)

print(
    f"Overall accuracy: "
    f"{overall_correct}/{overall_total} "
    f"({100 * overall_correct / overall_total:.2f}%)"
)

print("\nEvaluation complete.")
print("No model weights or image files were modified.")
