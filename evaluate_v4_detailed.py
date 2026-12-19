import torch
import torch.nn as nn

from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader

from sklearn.metrics import confusion_matrix, classification_report


# =========================
# SETTINGS
# =========================

TEST_DIR = "plant_data/test"
MODEL_PATH = "plant_disease_model_v4.pth"

BATCH_SIZE = 32


# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing device: {device}")


# =========================
# LOAD TEST DATA
# =========================

weights = MobileNet_V2_Weights.IMAGENET1K_V1

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=weights.transforms()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_dataset.classes


# =========================
# LOAD MODEL
# =========================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

num_classes = checkpoint["num_classes"]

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


# =========================
# MAKE PREDICTIONS
# =========================

all_labels = []
all_predictions = []

print("\nTesting model...\n")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())


# =========================
# CONFUSION MATRIX
# =========================

matrix = confusion_matrix(
    all_labels,
    all_predictions
)

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print("\nRows = actual class")
print("Columns = predicted class\n")

print("Class numbers:")
for i, name in enumerate(class_names):
    print(f"{i}: {name}")

print("\nMatrix:")
print(matrix)


# =========================
# CLASSIFICATION REPORT
# =========================

print("\n")
print("=" * 70)
print("PER-CLASS RESULTS")
print("=" * 70)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    digits=2
)

print(report)


# =========================
# PER-CLASS ACCURACY
# =========================

print("=" * 70)
print("PER-CLASS ACCURACY")
print("=" * 70)

for i, class_name in enumerate(class_names):

    actual_count = matrix[i].sum()

    correct_count = matrix[i][i]

    accuracy = (
        100 * correct_count / actual_count
        if actual_count > 0
        else 0
    )

    print(
        f"{class_name}: "
        f"{correct_count}/{actual_count} "
        f"({accuracy:.2f}%)"
    )


print("\nEvaluation complete!")
