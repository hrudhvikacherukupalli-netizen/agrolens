import torch
import torch.nn as nn

from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader


# =========================
# SETTINGS
# =========================

TEST_DIR = "plant_data/test"
MODEL_PATH = "plant_disease_model.pth"

BATCH_SIZE = 32


# =========================
# DEVICE
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


# =========================
# LOAD SAVED MODEL
# =========================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

class_names = checkpoint["class_names"]
num_classes = checkpoint["num_classes"]


# =========================
# RECREATE MODEL
# =========================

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
# TEST MODEL
# =========================

correct = 0
total = 0


print("\nTesting model...\n")


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()


test_accuracy = 100 * correct / total


# =========================
# RESULTS
# =========================

print("=" * 40)
print("FINAL TEST RESULTS")
print("=" * 40)

print(f"Correct predictions: {correct}/{total}")
print(f"Test Accuracy: {test_accuracy:.2f}%")

print("=" * 40)