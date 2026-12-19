
import os
import copy
import random

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights


# =========================
# SETTINGS
# =========================

TRAIN_DIR = "plant_data/train"
VALID_DIR = "plant_data/valid"
EXTRA_DIR = "experiment_data"

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

MODEL_PATH = "plant_disease_model_v2.pth"

random.seed(42)
torch.manual_seed(42)


# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing device: {device}")


# =========================
# LOAD DATA
# =========================

weights = MobileNet_V2_Weights.IMAGENET1K_V1
transform = weights.transforms()

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

valid_dataset = datasets.ImageFolder(
    VALID_DIR,
    transform=transform
)

if train_dataset.classes != valid_dataset.classes:
    raise ValueError(
        "Train and validation classes do not match!"
    )

class_names = train_dataset.classes
num_classes = len(class_names)

extra_dataset = datasets.ImageFolder(
    EXTRA_DIR,
    transform=transform
)

extra_class_name = "Rice___Brown_Spot"

if extra_dataset.classes != [extra_class_name]:
    raise ValueError(
        "Expected only Rice___Brown_Spot in experiment_data!"
    )

if extra_class_name not in class_names:
    raise ValueError(
        "Rice___Brown_Spot is missing from original classes!"
    )

# ImageFolder assigns label 0 to the only extra class.
# Remap that label to the correct original class index.
target_class_index = class_names.index(extra_class_name)

class RemappedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, target_label):
        self.dataset = dataset
        self.target_label = target_label

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, _ = self.dataset[index]
        return image, self.target_label


extra_remapped = RemappedDataset(
    extra_dataset,
    target_class_index
)

combined_train = ConcatDataset([
    train_dataset,
    extra_remapped
])

print("\nOriginal training images:", len(train_dataset))
print("Additional images:", len(extra_remapped))
print("Total training images:", len(combined_train))
print("Validation images:", len(valid_dataset))
print("Number of classes:", num_classes)

if len(extra_remapped) != 400:
    raise ValueError("Expected exactly 400 extra images!")

train_loader = DataLoader(
    combined_train,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =========================
# LOAD PRETRAINED MODEL
# =========================

model = models.mobilenet_v2(weights=weights)

for param in model.features.parameters():
    param.requires_grad = False

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model = model.to(device)


# =========================
# TRAINING SETTINGS
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)


# =========================
# TRAIN MODEL
# =========================

best_model_weights = copy.deepcopy(model.state_dict())
best_accuracy = -1.0

print("\nStarting Model V2 training...\n")

for epoch in range(EPOCHS):

    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("-" * 30)

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    valid_accuracy = 100 * correct / total

    print(f"Validation Accuracy: {valid_accuracy:.2f}%\n")

    if valid_accuracy > best_accuracy:

        best_accuracy = valid_accuracy
        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        print("New best Model V2 weights recorded!")


# =========================
# SAVE BEST MODEL
# =========================

model.load_state_dict(best_model_weights)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": num_classes,
        "best_validation_accuracy": best_accuracy
    },
    MODEL_PATH
)

print("\n" + "=" * 40)
print("MODEL V2 TRAINING COMPLETE!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print(f"Model saved as: {MODEL_PATH}")
print("=" * 40)
