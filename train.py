import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader


# =========================
# SETTINGS
# =========================

TRAIN_DIR = "plant_data/train"
VALID_DIR = "plant_data/valid"

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

MODEL_PATH = "plant_disease_model.pth"


# =========================
# DEVICE
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\nUsing device: {device}")


# =========================
# LOAD DATA
# =========================

weights = MobileNet_V2_Weights.IMAGENET1K_V1

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=weights.transforms()
)

valid_dataset = datasets.ImageFolder(
    VALID_DIR,
    transform=weights.transforms()
)

# Check that both folders have the same classes
if train_dataset.classes != valid_dataset.classes:
    raise ValueError(
        "ERROR: Train and validation folders do not have the same class names!"
    )

class_names = train_dataset.classes
num_classes = len(class_names)

print(f"\nNumber of classes: {num_classes}")

print("\nClasses:")
for i, class_name in enumerate(class_names):
    print(f"{i}: {class_name}")


train_loader = DataLoader(
    train_dataset,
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

# Freeze the feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace the final classifier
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
best_accuracy = 0.0

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("-" * 30)

    # -------------------------
    # TRAINING
    # -------------------------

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


    # -------------------------
    # VALIDATION
    # -------------------------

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


    # -------------------------
    # SAVE BEST MODEL
    # -------------------------

    if valid_accuracy > best_accuracy:

        best_accuracy = valid_accuracy

        best_model_weights = copy.deepcopy(model.state_dict())

        print("⭐ New best model saved!")


# =========================
# SAVE FINAL BEST MODEL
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
print("TRAINING COMPLETE!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print(f"Model saved as: {MODEL_PATH}")
print("=" * 40)