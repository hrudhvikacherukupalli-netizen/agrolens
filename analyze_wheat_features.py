
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "plant_disease_model.pth"

REFERENCE = Path(
    "real_world_test/Wheat___Yellow_Rust/stripe-rust.webp"
)

TRAIN_DIR = Path("plant_data/train")

CLASS_FOLDERS = [
    "Wheat___Brown_Rust",
    "Wheat___Yellow_Rust"
]

OUTPUT = Path("wheat_feature_comparison.jpg")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

TOP_K = 5
BATCH_SIZE = 32

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# ==========================================
# LOAD ORIGINAL MODEL
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

class_names = checkpoint["class_names"]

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

# Use the exact feature representation passed
# to the final classification layer.

feature_extractor = model.features

preprocess = MobileNet_V2_Weights.IMAGENET1K_V1.transforms()

# ==========================================
# COLLECT TRAINING IMAGES
# ==========================================

records = []

for class_name in CLASS_FOLDERS:

    folder = TRAIN_DIR / class_name

    for path in sorted(folder.rglob("*")):

        if (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ):
            records.append((class_name, path))

print("Training images found:", len(records))

if not REFERENCE.is_file():
    raise FileNotFoundError(
        f"Reference image not found: {REFERENCE}"
    )

if not records:
    raise RuntimeError("No Wheat training images found")

# ==========================================
# EXTRACT FEATURES
# ==========================================

def load_image(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        return preprocess(img)


@torch.inference_mode()
def extract_features(batch):

    features = feature_extractor(batch)

    # Same global average pooling used by
    # MobileNetV2 before its classifier.
    features = features.mean(dim=(2, 3))

    return F.normalize(features, dim=1)


reference_tensor = load_image(
    REFERENCE
).unsqueeze(0).to(device)

reference_features = extract_features(
    reference_tensor
)

all_features = []
valid_records = []

for start in range(0, len(records), BATCH_SIZE):

    batch_records = records[
        start:start + BATCH_SIZE
    ]

    tensors = []

    for class_name, path in batch_records:

        try:
            tensors.append(load_image(path))
            valid_records.append((class_name, path))

        except Exception as error:
            print("Skipped:", path, error)

    if not tensors:
        continue

    batch = torch.stack(tensors).to(device)

    features = extract_features(batch)

    all_features.append(features.cpu())

    if (start // BATCH_SIZE + 1) % 5 == 0:
        print(
            "Processed:",
            min(start + BATCH_SIZE, len(records)),
            "/",
            len(records)
        )

all_features = torch.cat(all_features, dim=0)

reference_features = reference_features.cpu()

similarities = (
    all_features @ reference_features.T
).squeeze(1)

# ==========================================
# RANK IMAGES BY CLASS
# ==========================================

results = {}

for class_name in CLASS_FOLDERS:

    matches = []

    for index, (label, path) in enumerate(valid_records):

        if label == class_name:
            matches.append((
                similarities[index].item(),
                path
            ))

    matches.sort(
        key=lambda item: item[0],
        reverse=True
    )

    results[class_name] = matches

    print("\n" + "=" * 65)
    print(class_name)
    print("=" * 65)

    for rank, (score, path) in enumerate(
        matches[:TOP_K], start=1
    ):
        print(
            f"{rank}. Similarity: {score:.4f} "
            f"| {path.name}"
        )

# ==========================================
# COMPARE CLOSEST MATCHES
# ==========================================

brown = results["Wheat___Brown_Rust"]
yellow = results["Wheat___Yellow_Rust"]

print("\n" + "=" * 65)
print("CLOSEST MATCH COMPARISON")
print("=" * 65)

print(
    "Closest Brown Rust:",
    f"{brown[0][0]:.4f}"
)

print(
    "Closest Yellow Rust:",
    f"{yellow[0][0]:.4f}"
)

if brown[0][0] > yellow[0][0]:
    print(
        "Closest training match belongs to Brown Rust."
    )
else:
    print(
        "Closest training match belongs to Yellow Rust."
    )

# ==========================================
# CREATE COMPARISON IMAGE
# ==========================================

selected = [
    ("REAL-WORLD YELLOW RUST", REFERENCE)
]

for class_name in CLASS_FOLDERS:

    short_name = (
        "BROWN" if "Brown" in class_name
        else "YELLOW"
    )

    for rank, (score, path) in enumerate(
        results[class_name][:TOP_K], start=1
    ):
        selected.append((
            f"{short_name} #{rank} | {score:.3f}",
            path
        ))

CELL_W = 350
IMAGE_H = 240
LABEL_H = 65
COLUMNS = 3

ROWS = (
    len(selected) + COLUMNS - 1
) // COLUMNS

canvas = Image.new(
    "RGB",
    (
        COLUMNS * CELL_W,
        ROWS * (IMAGE_H + LABEL_H)
    ),
    "white"
)

draw = ImageDraw.Draw(canvas)

for index, (label, path) in enumerate(selected):

    col = index % COLUMNS
    row = index // COLUMNS

    x = col * CELL_W
    y = row * (IMAGE_H + LABEL_H)

    with Image.open(path) as img:

        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        img.thumbnail((
            CELL_W - 20,
            IMAGE_H - 20
        ))

        image_x = (
            x + (CELL_W - img.width) // 2
        )

        image_y = (
            y + (IMAGE_H - img.height) // 2
        )

        canvas.paste(
            img,
            (image_x, image_y)
        )

    draw.text(
        (x + 10, y + IMAGE_H + 8),
        label,
        fill="black"
    )

    draw.text(
        (x + 10, y + IMAGE_H + 30),
        path.name[:42],
        fill="black"
    )

canvas.save(OUTPUT, quality=95)

print("\nComparison image saved:")
print(OUTPUT.resolve())

print("\nFeature analysis complete.")

# ==========================================
# ALL REAL-WORLD YELLOW RUST IMAGES
# ==========================================

print("\n" + "=" * 75)
print("ALL SIX REAL-WORLD YELLOW RUST IMAGES")
print("=" * 75)

REAL_WORLD_DIR = Path(
    "real_world_test/Wheat___Yellow_Rust"
)

real_world_images = sorted(
    path
    for path in REAL_WORLD_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in EXTENSIONS
)

brown_indices = [
    i for i, (label, _) in enumerate(valid_records)
    if label == "Wheat___Brown_Rust"
]

yellow_indices = [
    i for i, (label, _) in enumerate(valid_records)
    if label == "Wheat___Yellow_Rust"
]

if not brown_indices or not yellow_indices:
    raise RuntimeError(
        "Both Wheat training classes must contain images."
    )

print("Real-world images found:", len(real_world_images))
print()
print(
    f"{'Image':<27} "
    f"{'Brown':>9} "
    f"{'Yellow':>9} "
    f"{'Closer to':>12}"
)
print("-" * 65)

brown_closer = 0
yellow_closer = 0

for path in real_world_images:

    image_tensor = load_image(
        path
    ).unsqueeze(0).to(device)

    image_features = extract_features(
        image_tensor
    ).cpu()

    scores = (
        all_features @ image_features.T
    ).squeeze(1)

    best_brown = scores[brown_indices].max().item()
    best_yellow = scores[yellow_indices].max().item()

    if best_brown > best_yellow:
        closer = "Brown Rust"
        brown_closer += 1
    else:
        closer = "Yellow Rust"
        yellow_closer += 1

    print(
        f"{path.name[:27]:<27} "
        f"{best_brown:>9.4f} "
        f"{best_yellow:>9.4f} "
        f"{closer:>12}"
    )

print("\nSUMMARY")
print("-" * 65)
print("Closer to Brown Rust:", brown_closer)
print("Closer to Yellow Rust:", yellow_closer)

print("\nSix-image feature analysis complete.")
