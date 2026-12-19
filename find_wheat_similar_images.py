
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import imagehash

# ==========================================
# SETTINGS
# ==========================================

REFERENCE = Path(
    "real_world_test/Wheat___Yellow_Rust/stripe-rust.webp"
)

TRAIN_DIR = Path(
    "plant_data/train/Wheat___Yellow_Rust"
)

OUTPUT = Path("wheat_yellow_rust_comparison.jpg")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

TOP_K = 5

# ==========================================
# FIND SIMILAR IMAGES
# ==========================================

if not REFERENCE.is_file():
    raise FileNotFoundError(
        f"Reference image not found: {REFERENCE}"
    )

with Image.open(REFERENCE) as img:
    reference_hash = imagehash.phash(
        img.convert("RGB")
    )

results = []

for path in TRAIN_DIR.rglob("*"):
    if not path.is_file():
        continue

    if path.suffix.lower() not in EXTENSIONS:
        continue

    try:
        with Image.open(path) as img:
            candidate_hash = imagehash.phash(
                img.convert("RGB")
            )

        distance = reference_hash - candidate_hash

        results.append((distance, path))

    except Exception as error:
        print("Skipped:", path, error)

results.sort(key=lambda item: item[0])

print("Training images checked:", len(results))
print("\nFIVE CLOSEST TRAINING IMAGES")
print("=" * 65)

for rank, (distance, path) in enumerate(
    results[:TOP_K], start=1
):
    print(f"{rank}. pHash distance: {distance}")
    print(f"   {path.name}")

# ==========================================
# CREATE COMPARISON IMAGE
# ==========================================

selected = [
    ("REAL-WORLD REFERENCE", REFERENCE, None)
]

for rank, (distance, path) in enumerate(
    results[:TOP_K], start=1
):
    selected.append((
        f"TRAIN #{rank} | pHash {distance}",
        path,
        distance
    ))

CELL_W = 360
IMAGE_H = 250
LABEL_H = 55
COLUMNS = 3
ROWS = (len(selected) + COLUMNS - 1) // COLUMNS

canvas = Image.new(
    "RGB",
    (COLUMNS * CELL_W, ROWS * (IMAGE_H + LABEL_H)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for index, (label, path, _) in enumerate(selected):

    col = index % COLUMNS
    row = index // COLUMNS

    x = col * CELL_W
    y = row * (IMAGE_H + LABEL_H)

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img.thumbnail((CELL_W - 20, IMAGE_H - 20))

        image_x = x + (CELL_W - img.width) // 2
        image_y = y + (IMAGE_H - img.height) // 2

        canvas.paste(img, (image_x, image_y))

    draw.text(
        (x + 10, y + IMAGE_H + 8),
        label,
        fill="black"
    )

    draw.text(
        (x + 10, y + IMAGE_H + 27),
        path.name[:44],
        fill="black"
    )

canvas.save(OUTPUT, quality=95)

print("\nComparison image saved:", OUTPUT.resolve())
print("Analysis complete.")
