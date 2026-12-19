
import io
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

# ==========================================
# SETTINGS
# ==========================================

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Long 2023 Plant Path 999 photos.zip"
)

OUTPUT_ROOT = Path("improvement_data")

CLASS_FOLDERS = {
    "Brown Rust": "Wheat___Brown_Rust",
    "Yellow Rust": "Wheat___Yellow_Rust",
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

# ==========================================
# IDENTIFY DISEASE
# ==========================================

def get_label(filename):
    name = Path(filename).name.lower()

    if "yellowrust" in name or "yellow_rust" in name:
        return "Yellow Rust"

    if "brownrust" in name or "brown_rust" in name:
        return "Brown Rust"

    return None


# ==========================================
# CHECK INPUTS
# ==========================================

if not ZIP_PATH.is_file():
    raise FileNotFoundError(
        f"ZIP not found: {ZIP_PATH}"
    )

# Require existing empty destination folders.
# This prevents accidental mixing with old files.

for folder_name in CLASS_FOLDERS.values():
    folder = OUTPUT_ROOT / folder_name

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Destination folder missing: {folder}"
        )

    if any(folder.iterdir()):
        raise RuntimeError(
            f"Destination folder is not empty: {folder}"
        )

# ==========================================
# VALIDATE ALL IMAGES FIRST
# ==========================================

print("Reading and validating ZIP images...")

validated = []
counts = Counter()
destinations = set()

with zipfile.ZipFile(ZIP_PATH) as archive:

    for entry in archive.infolist():

        if entry.is_dir():
            continue

        label = get_label(entry.filename)

        if label is None:
            continue

        if Path(entry.filename).suffix.lower() not in EXTENSIONS:
            continue

        # Read bytes directly from ZIP.
        data = archive.read(entry)

        # Verify the image can be decoded.
        with Image.open(io.BytesIO(data)) as img:
            img.verify()

        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            img.load()

        # Use the filename only, not ZIP directory paths.
        original_name = Path(entry.filename).name

        # Prefix filenames to identify their source.
        output_name = "Long2023_" + original_name

        destination = (
            OUTPUT_ROOT
            / CLASS_FOLDERS[label]
            / output_name
        )

        if destination in destinations:
            raise RuntimeError(
                f"Duplicate destination filename: {destination}"
            )

        if destination.exists():
            raise RuntimeError(
                f"File already exists: {destination}"
            )

        destinations.add(destination)
        validated.append((destination, data))
        counts[label] += 1

print("\nVALIDATION RESULTS")
print("=" * 50)

for label in CLASS_FOLDERS:
    print(f"{label}: {counts[label]}")

print("Total validated:", len(validated))

if counts["Yellow Rust"] != 239:
    raise RuntimeError(
        "Unexpected Yellow Rust count. Nothing extracted."
    )

if counts["Brown Rust"] != 128:
    raise RuntimeError(
        "Unexpected Brown Rust count. Nothing extracted."
    )

# ==========================================
# EXTRACT VERIFIED IMAGES
# ==========================================

print("\nExtracting images...")

for destination, data in validated:
    # 'xb' prevents overwriting existing files.
    with destination.open("xb") as file:
        file.write(data)

print("\nEXTRACTION COMPLETE")
print("=" * 50)

for label, folder_name in CLASS_FOLDERS.items():

    folder = OUTPUT_ROOT / folder_name

    image_count = sum(
        1 for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    print(f"{label}: {image_count} images")

print("\nOriginal plant_data folders were not modified.")
print("Model checkpoints were not modified.")
print("V5 data preparation complete.")
