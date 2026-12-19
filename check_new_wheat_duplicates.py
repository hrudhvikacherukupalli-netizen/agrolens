
import hashlib
import io
import zipfile

from pathlib import Path
from PIL import Image, ImageOps
import imagehash

# ==========================================
# SETTINGS
# ==========================================

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Long 2023 Plant Path 999 photos.zip"
)

EXISTING_FOLDERS = [
    Path("plant_data/train"),
    Path("plant_data/valid"),
    Path("plant_data/test"),
    Path("real_world_test"),
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

PHASH_THRESHOLD = 8

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_hashes(data):
    sha = hashlib.sha256(data).hexdigest()

    with Image.open(io.BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)
        phash = imagehash.phash(img.convert("RGB"))

    return sha, phash


def is_wheat_rust(path):
    name = Path(path).name.lower()

    return (
        "brownrust" in name
        or "brown_rust" in name
        or "yellowrust" in name
        or "yellow_rust" in name
    )


# ==========================================
# INDEX EXISTING AGROLENS IMAGES
# ==========================================

existing = []

print("Indexing existing AgroLens images...")

for root in EXISTING_FOLDERS:

    if not root.exists():
        continue

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        # Only inspect Wheat folders.
        if not any(
            part.startswith("Wheat___")
            for part in path.parts
        ):
            continue

        try:
            sha, phash = get_hashes(path.read_bytes())

            existing.append({
                "path": str(path),
                "sha": sha,
                "phash": phash,
            })

        except Exception as error:
            print("Skipped existing:", path, error)

print("Existing Wheat images indexed:", len(existing))

existing_sha = {item["sha"] for item in existing}

# ==========================================
# CHECK NEW DATASET
# ==========================================

print("\nChecking downloaded Wheat Rust images...")

checked = 0
exact_matches = []
near_matches = []

with zipfile.ZipFile(ZIP_PATH) as archive:

    for filename in archive.namelist():

        if not is_wheat_rust(filename):
            continue

        if Path(filename).suffix.lower() not in EXTENSIONS:
            continue

        try:
            data = archive.read(filename)
            sha, phash = get_hashes(data)

            checked += 1

            if sha in existing_sha:
                exact_matches.append(filename)
                continue

            closest_distance = 65
            closest_path = None

            for item in existing:

                distance = phash - item["phash"]

                if distance < closest_distance:
                    closest_distance = distance
                    closest_path = item["path"]

            if closest_distance <= PHASH_THRESHOLD:
                near_matches.append((
                    filename,
                    closest_distance,
                    closest_path
                ))

        except Exception as error:
            print("Skipped new image:", filename, error)

# ==========================================
# RESULTS
# ==========================================

print("\n" + "=" * 65)
print("NEW WHEAT DATASET DUPLICATE CHECK")
print("=" * 65)

print("New Wheat Rust images checked:", checked)
print("Exact duplicates:", len(exact_matches))
print(
    f"Near matches (pHash <= {PHASH_THRESHOLD}):",
    len(near_matches)
)

print("\nEXACT DUPLICATE EXAMPLES")

if not exact_matches:
    print("None found.")

for name in exact_matches[:10]:
    print(name)

print("\nNEAR-MATCH EXAMPLES")

if not near_matches:
    print("None found.")

for name, distance, match_path in near_matches[:10]:
    print()
    print("New image:", name)
    print("pHash distance:", distance)
    print("Existing image:", match_path)

print("\nDuplicate check complete.")
