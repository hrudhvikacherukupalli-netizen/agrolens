
import hashlib
import io
import zipfile
from pathlib import Path
from collections import Counter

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

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

PHASH_THRESHOLD = 8

# ==========================================
# IDENTIFY DISEASE LABEL
# ==========================================

def get_label(filename):
    name = Path(filename).name.lower()

    if "yellowrust" in name or "yellow_rust" in name:
        return "Yellow Rust"

    if "brownrust" in name or "brown_rust" in name:
        return "Brown Rust"

    return None


# ==========================================
# READ IMAGES DIRECTLY FROM ZIP
# ==========================================

records = []
skipped = 0

print("Reading Wheat Rust images from ZIP...")

with zipfile.ZipFile(ZIP_PATH) as archive:

    for filename in archive.namelist():

        label = get_label(filename)

        if label is None:
            continue

        if Path(filename).suffix.lower() not in EXTENSIONS:
            continue

        try:
            data = archive.read(filename)

            sha = hashlib.sha256(data).hexdigest()

            with Image.open(io.BytesIO(data)) as img:
                img = ImageOps.exif_transpose(img)
                phash = imagehash.phash(
                    img.convert("RGB")
                )

            records.append({
                "filename": filename,
                "label": label,
                "sha": sha,
                "phash": phash
            })

        except Exception as error:
            skipped += 1
            print("Skipped:", filename, error)

print("Images processed:", len(records))
print("Images skipped:", skipped)

# ==========================================
# COMPARE EVERY IMAGE PAIR
# ==========================================

exact_pairs = []
near_pairs = []
conflicting_pairs = []

for i in range(len(records)):

    first = records[i]

    for j in range(i + 1, len(records)):

        second = records[j]

        same_file_content = (
            first["sha"] == second["sha"]
        )

        distance = (
            first["phash"] - second["phash"]
        )

        if same_file_content:
            exact_pairs.append(
                (first, second, distance)
            )

        elif distance <= PHASH_THRESHOLD:
            near_pairs.append(
                (first, second, distance)
            )

        if (
            first["label"] != second["label"]
            and (
                same_file_content
                or distance <= PHASH_THRESHOLD
            )
        ):
            conflicting_pairs.append(
                (first, second, distance)
            )

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 65)
print("INTERNAL WHEAT DATASET DUPLICATE CHECK")
print("=" * 65)

print("Images checked:", len(records))

label_counts = Counter(
    record["label"] for record in records
)

for label, count in sorted(label_counts.items()):
    print(f"{label}: {count}")

print("Exact duplicate pairs:", len(exact_pairs))
print(
    f"Near-duplicate pairs (pHash <= {PHASH_THRESHOLD}):",
    len(near_pairs)
)
print(
    "Potential conflicting-label pairs:",
    len(conflicting_pairs)
)

# ==========================================
# SHOW EXAMPLES
# ==========================================

def show_pairs(title, pairs, limit=10):

    print("\n" + title)
    print("-" * 65)

    if not pairs:
        print("None found.")
        return

    for first, second, distance in pairs[:limit]:

        print()
        print(
            first["label"],
            "|",
            first["filename"]
        )

        print(
            second["label"],
            "|",
            second["filename"]
        )

        print("pHash distance:", distance)


show_pairs(
    "EXACT DUPLICATE EXAMPLES",
    exact_pairs
)

show_pairs(
    "NEAR-DUPLICATE EXAMPLES",
    near_pairs
)

show_pairs(
    "POTENTIAL CONFLICTING-LABEL EXAMPLES",
    conflicting_pairs
)

print("\nInternal duplicate check complete.")
