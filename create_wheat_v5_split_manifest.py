
import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

# ==========================================
# SETTINGS
# ==========================================

DATA_ROOT = Path("improvement_data")
OUTPUT_CSV = Path("wheat_v5_split_manifest.csv")

CLASS_FOLDERS = [
    "Wheat___Brown_Rust",
    "Wheat___Yellow_Rust",
]

# Entire capture dates reserved for validation.
VALIDATION_DATES = {
    "Wheat___Brown_Rust": {"2019-06-24"},
    "Wheat___Yellow_Rust": {"2019-07-03"},
}

EXPECTED_COUNTS = {
    ("Wheat___Brown_Rust", "development"): 92,
    ("Wheat___Brown_Rust", "validation"): 36,
    ("Wheat___Yellow_Rust", "development"): 218,
    ("Wheat___Yellow_Rust", "validation"): 21,
}

DATE_PATTERN = re.compile(
    r"(?:DateTimeOriginal|DateTimeDigitized|"
    r"CreateDate|DateCreated)"
    r"\s*(?:=|>)\s*[\"']?"
    r"(20\d{2}[-:]\d{2}[-:]\d{2})"
    r"[T ]"
    r"(\d{2}:\d{2}:\d{2})"
)

# ==========================================
# READ METADATA AND ASSIGN SPLITS
# ==========================================

records = []
counts = Counter()
date_splits = defaultdict(set)

for class_name in CLASS_FOLDERS:

    folder = DATA_ROOT / class_name

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    for path in sorted(folder.glob("*.png")):

        with Image.open(path) as image:
            xmp = image.info.get("xmp", b"")

        if isinstance(xmp, bytes):
            xmp = xmp.decode(
                "utf-8",
                errors="ignore"
            )

        match = DATE_PATTERN.search(str(xmp))

        if match is None:
            raise RuntimeError(
                f"Missing capture timestamp: {path}"
            )

        capture_date = match.group(1).replace(
            ":", "-"
        )

        capture_time = match.group(2)

        # Validate the timestamp format.
        datetime.strptime(
            capture_date + " " + capture_time,
            "%Y-%m-%d %H:%M:%S"
        )

        if capture_date in VALIDATION_DATES[class_name]:
            split = "validation"
        else:
            split = "development"

        records.append({
            "image_path": path.as_posix(),
            "class_name": class_name,
            "capture_date": capture_date,
            "capture_time": capture_time,
            "split": split,
        })

        counts[(class_name, split)] += 1
        date_splits[(class_name, capture_date)].add(split)

# ==========================================
# SAFETY CHECKS
# ==========================================

if len(records) != 367:
    raise RuntimeError(
        f"Expected 367 images, found {len(records)}"
    )

for key, expected in EXPECTED_COUNTS.items():

    actual = counts[key]

    if actual != expected:
        raise RuntimeError(
            f"Count mismatch for {key}: "
            f"expected {expected}, got {actual}"
        )

for key, splits in date_splits.items():

    if len(splits) != 1:
        raise RuntimeError(
            f"Capture date crosses splits: {key}"
        )

paths = [record["image_path"] for record in records]

if len(paths) != len(set(paths)):
    raise RuntimeError(
        "Duplicate image paths detected"
    )

# ==========================================
# WRITE CSV
# ==========================================

if OUTPUT_CSV.exists():
    raise FileExistsError(
        f"Manifest already exists: {OUTPUT_CSV}"
    )

fieldnames = [
    "image_path",
    "class_name",
    "capture_date",
    "capture_time",
    "split",
]

with OUTPUT_CSV.open(
    "x",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(records)

# ==========================================
# REPORT
# ==========================================

print("\n" + "=" * 65)
print("AGROLENS V5 SPLIT MANIFEST")
print("=" * 65)

for class_name in CLASS_FOLDERS:

    print("\n", class_name)

    print(
        "  Development:",
        counts[(class_name, "development")]
    )

    print(
        "  Validation:",
        counts[(class_name, "validation")]
    )

print("\nTotal development:", sum(
    count for (cls, split), count in counts.items()
    if split == "development"
))

print("Total validation:", sum(
    count for (cls, split), count in counts.items()
    if split == "validation"
))

print("Total images:", len(records))
print("Capture dates crossing splits: 0")

print("\nManifest created:", OUTPUT_CSV.resolve())

print("\nNo images or model checkpoints were modified.")
