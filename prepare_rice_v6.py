
import csv
import hashlib
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ==========================================
# AGROLENS V6 RICE DATA PREPARATION
# ==========================================

ROOT = Path(r"C:\AgroLens\AgroLens")
ZIP_PATH = Path(
    r"C:\Users\ch_am\Downloads\RiceLeafDiseaseBD.zip"
)
REPORT_PATH = ROOT / "rice_similarity_report.csv"
TEST_DIR = ROOT / "rice_independent_test"
OUTPUT_DIR = ROOT / "rice_v6_data"

SEED = 42
VALID_FRACTION = 0.20
SIMILARITY_THRESHOLD = 8

CLASS_MAP = {
    "Blast": "Rice___Leaf_Blast",
    "Brown spot": "Rice___Brown_Spot",
    "Healthy": "Rice___Healthy",
}

random.seed(SEED)


def image_hash(image):
    """64-bit perceptual DCT hash."""
    image = image.convert("RGB")
    array = np.array(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32))
    dct = cv2.dct(np.float32(small))
    block = dct[:8, :8]
    median = np.median(block[1:, :])
    return (block > median).flatten()


def hash_distance(a, b):
    return int(np.count_nonzero(a != b))


def capture_group(filename):
    """
    Conservative filename grouping.

    Nearby numbered photographs are grouped
    in blocks of 10 to reduce leakage from
    consecutive captures.
    """
    stem = Path(filename).stem
    match = re.search(r"(\d+)$", stem)

    if match:
        number = int(match.group(1))
        prefix = stem[:match.start(1)]
        return f"{prefix}{number // 10:06d}"

    return stem


def read_report():
    excluded = set()

    with REPORT_PATH.open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        reader = csv.DictReader(handle)

        required = {
            "category",
            "filename",
            "similar_to_test",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Similarity report has unexpected columns: "
                f"{reader.fieldnames}"
            )

        for row in reader:
            flag = row["similar_to_test"].strip().lower()

            if flag in {"true", "1", "yes"}:
                excluded.add((
                    row["category"].strip(),
                    Path(row["filename"]).name,
                ))

    return excluded


def main():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(ZIP_PATH)

    if not REPORT_PATH.is_file():
        raise FileNotFoundError(REPORT_PATH)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}\n"
            "Refusing to overwrite existing data."
        )

    excluded = read_report()

    # Read test-image hashes so that we can
    # check each selected candidate directly.
    test_hashes = defaultdict(list)
    test_checksums = set()

    for source_name, class_name in CLASS_MAP.items():
        folder = TEST_DIR / class_name

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        files = sorted(folder.glob("*"))

        if len(files) != 20:
            raise ValueError(
                f"Expected 20 test images in {folder}; "
                f"found {len(files)}"
            )

        for path in files:
            if not path.is_file():
                continue

            with Image.open(path) as image:
                test_hashes[source_name].append(
                    image_hash(image)
                )

            test_checksums.add(
                hashlib.sha256(path.read_bytes()).hexdigest()
            )

    entries = defaultdict(list)

    with zipfile.ZipFile(ZIP_PATH) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue

            parts = item.filename.replace("\\", "/").split("/")

            if len(parts) < 4:
                continue

            if parts[-3] != "Original images":
                continue

            category = parts[-2]

            if category not in CLASS_MAP:
                continue

            filename = parts[-1]

            if Path(filename).suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            if (category, filename) in excluded:
                continue

            entries[category].append(
                (item.filename, filename)
            )

        print("Eligible images before grouping:")

        for category in CLASS_MAP:
            print(category, len(entries[category]))

        if any(
            len(entries[category]) < 100
            for category in CLASS_MAP
        ):
            raise RuntimeError(
                "Too few eligible images for a class."
            )

        # Build groups by nearby numeric filenames.
        # All members of each group go to the same split.
        assignments = {}

        for category in CLASS_MAP:
            groups = defaultdict(list)

            for archive_path, filename in entries[category]:
                key = capture_group(filename)
                groups[key].append(
                    (archive_path, filename)
                )

            keys = sorted(groups)
            random.shuffle(keys)

            validation_count = max(
                1,
                round(len(keys) * VALID_FRACTION)
            )

            validation_keys = set(
                keys[:validation_count]
            )

            for key, members in groups.items():
                split = (
                    "valid"
                    if key in validation_keys
                    else "train"
                )

                for archive_path, filename in members:
                    assignments[archive_path] = (
                        split, category, filename
                    )

        # Additional similarity protection:
        # if any training image is visually close to a
        # validation image, exclude the training image.
        # We do not move images between splits.
        #
        # Hashes are calculated while reading images
        # from the ZIP. This may take several minutes.
        image_records = []
        validation_hashes = defaultdict(list)

        print("\nReading and hashing eligible images...")

        for archive_path, (split, category, filename) in (
            assignments.items()
        ):
            with archive.open(archive_path) as source:
                raw = source.read()

            import io

            with Image.open(io.BytesIO(raw)) as image:
                phash = image_hash(image)

            checksum = hashlib.sha256(raw).hexdigest()

            if checksum in test_checksums:
                continue

            if any(
                hash_distance(phash, test_hash) <=
                SIMILARITY_THRESHOLD
                for test_hash in test_hashes[category]
            ):
                continue

            record = (
                archive_path,
                split,
                category,
                filename,
                phash,
                raw,
            )

            image_records.append(record)

            if split == "valid":
                validation_hashes[category].append(phash)

        # Do not allow visually similar images
        # across train/validation splits.
        # Checking every pair is expensive, so
        # first compare only within the same class.
        print("Checking train/validation similarity...")

        kept = []
        dropped_similarity = Counter()

        for record in image_records:
            archive_path, split, category, filename, phash, raw = record

            if split == "train" and any(
                hash_distance(phash, valid_hash) <=
                SIMILARITY_THRESHOLD
                for valid_hash in validation_hashes[category]
            ):
                dropped_similarity[category] += 1
                continue

            kept.append(record)

    # Only create output after all checks complete.
    OUTPUT_DIR.mkdir(parents=True)

    counts = Counter()
    manifest_rows = []

    for archive_path, split, category, filename, phash, raw in kept:
        class_name = CLASS_MAP[category]

        destination = (
            OUTPUT_DIR / split / class_name / filename
        )
        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        if destination.exists():
            raise FileExistsError(destination)

        destination.write_bytes(raw)

        counts[(split, class_name)] += 1

        manifest_rows.append({
            "split": split,
            "class_name": class_name,
            "source_category": category,
            "filename": filename,
            "archive_path": archive_path,
        })

    manifest_path = OUTPUT_DIR / "manifest.csv"

    with manifest_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "class_name",
                "source_category",
                "filename",
                "archive_path",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nV6 DATA PREPARATION COMPLETE")
    print("Output:", OUTPUT_DIR)

    for class_name in CLASS_MAP.values():
        print(
            f"{class_name}: "
            f"train={counts[('train', class_name)]}, "
            f"valid={counts[('valid', class_name)]}"
        )

    print("\nTraining images excluded due to")
    print("similarity with validation images:")

    for category in CLASS_MAP:
        print(
            category,
            dropped_similarity[category]
        )

    print("\nOriginal data and model files unchanged.")


if __name__ == "__main__":
    main()
