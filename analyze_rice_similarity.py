
from pathlib import Path
from collections import defaultdict
from io import BytesIO
import csv
import zipfile

import cv2
import numpy as np
from PIL import Image


ZIP_PATH = Path(
    r"C:\Users\ch_am\Downloads\RiceLeafDiseaseBD.zip"
)

TEST_PATH = Path("rice_independent_test")
REPORT_PATH = Path("rice_similarity_report.csv")

CATEGORIES = {
    "Blast": "Rice___Leaf_Blast",
    "Brown spot": "Rice___Brown_Spot",
    "Healthy": "Rice___Healthy",
}

EXTENSIONS = (".jpg", ".jpeg", ".png")

# A small perceptual hash is useful for detecting
# similar compositions. It is not a guarantee that
# two images show different plants.
HASH_SIZE = 8
SIMILARITY_THRESHOLD = 8


def compute_hash(image_bytes):
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Could not decode image")

    image = cv2.resize(
        image,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(np.float32(image))
    low_frequency = dct[:HASH_SIZE, :HASH_SIZE]

    values = low_frequency.flatten()
    median = np.median(values[1:])

    bits = values > median
    return bits.astype(np.uint8)


def hash_distance(first, second):
    return int(np.count_nonzero(first != second))


def collect_test_hashes():
    test_hashes = defaultdict(list)

    for category, class_name in CATEGORIES.items():
        folder = TEST_PATH / class_name

        if not folder.is_dir():
            continue

        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue

            try:
                image_hash = compute_hash(path.read_bytes())
                test_hashes[category].append(
                    (path.name, image_hash)
                )
            except Exception as error:
                print("Test image error:", path, error)

    return test_hashes


def main():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(ZIP_PATH)

    test_hashes = collect_test_hashes()

    print("Independent Rice test images:")
    for category, items in test_hashes.items():
        print(f"  {category}: {len(items)}")

    rows = []

    with zipfile.ZipFile(ZIP_PATH) as archive:

        all_names = archive.namelist()

        for category in CATEGORIES:

            marker = f"/Original images/{category}/"

            names = sorted(
                name for name in all_names
                if marker in name.replace("\\", "/")
                and name.lower().endswith(EXTENSIONS)
            )

            print("\n" + "=" * 60)
            print("CATEGORY:", category)
            print("Images:", len(names))
            print("=" * 60)

            hashes = []

            for index, name in enumerate(names, start=1):
                try:
                    image_bytes = archive.read(name)
                    image_hash = compute_hash(image_bytes)

                    hashes.append(
                        (Path(name).name, image_hash)
                    )

                except Exception as error:
                    print("Image error:", name, error)

                if index % 500 == 0:
                    print(f"  Processed {index}/{len(names)}")

            # Compare consecutive images in filename order.
            adjacent_similar = 0

            for i in range(1, len(hashes)):
                distance = hash_distance(
                    hashes[i - 1][1],
                    hashes[i][1]
                )

                if distance <= SIMILARITY_THRESHOLD:
                    adjacent_similar += 1

            # Compare every ZIP image against all test
            # images of the same class.
            close_to_test = 0
            exact_hash_matches = 0

            for filename, image_hash in hashes:

                if not test_hashes[category]:
                    continue

                distances = [
                    hash_distance(image_hash, test_hash)
                    for _, test_hash in test_hashes[category]
                ]

                closest = min(distances)

                if closest <= SIMILARITY_THRESHOLD:
                    close_to_test += 1

                if closest == 0:
                    exact_hash_matches += 1

                rows.append({
                    "category": category,
                    "filename": filename,
                    "closest_test_hash_distance": closest,
                    "similar_to_test": (
                        closest <= SIMILARITY_THRESHOLD
                    ),
                })

            print(
                "Adjacent similar filename pairs:",
                adjacent_similar
            )
            print(
                "Images similar to existing test:",
                close_to_test
            )
            print(
                "Identical perceptual hashes to test:",
                exact_hash_matches
            )

    with REPORT_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "filename",
                "closest_test_hash_distance",
                "similar_to_test",
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nReport saved:", REPORT_PATH)
    print("No dataset images or model files were modified.")


if __name__ == "__main__":
    main()
