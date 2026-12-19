from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
import imagehash
import csv
import time

ROOT = Path(r"C:\AgroLens\AgroLens")
DATASET = ROOT / "final_dataset_v1"

MANIFEST = DATASET / "dataset_manifest.csv"
HASH_REPORT = DATASET / "image_hashes.csv"
SIMILARITY_REPORT = DATASET / "similarity_report.csv"

THRESHOLD = 6


def distance(a, b):
    return (a ^ b).bit_count()


class BKTree:

    def __init__(self):
        self.root = None

    def add(self, value, index):
        if self.root is None:
            self.root = [value, [index], {}]
            return

        node = self.root

        while True:
            d = distance(value, node[0])

            if d == 0:
                node[1].append(index)
                return

            if d not in node[2]:
                node[2][d] = [value, [index], {}]
                return

            node = node[2][d]

    def search(self, value, threshold):
        if self.root is None:
            return []

        results = []
        stack = [self.root]

        while stack:
            node = stack.pop()
            d = distance(value, node[0])

            if d <= threshold:
                for index in node[1]:
                    results.append((index, d))

            lower = d - threshold
            upper = d + threshold

            for edge, child in node[2].items():
                if lower <= edge <= upper:
                    stack.append(child)

        return results


def main():
    start = time.time()

    print("=" * 65)
    print("AGROLENS NEAR-DUPLICATE ANALYSIS")
    print("=" * 65)

    with open(
        MANIFEST,
        encoding="utf-8",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    print("Images to analyze:", len(rows))
    print("pHash threshold:", THRESHOLD)

    records = []
    errors = []

    print("\nPHASE 1: Generating perceptual hashes")

    for i, row in enumerate(rows, start=1):
        path = DATASET / row["local_path"]

        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")

                phash = imagehash.phash(
                    img,
                    hash_size=8
                )

            record = dict(row)
            record["phash"] = str(phash)
            records.append(record)

        except Exception as error:
            errors.append((str(path), str(error)))

        if i % 1000 == 0 or i == len(rows):
            print(
                f"Hashed {i:,}/{len(rows):,} images",
                flush=True
            )

    if not records:
        raise RuntimeError("No images were hashed.")

    with open(
        HASH_REPORT,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nPHASE 2: Searching for similar images")

    tree = BKTree()
    stats = Counter()
    flagged_images = set()

    fields = [
        "image_a",
        "image_b",
        "source_a",
        "source_b",
        "split_a",
        "split_b",
        "class_a",
        "class_b",
        "hash_distance",
        "cross_source",
        "test_overlap",
        "label_conflict"
    ]

    with open(
        SIMILARITY_REPORT,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for i, current in enumerate(records):

            value = int(current["phash"], 16)

            matches = tree.search(
                value,
                THRESHOLD
            )

            for j, d in matches:

                previous = records[j]

                cross_source = (
                    current["source"]
                    != previous["source"]
                )

                test_overlap = (
                    (current["split"] == "test")
                    != (previous["split"] == "test")
                )

                label_conflict = (
                    current["class"]
                    != previous["class"]
                )

                writer.writerow({
                    "image_a":
                        previous["local_path"],
                    "image_b":
                        current["local_path"],
                    "source_a":
                        previous["source"],
                    "source_b":
                        current["source"],
                    "split_a":
                        previous["split"],
                    "split_b":
                        current["split"],
                    "class_a":
                        previous["class"],
                    "class_b":
                        current["class"],
                    "hash_distance": d,
                    "cross_source": cross_source,
                    "test_overlap": test_overlap,
                    "label_conflict": label_conflict
                })

                stats["total_pairs"] += 1
                stats[f"distance_{d}"] += 1

                flagged_images.add(i)
                flagged_images.add(j)

                if cross_source:
                    stats["cross_source"] += 1

                if test_overlap:
                    stats["test_overlap"] += 1

                if label_conflict:
                    stats["label_conflict"] += 1

            tree.add(value, i)

            if (
                (i + 1) % 1000 == 0
                or i + 1 == len(records)
            ):
                print(
                    f"Compared {i + 1:,}/"
                    f"{len(records):,} images | "
                    f"Similar pairs: "
                    f"{stats['total_pairs']:,}",
                    flush=True
                )

    print("\n" + "=" * 65)
    print("SIMILARITY ANALYSIS SUMMARY")
    print("=" * 65)

    print("Images analyzed:", len(records))
    print("Hashing errors:", len(errors))
    print("Similarity threshold:", THRESHOLD)
    print("Similar image pairs:", stats["total_pairs"])
    print("Unique flagged images:", len(flagged_images))
    print("Cross-source pairs:", stats["cross_source"])
    print("Potential test leakage:", stats["test_overlap"])
    print("Potential label conflicts:", stats["label_conflict"])

    print("\nHash distance distribution:")

    for d in range(THRESHOLD + 1):
        print(
            f"Distance {d}: "
            f"{stats[f'distance_{d}']:,} pairs"
        )

    if errors:
        print("\nFirst 10 hashing errors:")

        for path, error in errors[:10]:
            print(path, error)

    elapsed = time.time() - start

    print("\nHash report:", HASH_REPORT)
    print("Similarity report:", SIMILARITY_REPORT)
    print(f"Elapsed time: {elapsed / 60:.2f} minutes")

    print("\nNo images deleted or moved.")
    print("=" * 65)
    print("SIMILARITY ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()