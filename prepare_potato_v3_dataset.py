
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter

from PIL import Image, ImageOps
import imagehash


ROOT = Path(r"C:\AgroLens\AgroLens")

V2 = ROOT / "potato_dataset_v2"

VERIFICATION = (
    ROOT / "potato_targeted_verification"
    / "image_manifest.csv"
)

TARGET = (
    ROOT / "potato_targeted_data"
    / "Potato___Healthy"
)

OUTPUT = ROOT / "potato_dataset_v3"

HEALTHY = "Potato___Healthy"

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

VISUAL_EXCLUSIONS = {
    "13.jpg": "Stock photograph with watermark",
    "21.jpg": "Uncertain plant identification",
    "26.jpg": "Isolated leaf on white background",
    "27.jpg": "Possible plant stress"
}

EXPECTED_HASH_EXCLUSIONS = {
    "2.jpg",
    "3.jpg",
    "5.jpg"
}

EXPECTED_V2_COUNTS = {
    "train": 7908,
    "valid": 1115,
    "test": 1115,
    "field_dev": 14
}

EXPECTED_TARGETED = 23


def read_csv(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        return list(reader), list(
            reader.fieldnames or []
        )


def write_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):

    sha = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    with Image.open(path) as img:

        img.verify()

    with Image.open(path) as img:

        image = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        image.load()

        phash = str(imagehash.phash(image))

    return sha, phash


def print_distribution(rows, title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    counts = Counter(

        (row["class"], row["source"])

        for row in rows

    )

    for class_name in CLASSES:

        print(f"\n{class_name}")

        total = 0

        for (name, source), count in sorted(
            counts.items()
        ):

            if name != class_name:
                continue

            print(f"  {source:25s}: {count:5d}")

            total += count

        print(f"  {'TOTAL':25s}: {total:5d}")


def check_split_integrity(splits):

    sha_locations = {}
    group_locations = {}
    path_locations = {}

    for split, rows in splits.items():

        for row in rows:

            if row["split"] != split:

                raise ValueError(
                    f"Incorrect split label: {row}"
                )

            if row["class"] not in CLASSES:

                raise ValueError(
                    f"Unexpected class: {row['class']}"
                )

            path = Path(row["absolute_path"])

            if not path.is_file():

                raise FileNotFoundError(path)

            normalized_path = str(
                path.resolve()
            ).casefold()

            sha = row["sha256"].strip().lower()

            group = row["group_id"].strip()

            if not sha or not group:

                raise ValueError(
                    f"Missing hash or group: {path}"
                )

            if normalized_path in path_locations:

                raise ValueError(
                    f"Repeated image path: {path}"
                )

            path_locations[normalized_path] = split

            if sha in sha_locations:

                if sha_locations[sha] != split:

                    raise ValueError(
                        f"Exact hash leakage: {sha}"
                    )

            sha_locations[sha] = split

            if group in group_locations:

                if group_locations[group] != split:

                    raise ValueError(
                        f"Group leakage: {group}"
                    )

            group_locations[group] = split

    print("\nExact hash split isolation: PASSED")
    print("Similarity group isolation: PASSED")
    print("Image path integrity: PASSED")


def main():

    print("=" * 70)
    print("AGROLENS POTATO V3 DATASET PREPARATION")
    print("=" * 70)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    splits = {}
    fields = None

    print("\nLoading existing V2 dataset...")

    for split, expected in EXPECTED_V2_COUNTS.items():

        rows, current_fields = read_csv(
            V2 / f"{split}.csv"
        )

        if len(rows) != expected:

            raise ValueError(
                f"{split}: expected {expected}, "
                f"found {len(rows)}"
            )

        if fields is None:

            fields = current_fields

        elif fields != current_fields:

            raise ValueError(
                f"Inconsistent CSV fields: {split}"
            )

        splits[split] = rows

        print(f"{split:12s}: {len(rows):,}")

    required = {

        "absolute_path",
        "class",
        "crop",
        "source",
        "split",
        "group_id",
        "capture_date",
        "archive_path",
        "sha256",
        "phash"

    }

    if not required.issubset(fields):

        raise ValueError(
            f"Missing columns: {required - set(fields)}"
        )

    original_train_count = len(
        splits["train"]
    )

    print("\nLoading targeted verification report...")

    manifest, _ = read_csv(VERIFICATION)

    if len(manifest) != 30:

        raise ValueError(
            f"Expected 30 readable images, "
            f"found {len(manifest)}"
        )

    hash_exclusions = {

        Path(row["image"]).name

        for row in manifest

        if row["status"] != "PASS"

    }

    if hash_exclusions != EXPECTED_HASH_EXCLUSIONS:

        raise ValueError(
            "Unexpected hash exclusion list: "
            f"{hash_exclusions}"
        )

    existing_hashes = set()

    existing_phashes = []

    for rows in splits.values():

        for row in rows:

            existing_hashes.add(
                row["sha256"].strip().lower()
            )

            existing_phashes.append(
                int(row["phash"], 16)
            )

    selected = []
    excluded = []

    print("\nChecking targeted photographs...")

    for row in manifest:

        path = Path(row["image"]).resolve()

        name = path.name

        if path.parent != TARGET.resolve():

            raise ValueError(
                f"Unexpected image location: {path}"
            )

        if row["status"] != "PASS":

            excluded.append({

                "image": str(path),

                "reason":
                    "Development photograph duplicate"

            })

            print(f"EXCLUDED: {name} - duplicate")

            continue

        if name in VISUAL_EXCLUSIONS:

            reason = VISUAL_EXCLUSIONS[name]

            excluded.append({

                "image": str(path),

                "reason": reason

            })

            print(f"EXCLUDED: {name} - {reason}")

            continue

        if row["class"] != HEALTHY:

            raise ValueError(
                f"Unexpected targeted class: {name}"
            )

        sha, phash = fingerprint(path)

        if sha != row["sha256"]:

            raise ValueError(
                f"Image changed after verification: {name}"
            )

        if phash != row["phash"]:

            raise ValueError(
                f"Perceptual hash changed: {name}"
            )

        if sha in existing_hashes:

            raise ValueError(
                f"Unexpected exact duplicate: {name}"
            )

        current_phash = int(phash, 16)

        if any(

            (current_phash ^ previous).bit_count() <= 6

            for previous in existing_phashes

        ):

            raise ValueError(
                f"Unexpected near duplicate: {name}"
            )

        new_row = {

            field: ""

            for field in fields

        }

        new_row.update({

            "absolute_path": str(path),

            "class": HEALTHY,

            "crop": "Potato",

            "source": "targeted_healthy",

            "split": "train",

            "group_id": f"targeted_{sha}",

            "capture_date": "",

            "archive_path": "",

            "sha256": sha,

            "phash": phash

        })

        selected.append(new_row)

        existing_hashes.add(sha)

        existing_phashes.append(current_phash)

        print(f"SELECTED: {name}")

    if len(selected) != EXPECTED_TARGETED:

        raise ValueError(

            f"Expected {EXPECTED_TARGETED} "
            f"targeted images, found {len(selected)}"

        )

    if len(selected) + len(excluded) != len(manifest):

        raise ValueError(
            "Targeted image accounting failed"
        )

    splits["train"].extend(selected)

    check_split_integrity(splits)

    if len(splits["train"]) != 7931:

        raise ValueError(
            "Unexpected final training count"
        )

    for split in ["valid", "test", "field_dev"]:

        original_rows, _ = read_csv(
            V2 / f"{split}.csv"
        )

        if splits[split] != original_rows:

            raise ValueError(
                f"Protected split changed: {split}"
            )

    print("Validation split preservation: PASSED")
    print("Test split preservation: PASSED")
    print("Field development preservation: PASSED")

    OUTPUT.mkdir()

    all_rows = []

    for split, rows in splits.items():

        write_csv(

            OUTPUT / f"{split}.csv",

            rows,

            fields

        )

        all_rows.extend(rows)

    write_csv(

        OUTPUT / "all_splits.csv",

        all_rows,

        fields

    )

    write_csv(

        OUTPUT / "targeted_train.csv",

        selected,

        fields

    )

    write_csv(

        OUTPUT / "excluded_targeted_images.csv",

        excluded,

        ["image", "reason"]

    )

    # Preserve source-specific evaluation manifests.

    for filename in [

        "irish_train.csv",

        "irish_valid.csv",

        "irish_test.csv"

    ]:

        source = V2 / filename

        if source.is_file():

            (OUTPUT / filename).write_bytes(
                source.read_bytes()
            )

    print_distribution(

        splits["train"],

        "V3 TRAINING CLASS AND SOURCE DISTRIBUTION"

    )

    summary = {

        "dataset_version": "Potato_V3",

        "base_dataset": str(V2),

        "original_training_images":
            original_train_count,

        "targeted_collected": len(manifest),

        "targeted_selected": len(selected),

        "targeted_excluded": len(excluded),

        "split_counts": {

            split: len(rows)

            for split, rows in splits.items()

        },

        "training_class_counts": dict(

            Counter(

                row["class"]

                for row in splits["train"]

            )

        ),

        "training_source_counts": dict(

            Counter(

                row["source"]

                for row in splits["train"]

            )

        ),

        "validation_preserved": True,

        "test_preserved": True,

        "field_dev_preserved": True,

        "exact_hash_split_isolation": True,

        "similarity_group_isolation": True,

        "total_images": len(all_rows)

    }

    with (
        OUTPUT / "dataset_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL V3 DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Original training images: "
        f"{original_train_count:,}"
    )

    print(
        f"New targeted healthy images: "
        f"{len(selected)}"
    )

    print(
        f"Excluded targeted images: "
        f"{len(excluded)}"
    )

    print()

    for split, rows in splits.items():

        print(f"{split:12s}: {len(rows):,}")

    print(
        f"\nTotal dataset images: {len(all_rows):,}"
    )

    print("\nOutput folder:", OUTPUT)

    print("\nOriginal V2 dataset preserved.")
    print("All original photographs preserved.")
    print("All model checkpoints preserved.")
    print("Original application preserved.")

    print("\nV3 DATASET PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
