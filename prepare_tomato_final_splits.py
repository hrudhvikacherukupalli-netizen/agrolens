
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent

CANDIDATES = (
    ROOT / "apple_tomato_v2_candidates"
    / "candidate_manifest.csv"
)

REVIEW = (
    ROOT / "apple_tomato_v2_review"
    / "review_manifest.csv"
)

ORIGINAL = ROOT / "final_splits_v1" / "Tomato"

OUTPUT = ROOT / "tomato_dataset_v2"

CLASSES = [
    "Tomato___Bacterial_Spot",
    "Tomato___Early_Blight",
    "Tomato___Healthy",
    "Tomato___Late_Blight",
    "Tomato___Leaf_Mold",
    "Tomato___Mosaic_Virus",
    "Tomato___Septoria_Leaf_Spot",
    "Tomato___Spider_Mites",
    "Tomato___Target_Spot",
    "Tomato___Yellow_Leaf_Curl_Virus",
]

FIELDS = [
    "absolute_path",
    "class",
    "crop",
    "source",
    "split",
    "group_id",
    "sha256",
    "phash",
    "archive_path",
    "original_split",
    "label_status",
]

# Exclude suspicious and visibly related samples.
REJECTED_SAMPLES = {
    "Tomato___Spider_Mites": {
        7, 8, 14, 17, 18, 21, 24
    },
    "Tomato___Mosaic_Virus": {22},
    "Tomato___Healthy": {1, 9, 13, 15, 18},
    "Tomato___Late_Blight": {14, 22},
    "Tomato___Yellow_Leaf_Curl_Virus": {8, 9},
}

SPLIT_MAPPING = {
    "train": "train",
    "valid": "field_valid",
    "val": "field_valid",
    "test": "field_test",
}


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def hash_distance(a, b):
    return (
        int(a, 16) ^ int(b, 16)
    ).bit_count()


def normalize(row, split, new=False):
    return {
        "absolute_path": row["absolute_path"],
        "class": row["class"],
        "crop": "Tomato",
        "source": row["source"],
        "split": split,
        "group_id": row.get(
            "group_id", row["sha256"]
        ),
        "sha256": row["sha256"],
        "phash": row.get("phash", ""),
        "archive_path": row.get("archive_path", ""),
        "original_split": row.get(
            "original_split", split
        ),
        "label_status": (
            "corroborated_experimental_mapping"
            if new else "existing_dataset"
        ),
    }


def load_visual_exclusions():
    excluded = set()

    for row in read_csv(REVIEW):
        class_name = row["class"]

        sample_number = int(
            row["sample_number"]
        )

        if sample_number in REJECTED_SAMPLES.get(
            class_name, set()
        ):
            excluded.add(row["sha256"])

    return excluded


def verify_candidate(row):
    path = Path(row["absolute_path"])

    if not path.is_file():
        raise FileNotFoundError(path)

    if sha256(path) != row["sha256"]:
        raise RuntimeError(
            f"Candidate hash mismatch: {path}"
        )

    if row["class"] not in CLASSES:
        raise RuntimeError(
            f"Unsupported class: {row['class']}"
        )

    if row["original_split"] not in SPLIT_MAPPING:
        raise RuntimeError(
            f"Unknown source split: "
            f"{row['original_split']}"
        )


def reject(row, reason):
    return {
        "class": row["class"],
        "absolute_path": row["absolute_path"],
        "sha256": row["sha256"],
        "original_split": row["original_split"],
        "reason": reason,
    }


def filter_related_images(rows):
    # Conservative additional similarity screening.
    # Remove both members of conflicting or
    # cross-split near-duplicate pairs.

    excluded = defaultdict(set)

    for i, first in enumerate(rows):
        for j in range(i + 1, len(rows)):
            second = rows[j]

            cross_split = (
                first["original_split"]
                != second["original_split"]
            )

            cross_class = (
                first["class"] != second["class"]
            )

            if not cross_split and not cross_class:
                continue

            same_group = (
                first["group_id"]
                == second["group_id"]
            )

            same_hash = (
                first["sha256"]
                == second["sha256"]
            )

            near_duplicate = (
                hash_distance(
                    first["phash"],
                    second["phash"]
                ) <= 10
            )

            if (
                same_group
                or same_hash
                or near_duplicate
            ):
                reason = (
                    "possible_cross_class_duplicate"
                    if cross_class
                    else "possible_cross_split_duplicate"
                )

                excluded[i].add(reason)
                excluded[j].add(reason)

    retained = []
    rejected = []

    for index, row in enumerate(rows):
        if index in excluded:
            rejected.append(
                reject(
                    row,
                    ";".join(
                        sorted(excluded[index])
                    )
                )
            )
        else:
            retained.append(row)

    return retained, rejected


def verify_final_splits(splits):
    seen_hashes = {}
    seen_groups = {}

    for split, rows in splits.items():
        for row in rows:
            path = Path(row["absolute_path"])

            if not path.is_file():
                raise FileNotFoundError(path)

            if row["class"] not in CLASSES:
                raise RuntimeError(
                    f"Unexpected class: {row['class']}"
                )

            sha = row["sha256"]
            group = row["group_id"]

            if (
                sha in seen_hashes
                and seen_hashes[sha] != split
            ):
                raise RuntimeError(
                    f"Cross-split hash overlap: {sha}"
                )

            if (
                group in seen_groups
                and seen_groups[group] != split
            ):
                raise RuntimeError(
                    f"Cross-split group overlap: {group}"
                )

            seen_hashes[sha] = split
            seen_groups[group] = split

            if row["label_status"] == (
                "corroborated_experimental_mapping"
            ):
                expected_split = SPLIT_MAPPING[
                    row["original_split"]
                ]

                if expected_split != split:
                    raise RuntimeError(
                        "Original source split violated"
                    )

    training_classes = {
        row["class"]
        for row in splits["train"]
    }

    if training_classes != set(CLASSES):
        raise RuntimeError(
            "Missing original training classes"
        )

    print("Final split integrity: PASS")


def main():
    print("=" * 70)
    print("AGROLENS TOMATO V2 DATASET PREPARATION")
    print("=" * 70)

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    candidates = [
        row for row in read_csv(CANDIDATES)
        if row["class"].startswith("Tomato___")
    ]

    print("Tomato candidates:", len(candidates))

    if len(candidates) != 551:
        raise RuntimeError(
            "Unexpected Tomato candidate count"
        )

    visual_exclusions = load_visual_exclusions()

    eligible = []
    rejected = []

    for row in candidates:
        verify_candidate(row)

        if row["sha256"] in visual_exclusions:
            rejected.append(
                reject(
                    row,
                    "visual_review_exclusion"
                )
            )
        else:
            eligible.append(row)

    print(
        "Visual exclusions:",
        len(rejected)
    )

    eligible, related_rejections = (
        filter_related_images(eligible)
    )

    rejected.extend(related_rejections)

    print(
        "Additional similarity exclusions:",
        len(related_rejections)
    )

    original = {}

    for split in (
        "train", "valid", "test", "field_dev"
    ):
        original[split] = [
            normalize(row, split)
            for row in read_csv(
                ORIGINAL / f"{split}.csv"
            )
        ]

    expected_counts = {
        "train": 15089,
        "valid": 1813,
        "test": 1813,
        "field_dev": 63,
    }

    for split, expected in expected_counts.items():
        if len(original[split]) != expected:
            raise RuntimeError(
                f"Unexpected original {split} count"
            )

    new = {
        "train": [],
        "field_valid": [],
        "field_test": [],
    }

    for row in eligible:
        split = SPLIT_MAPPING[
            row["original_split"]
        ]

        new[split].append(
            normalize(row, split, new=True)
        )

    splits = {
        "train": original["train"] + new["train"],
        "valid": original["valid"],
        "test": original["test"],
        "field_dev": original["field_dev"],
        "field_valid": new["field_valid"],
        "field_test": new["field_test"],
    }

    verify_final_splits(splits)

    if not new["train"]:
        raise RuntimeError(
            "No eligible new training images"
        )

    if not new["field_valid"]:
        raise RuntimeError(
            "No eligible new validation images"
        )

    if not new["field_test"]:
        raise RuntimeError(
            "No eligible new test images"
        )

    counts = {
        split: Counter(
            row["class"] for row in rows
        )
        for split, rows in new.items()
    }

    print("\nNEW FIELD IMAGES BY CLASS")
    print("-" * 76)

    print(
        f"{'Class':42s}"
        f"{'Train':>10s}"
        f"{'Valid':>10s}"
        f"{'Test':>10s}"
    )

    for name in CLASSES:
        print(
            f"{name:42s}"
            f"{counts['train'][name]:10d}"
            f"{counts['field_valid'][name]:10d}"
            f"{counts['field_test'][name]:10d}"
        )

    print("-" * 76)

    print(
        f"{'TOTAL':42s}"
        f"{len(new['train']):10d}"
        f"{len(new['field_valid']):10d}"
        f"{len(new['field_test']):10d}"
    )

    OUTPUT.mkdir(parents=True)

    for split, rows in splits.items():
        write_csv(
            OUTPUT / f"{split}.csv",
            rows
        )

    write_csv(
        OUTPUT / "all_splits.csv",
        [
            row
            for rows in splits.values()
            for row in rows
        ]
    )

    write_csv(
        OUTPUT / "excluded_candidates.csv",
        rejected,
        [
            "class",
            "absolute_path",
            "sha256",
            "original_split",
            "reason",
        ]
    )

    summary = {
        "crop": "Tomato",
        "class_names": CLASSES,
        "candidate_count": len(candidates),
        "eligible_candidates": len(eligible),
        "excluded_candidates": len(rejected),
        "original_train": len(original["train"]),
        "new_train": len(new["train"]),
        "total_train": len(splits["train"]),
        "split_counts": {
            split: len(rows)
            for split, rows in splits.items()
        },
        "new_class_counts": {
            split: dict(counter)
            for split, counter in counts.items()
        },
        "exclusion_reasons": dict(Counter(
            row["reason"] for row in rejected
        )),
        "source_dataset": (
            "https://zenodo.org/records/15868289"
        ),
        "mapping_status": (
            "Corroborated but not formally certified"
        ),
        "original_source_splits_preserved": True,
        "original_validation_preserved": True,
        "original_test_preserved": True,
        "similarity_threshold": 10,
        "training_performed": False,
        "checkpoints_modified": False,
        "application_modified": False,
        "limitations": [
            "Class mapping remains provisional.",
            "Individual labels are not expert verified.",
            "Related plants may remain across splits.",
            "Similarity screening is not exhaustive.",
            "New images do not cover all ten classes.",
            "Some categories have very few new images.",
        ],
    }

    with (
        OUTPUT / "dataset_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nFINAL DATASET COUNTS")

    for split, rows in splits.items():
        print(f"{split:20s}: {len(rows):6d}")

    print("\n" + "=" * 70)
    print("TOMATO DATASET PREPARATION COMPLETE")
    print("=" * 70)

    print("New training images:", len(new["train"]))
    print("Excluded candidates:", len(rejected))
    print("Original datasets preserved.")
    print("Apple V2 preserved.")
    print("No checkpoint modified.")
    print("Application unchanged.")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
