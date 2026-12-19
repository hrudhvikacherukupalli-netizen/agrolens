
import csv
import json
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent

CANDIDATES = ROOT / "apple_tomato_v2_candidates"
REVIEW = ROOT / "apple_tomato_v2_review"
ORIGINAL = ROOT / "final_splits_v1"
OUTPUT = ROOT / "apple_tomato_dataset_v2"

SEED = 42
rng = random.Random(SEED)

# Enable only after confirming source label mappings.
ALLOW_APPLE_RUST = False
ALLOW_TOMATO_MAPPING = False

APPLE_CLASSES = [
    "Apple___Apple_Scab",
    "Apple___Black_Rot",
    "Apple___Cedar_Apple_Rust",
    "Apple___Healthy",
]

TOMATO_CLASSES = [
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

CLASSES = {
    "Apple": APPLE_CLASSES,
    "Tomato": TOMATO_CLASSES,
}

REJECTED_SAMPLES = {
    "Tomato___Spider_Mites": {8, 14, 17, 18, 21, 24},
    "Tomato___Mosaic_Virus": {22},
}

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


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)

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


def load_rejected_samples():
    rows = read_csv(
        REVIEW / "review_manifest.csv"
    )

    excluded = set()

    for row in rows:
        class_name = row["class"]
        sample_number = int(row["sample_number"])

        if sample_number in REJECTED_SAMPLES.get(
            class_name, set()
        ):
            excluded.add(row["sha256"])

    return excluded


def normalize(row, crop, split):
    return {
        "absolute_path": row["absolute_path"],
        "class": row["class"],
        "crop": crop,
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
        "label_status": "existing_dataset",
    }


def load_original(crop):
    result = {}

    for split in (
        "train", "valid", "test", "field_dev"
    ):
        path = ORIGINAL / crop / f"{split}.csv"

        rows = read_csv(path)

        result[split] = [
            normalize(row, crop, split)
            for row in rows
        ]

    return result


def candidate_allowed(row, excluded):
    class_name = row["class"]

    if row["sha256"] in excluded:
        return False, "visual_review_exclusion"

    if class_name == "Apple___Cedar_Apple_Rust":
        if not ALLOW_APPLE_RUST:
            return False, "rust_species_unconfirmed"

    if class_name.startswith("Tomato___"):
        if not ALLOW_TOMATO_MAPPING:
            return False, "class_mapping_unconfirmed"

    return True, ""


def normalize_candidate(row, split):
    crop = row["class"].split("___")[0]

    return {
        "absolute_path": row["absolute_path"],
        "class": row["class"],
        "crop": crop,
        "source": row["source"],
        "split": split,
        "group_id": row["group_id"],
        "sha256": row["sha256"],
        "phash": row["phash"],
        "archive_path": row["archive_path"],
        "original_split": row["original_split"],
        "label_status": "experimental_source_label",
    }


def split_apple(rows):
    by_class = defaultdict(list)

    for row in rows:
        by_class[row["class"]].append(row)

    result = {
        "train": [],
        "field_valid": [],
        "field_test": [],
    }

    for class_name, items in sorted(
        by_class.items()
    ):
        rng.shuffle(items)

        count = len(items)
        n_valid = int(count * 0.15)
        n_test = int(count * 0.15)

        partitions = {
            "field_valid": items[:n_valid],
            "field_test": items[
                n_valid:n_valid + n_test
            ],
            "train": items[n_valid + n_test:],
        }

        for split, selected in partitions.items():
            result[split].extend(
                normalize_candidate(row, split)
                for row in selected
            )

    return result


def split_tomato(rows):
    result = {
        "train": [],
        "field_valid": [],
        "field_test": [],
    }

    mapping = {
        "train": "train",
        "valid": "field_valid",
        "val": "field_valid",
        "test": "field_test",
    }

    for row in rows:
        source_split = row["original_split"]

        if source_split not in mapping:
            raise ValueError(
                f"Unknown Tomato split: {source_split}"
            )

        split = mapping[source_split]

        result[split].append(
            normalize_candidate(row, split)
        )

    return result


def verify_splits(crop, splits):
    seen_sha = {}
    seen_groups = {}

    for split, rows in splits.items():
        for row in rows:
            path = Path(row["absolute_path"])

            if not path.is_file():
                raise FileNotFoundError(path)

            if row["class"] not in CLASSES[crop]:
                raise ValueError(
                    f"Unexpected class: {row['class']}"
                )

            sha = row["sha256"]
            group = row["group_id"]

            if sha in seen_sha:
                if seen_sha[sha] != split:
                    raise RuntimeError(
                        f"Cross-split SHA overlap: {sha}"
                    )

            if group in seen_groups:
                if seen_groups[group] != split:
                    raise RuntimeError(
                        f"Cross-split group overlap: {group}"
                    )

            seen_sha[sha] = split
            seen_groups[group] = split

            if row["source"] in (
                "apple_2021", "tomato_2025"
            ):
                if sha256(path) != sha:
                    raise RuntimeError(
                        f"Candidate changed: {path}"
                    )

    train_classes = {
        row["class"] for row in splits["train"]
    }

    if train_classes != set(CLASSES[crop]):
        raise RuntimeError(
            f"Missing training classes for {crop}"
        )

    print(f"{crop} split integrity: PASS")


def main():
    print("=" * 70)
    print("AGROLENS FINAL EXPERIMENTAL DATASET BUILDER")
    print("=" * 70)

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    candidates = read_csv(
        CANDIDATES / "candidate_manifest.csv"
    )

    excluded = load_rejected_samples()

    eligible = defaultdict(list)
    rejected = []

    for row in candidates:
        allowed, reason = candidate_allowed(
            row, excluded
        )

        if not allowed:
            rejected.append({
                "class": row["class"],
                "absolute_path": row["absolute_path"],
                "sha256": row["sha256"],
                "reason": reason,
            })
            continue

        crop = row["class"].split("___")[0]
        eligible[crop].append(row)

    all_results = {}
    summary = {}

    for crop in ("Apple", "Tomato"):
        print("\n" + "=" * 70)
        print(crop.upper())
        print("=" * 70)

        original = load_original(crop)

        if crop == "Apple":
            new = split_apple(eligible[crop])
        else:
            new = split_tomato(eligible[crop])

        splits = {
            "train": original["train"] + new["train"],
            "valid": original["valid"],
            "test": original["test"],
            "field_dev": original["field_dev"],
            "field_valid": new["field_valid"],
            "field_test": new["field_test"],
        }

        verify_splits(crop, splits)

        summary[crop] = {
            "original_train": len(original["train"]),
            "new_train": len(new["train"]),
            "new_field_valid": len(new["field_valid"]),
            "new_field_test": len(new["field_test"]),
            "total_train": len(splits["train"]),
            "training_class_counts": dict(Counter(
                row["class"]
                for row in splits["train"]
            )),
            "new_training_class_counts": dict(Counter(
                row["class"]
                for row in new["train"]
            )),
            "split_counts": {
                name: len(rows)
                for name, rows in splits.items()
            },
            "eligible_new_images": len(eligible[crop]),
            "ready_for_finetuning": bool(new["train"]),
        }

        all_results[crop] = splits

        for name, rows in splits.items():
            print(f"{name:20s}: {len(rows):6d}")

        print("\nNew training images by class:")

        for name, count in sorted(
            summary[crop][
                "new_training_class_counts"
            ].items()
        ):
            print(f"{name:45s} {count:5d}")

        if not new["train"]:
            print(
                "BLOCKED: No eligible new training data."
            )

    OUTPUT.mkdir(parents=True)

    for crop, splits in all_results.items():
        for split, rows in splits.items():
            write_csv(
                OUTPUT / crop / f"{split}.csv",
                rows
            )

        write_csv(
            OUTPUT / crop / "all_splits.csv",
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
            "reason",
        ]
    )

    report = {
        "crops": summary,
        "candidate_count": len(candidates),
        "excluded_count": len(rejected),
        "exclusion_reasons": dict(Counter(
            row["reason"] for row in rejected
        )),
        "apple_rust_enabled": ALLOW_APPLE_RUST,
        "tomato_mapping_enabled": ALLOW_TOMATO_MAPPING,
        "original_validation_preserved": True,
        "original_test_preserved": True,
        "training_performed": False,
        "checkpoints_modified": False,
        "application_modified": False,
        "limitations": [
            "Candidate labels are not individually certified.",
            "Apple split is image-level, not orchard-level.",
            "Related plants may remain across splits.",
            "Perceptual duplicate checks are not exhaustive.",
            "Tomato mapping and Apple rust require confirmation."
        ],
    }

    with (
        OUTPUT / "dataset_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)

    for crop, data in summary.items():
        print(
            f"{crop}: "
            f"{data['new_train']} new training images"
        )

    print("Excluded candidates:", len(rejected))
    print("Output:", OUTPUT)
    print("Original datasets preserved.")
    print("No checkpoint modified.")
    print("No application modified.")


if __name__ == "__main__":
    main()
