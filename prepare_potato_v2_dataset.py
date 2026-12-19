import csv
import io
import json
import random
import hashlib
import zipfile

from pathlib import Path
from collections import Counter, defaultdict
from contextlib import ExitStack

from PIL import Image, ImageOps
import imagehash

from inspect_potato_field_dataset import BKTree


ROOT = Path(r"C:\AgroLens\AgroLens")
DOWNLOADS = Path.home() / "Downloads"

OUTPUT = ROOT / "potato_dataset_v2"

METADATA = (
    ROOT / "potato_metadata_v2"
    / "combined_manifest_with_metadata.csv"
)

HEALTHY_REPORT = (
    ROOT / "potato_field_inspection"
    / "near_duplicates.csv"
)

DISEASE_REPORT = (
    ROOT / "potato_disease_inspection"
    / "near_duplicates.csv"
)

CONFLICT_REPORT = (
    ROOT / "potato_disease_inspection"
    / "cross_class_matches.csv"
)

EXISTING_HASHES = (
    ROOT / "final_dataset_v1"
    / "image_hashes.csv"
)

OLD_SPLITS = (
    ROOT / "final_splits_v1" / "Potato"
)

GOOGLE_DEV = (
    ROOT / "final_independent_test"
)

SEED = 42
HASH_THRESHOLD = 6

TARGETS = {
    "train": 2000,
    "valid": 300,
    "test": 300
}

VALID_DATES = {
    "2023:01:16",
    "2023:02:02"
}

TEST_DATES = {
    "2023:01:13",
    "2023:02:23"
}

CLASSES = [
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight"
]

FIELDS = [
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
]

random.seed(SEED)


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def write_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


class UnionFind:

    def __init__(self, n):

        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):

        while self.parent[x] != x:

            self.parent[x] = self.parent[
                self.parent[x]
            ]

            x = self.parent[x]

        return x

    def union(self, a, b):

        a = self.find(a)
        b = self.find(b)

        if a == b:
            return

        if self.size[a] < self.size[b]:
            a, b = b, a

        self.parent[b] = a
        self.size[a] += self.size[b]


def assigned_split(row):

    date = row["capture_date"][:10]

    if not date:
        return "exclude"

    if date in VALID_DATES:
        return "valid"

    if date in TEST_DATES:
        return "test"

    return "train"


def build_reference_index():

    print("\nBuilding existing dataset reference index...")

    tree = BKTree()
    exact = set()

    count = 0

    for row in read_csv(EXISTING_HASHES):

        sha = row.get("sha256", "")
        phash = row.get("phash", "")

        if not sha or not phash:
            raise RuntimeError(
                "Missing existing image fingerprint."
            )

        exact.add(sha)

        tree.add(int(phash, 16), count)

        count += 1

    print("Existing fingerprints loaded:", count)

    google_count = 0

    for class_name in CLASSES:

        folder = GOOGLE_DEV / class_name

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png",
                ".webp", ".bmp", ".tif", ".tiff"
            }:
                continue

            data = path.read_bytes()

            sha = hashlib.sha256(
                data
            ).hexdigest()

            with Image.open(
                io.BytesIO(data)
            ) as img:

                img = ImageOps.exif_transpose(
                    img
                ).convert("RGB")

                value = int(
                    str(imagehash.phash(img)),
                    16
                )

            exact.add(sha)

            tree.add(value, count)

            count += 1
            google_count += 1

    print(
        "Google development images indexed:",
        google_count
    )

    if google_count == 0:
        raise RuntimeError(
            "No Google development images found."
        )

    return tree, exact


def select_balanced(groups, target):

    by_date = defaultdict(list)

    for group in groups:

        by_date[
            group["capture_date"][:10]
        ].append(group)

    for items in by_date.values():
        random.shuffle(items)

    selected = []

    dates = sorted(by_date)

    random.shuffle(dates)

    while len(selected) < target:

        added = False

        for date in dates:

            if by_date[date]:

                selected.append(
                    by_date[date].pop()
                )

                added = True

                if len(selected) >= target:
                    break

        if not added:
            break

    return selected


def main():

    print("=" * 65)
    print("AGROLENS POTATO V2 DATASET PREPARATION")
    print("=" * 65)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    rows = read_csv(METADATA)

    print("Candidate images:", len(rows))

    by_name = {
        row["archive_path"]: i
        for i, row in enumerate(rows)
    }

    if len(by_name) != len(rows):

        raise RuntimeError(
            "Duplicate archive paths detected."
        )

    uf = UnionFind(len(rows))

    excluded = defaultdict(set)

    print("\nBuilding similarity groups...")

    # Group every identical perceptual hash.

    seen_hash = {}

    for i, row in enumerate(rows):

        value = row["phash"]

        if value in seen_hash:

            uf.union(i, seen_hash[value])

        else:

            seen_hash[value] = i

    pair_count = 0

    for report in [
        HEALTHY_REPORT,
        DISEASE_REPORT
    ]:

        for pair in read_csv(report):

            a = by_name.get(pair["image"])

            b = by_name.get(
                pair["matched_image"]
            )

            if a is None or b is None:
                continue

            distance = int(pair["distance"])

            if distance <= HASH_THRESHOLD:

                uf.union(a, b)

                pair_count += 1

    print("Similarity links loaded:", pair_count)

    print("\nChecking potential label conflicts...")

    conflict_count = 0

    for pair in read_csv(CONFLICT_REPORT):

        a = by_name.get(pair["image"])

        b = by_name.get(
            pair["matched_image"]
        )

        # Exact duplicates may have been omitted
        # from the combined manifest.

        for index in [a, b]:

            if index is not None:

                excluded[index].add(
                    "potential_label_conflict"
                )

        if a is not None and b is not None:

            uf.union(a, b)

        conflict_count += 1

    print(
        "Cross-class matches considered:",
        conflict_count
    )

    groups = defaultdict(list)

    for i in range(len(rows)):

        groups[uf.find(i)].append(i)

    print("Similarity groups:", len(groups))

    reference_tree, reference_exact = (
        build_reference_index()
    )

    print("\nChecking external dataset overlap...")

    overlap_count = 0

    for i, row in enumerate(rows, 1):

        index = i - 1

        value = int(row["phash"], 16)

        if row["sha256"] in reference_exact:

            excluded[index].add(
                "existing_exact_overlap"
            )

            overlap_count += 1

        elif reference_tree.search(
            value, HASH_THRESHOLD
        ):

            excluded[index].add(
                "existing_perceptual_overlap"
            )

            overlap_count += 1

        if i % 2000 == 0 or i == len(rows):

            print(
                f"Checked {i}/{len(rows)} | "
                f"Overlap flagged: {overlap_count}",
                flush=True
            )

    print("\nFiltering complete similarity groups...")

    candidates = defaultdict(list)

    exclusion_rows = []

    for group_id, members in groups.items():

        reasons = set()

        group_classes = {
            rows[i]["class"]
            for i in members
        }

        group_splits = {
            assigned_split(rows[i])
            for i in members
        }

        for i in members:

            reasons.update(excluded[i])

        if len(group_classes) != 1:

            reasons.add(
                "mixed_class_similarity_group"
            )

        if "exclude" in group_splits:

            reasons.add(
                "missing_capture_date"
            )

        if len(group_splits) != 1:

            reasons.add(
                "cross_split_similarity_group"
            )

        if reasons:

            for i in members:

                exclusion_rows.append({
                    "archive_path":
                        rows[i]["archive_path"],
                    "class":
                        rows[i]["class"],
                    "group_id":
                        f"irish_{group_id}",
                    "reason":
                        ";".join(sorted(reasons))
                })

            continue

        # Keep one representative per similarity
        # group to reduce repetitive photographs.

        chosen = random.choice(members)

        representative = dict(rows[chosen])

        representative["group_id"] = (
            f"irish_{group_id}"
        )

        split = assigned_split(representative)

        representative["split"] = split

        candidates[
            (split, representative["class"])
        ].append(representative)

        for i in members:

            if i != chosen:

                exclusion_rows.append({
                    "archive_path":
                        rows[i]["archive_path"],
                    "class":
                        rows[i]["class"],
                    "group_id":
                        f"irish_{group_id}",
                    "reason":
                        "similarity_group_redundancy"
                })

    print("\nELIGIBLE FIELD CANDIDATES")

    for split in TARGETS:

        print("\n", split.upper())

        for class_name in CLASSES:

            print(
                class_name,
                len(candidates[
                    (split, class_name)
                ])
            )

    selected = []

    final_targets = {}

    for split, target in TARGETS.items():

        actual_target = min(
            target,
            *[
                len(candidates[
                    (split, class_name)
                ])
                for class_name in CLASSES
            ]
        )

        if actual_target == 0:

            raise RuntimeError(
                f"No balanced candidates for {split}"
            )

        final_targets[split] = actual_target

        for class_name in CLASSES:

            selected.extend(
                select_balanced(
                    candidates[
                        (split, class_name)
                    ],
                    actual_target
                )
            )

    print("\nSELECTED FIELD IMAGES")

    for split, target in final_targets.items():

        print(
            split,
            "| Per class:", target,
            "| Total:", target * len(CLASSES)
        )

    # Verify all selected groups and dates remain
    # isolated across the new field splits.

    group_locations = defaultdict(set)
    date_locations = defaultdict(set)

    for row in selected:

        group_locations[
            row["group_id"]
        ].add(row["split"])

        date_locations[
            row["capture_date"][:10]
        ].add(row["split"])

    if any(
        len(v) > 1
        for v in group_locations.values()
    ):

        raise RuntimeError(
            "Similarity group leakage detected."
        )

    if any(
        len(v) > 1
        for v in date_locations.values()
    ):

        raise RuntimeError(
            "Capture date leakage detected."
        )

    print("\nSimilarity group isolation: PASSED")
    print("Capture date isolation: PASSED")

    # Check existing split manifests before
    # extracting any new photographs.

    existing = []

    for split in [
        "train", "valid", "test", "field_dev"
    ]:

        path = OLD_SPLITS / f"{split}.csv"

        for row in read_csv(path):

            if row["class"] not in CLASSES:
                continue

            image_path = Path(
                row["absolute_path"]
            )

            if not image_path.is_file():

                raise FileNotFoundError(
                    image_path
                )

            existing.append({
                "absolute_path":
                    str(image_path),
                "class":
                    row["class"],
                "crop":
                    "Potato",
                "source":
                    row["source"],
                "split":
                    split,
                "group_id":
                    "existing_" + row["group_id"],
                "capture_date":
                    "",
                "archive_path":
                    row.get("archive_path", ""),
                "sha256":
                    row["sha256"],
                "phash":
                    row["phash"]
            })

    print(
        "\nExisting Potato images retained:",
        len(existing)
    )

    OUTPUT.mkdir()

    write_csv(
        OUTPUT / "excluded_images.csv",
        exclusion_rows,
        [
            "archive_path",
            "class",
            "group_id",
            "reason"
        ]
    )

    write_csv(
        OUTPUT / "selected_field_images.csv",
        selected,
        list(rows[0].keys())
        + ["group_id", "split"]
    )

    print("\nExtracting selected photographs...")

    extracted = []

    with ExitStack() as stack:

        archives = {
            name: stack.enter_context(
                zipfile.ZipFile(
                    DOWNLOADS / name
                )
            )
            for name in [
                "healthy.zip",
                "earlyblt.zip",
                "lateblt.zip"
            ]
        }

        for i, row in enumerate(selected, 1):

            folder = (
                OUTPUT / "images"
                / row["split"]
                / row["class"]
            )

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            destination = (
                folder
                / (row["sha256"] + ".jpg")
            )

            data = archives[
                row["archive"]
            ].read(row["archive_path"])

            actual_sha = hashlib.sha256(
                data
            ).hexdigest()

            if actual_sha != row["sha256"]:

                raise RuntimeError(
                    "Archive fingerprint mismatch: "
                    + row["archive_path"]
                )

            destination.write_bytes(data)

            extracted.append({
                "absolute_path":
                    str(destination),
                "class":
                    row["class"],
                "crop":
                    "Potato",
                "source":
                    "irish_potato",
                "split":
                    row["split"],
                "group_id":
                    row["group_id"],
                "capture_date":
                    row["capture_date"],
                "archive_path":
                    row["archive_path"],
                "sha256":
                    row["sha256"],
                "phash":
                    row["phash"]
            })

            if i % 500 == 0 or i == len(selected):

                print(
                    f"Extracted {i}/{len(selected)}",
                    flush=True
                )

    combined = existing + extracted

    print("\nRunning final leakage checks...")

    sha_locations = defaultdict(set)
    group_locations = defaultdict(set)

    for row in combined:

        sha_locations[
            row["sha256"]
        ].add(row["split"])

        group_locations[
            row["group_id"]
        ].add(row["split"])

    sha_leaks = sum(
        len(v) > 1
        for v in sha_locations.values()
    )

    group_leaks = sum(
        len(v) > 1
        for v in group_locations.values()
    )

    if sha_leaks or group_leaks:

        raise RuntimeError(
            "Final leakage check failed."
        )

    print("Exact fingerprint isolation: PASSED")
    print("Final group isolation: PASSED")

    write_csv(
        OUTPUT / "all_splits.csv",
        combined,
        FIELDS
    )

    for split in [
        "train", "valid", "test", "field_dev"
    ]:

        split_rows = [
            row for row in combined
            if row["split"] == split
        ]

        random.shuffle(split_rows)

        write_csv(
            OUTPUT / f"{split}.csv",
            split_rows,
            FIELDS
        )

    # Separate reports for the new field dataset.

    for split in ["train", "valid", "test"]:

        write_csv(
            OUTPUT / f"irish_{split}.csv",
            [
                row for row in extracted
                if row["split"] == split
            ],
            FIELDS
        )

    distribution = Counter(
        (
            row["split"],
            row["class"],
            row["source"]
        )
        for row in combined
    )

    print("\n" + "=" * 65)
    print("FINAL DATASET DISTRIBUTION")
    print("=" * 65)

    for key, count in sorted(
        distribution.items()
    ):

        print(
            key[0],
            "|", key[1],
            "|", key[2],
            "|", count
        )

    split_totals = Counter(
        row["split"]
        for row in combined
    )

    source_totals = Counter(
        row["source"]
        for row in combined
    )

    summary = {
        "original_field_candidates": len(rows),
        "similarity_groups": len(groups),
        "excluded_field_images":
            len(exclusion_rows),
        "existing_overlap_flagged":
            overlap_count,
        "cross_class_matches_considered":
            conflict_count,
        "new_field_images_selected":
            len(extracted),
        "existing_images_retained":
            len(existing),
        "total_dataset_images":
            len(combined),
        "field_targets_per_class":
            final_targets,
        "split_totals":
            dict(split_totals),
        "source_totals":
            dict(source_totals),
        "validation_dates":
            sorted(VALID_DATES),
        "test_dates":
            sorted(TEST_DATES),
        "exact_fingerprint_leaks":
            sha_leaks,
        "similarity_group_leaks":
            group_leaks,
        "capture_date_isolation":
            True,
        "random_seed":
            SEED
    }

    with (
        OUTPUT / "dataset_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)

    print("\n" + "=" * 65)
    print("FINAL PREPARATION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=2))

    print("\nOutput folder:", OUTPUT)

    print("\nOriginal archives preserved.")
    print("Original datasets preserved.")
    print("Original model checkpoints preserved.")
    print("Original application preserved.")

    print("\nDATASET PREPARATION COMPLETE")


if __name__ == "__main__":
    main()