from pathlib import Path
from collections import Counter, defaultdict
import csv
import random

ROOT = Path(r"C:\AgroLens\AgroLens")
DATASET = ROOT / "final_dataset_v1"
OUTPUT = ROOT / "final_splits_v1"

SEED = 42
random.seed(SEED)

# Exclude ambiguous PlantDoc mappings
# until their labels can be verified.
AMBIGUOUS_PD = {
    "Apple___Cedar_Apple_Rust",
    "Corn___Northern_Leaf_Blight",
    "Corn___Common_Rust",
    "Tomato___Yellow_Leaf_Curl_Virus",
}


def read_csv(path):
    with path.open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 65)
    print("AGROLENS FINAL DATASET SPLITTING")
    print("=" * 65)

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    rows = read_csv(DATASET / "image_hashes.csv")
    pairs = read_csv(DATASET / "similarity_report.csv")

    records = {
        r["local_path"]: r for r in rows
    }

    parent = {
        path: path for path in records
    }

    excluded = defaultdict(set)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a = find(a)
        b = find(b)

        if a != b:
            parent[b] = a

    print("\nPHASE 1: Applying quality safeguards")

    for path, row in records.items():

        if (
            row["source"] == "plantdoc"
            and row["class"] in AMBIGUOUS_PD
        ):
            excluded[path].add(
                "ambiguous_plantdoc_label"
            )

    for pair in pairs:

        a = pair["image_a"]
        b = pair["image_b"]

        d = int(pair["hash_distance"])

        conflict = (
            pair["label_conflict"] == "True"
        )

        overlap = (
            pair["test_overlap"] == "True"
        )

        # Keep detected similarity groups together.
        union(a, b)

        # Strong similarity with conflicting labels.
        if conflict and d <= 4:
            excluded[a].add(
                "potential_label_conflict"
            )
            excluded[b].add(
                "potential_label_conflict"
            )

        # Protect the PlantDoc test set.
        if overlap:

            for path in [a, b]:

                if records[path]["split"] != "test":
                    excluded[path].add(
                        "potential_test_leakage"
                    )

    groups = defaultdict(list)

    for path in records:
        groups[find(path)].append(path)

    # Protect against indirect overlap through
    # connected similarity groups.
    for members in groups.values():

        contains_test = any(
            records[p]["source"] == "plantdoc"
            and records[p]["split"] == "test"
            for p in members
        )

        if contains_test:

            for p in members:

                if records[p]["split"] != "test":
                    excluded[p].add(
                        "test_connected_group"
                    )

    print("Images flagged for exclusion:", len(excluded))
    print("Similarity groups:", len(groups))

    print("\nPHASE 2: Assigning dataset splits")

    assignments = {}
    pending_groups = []

    for members in groups.values():

        usable = [
            p for p in members
            if p not in excluded
        ]

        if not usable:
            continue

        has_pd_test = any(
            records[p]["source"] == "plantdoc"
            and records[p]["split"] == "test"
            for p in usable
        )

        has_pd_train = any(
            records[p]["source"] == "plantdoc"
            and records[p]["split"] == "train"
            for p in usable
        )

        if has_pd_test:

            for p in usable:
                assignments[p] = "field_dev"

        elif has_pd_train:

            for p in usable:
                assignments[p] = "train"

        else:
            pending_groups.append(usable)

    # Calculate per-class PlantVillage targets.
    pv_totals = Counter(
        row["class"]
        for path, row in records.items()
        if row["source"] == "plantvillage"
        and path not in excluded
    )

    targets = {}

    for label, total in pv_totals.items():

        val_count = round(total * 0.10)
        test_count = round(total * 0.10)

        targets[label] = {
            "train": total - val_count - test_count,
            "valid": val_count,
            "test": test_count
        }

    pv_counts = Counter()

    for path, split in assignments.items():

        row = records[path]

        if row["source"] == "plantvillage":
            pv_counts[(row["class"], split)] += 1

    random.shuffle(pending_groups)

    # Larger groups first to reduce imbalance.
    pending_groups.sort(
        key=len, reverse=True
    )

    for members in pending_groups:

        group_counts = Counter(
            records[p]["class"]
            for p in members
        )

        def score(split):

            result = 0.0

            for label, count in group_counts.items():

                target = targets[label][split]

                remaining = (
                    target
                    - pv_counts[(label, split)]
                )

                result += count * (
                    remaining / max(target, 1)
                )

            return result

        options = ["train", "valid", "test"]
        random.shuffle(options)

        selected = max(options, key=score)

        for path in members:

            assignments[path] = selected

            label = records[path]["class"]

            pv_counts[(label, selected)] += 1

    print("\nPHASE 3: Verifying split integrity")

    assert len(assignments) + len(excluded) == len(records)

    for members in groups.values():

        used_splits = {
            assignments[p]
            for p in members
            if p in assignments
        }

        if len(used_splits) > 1:
            raise RuntimeError(
                "Similarity group crosses splits."
            )

    for path, split in assignments.items():

        row = records[path]

        if (
            row["source"] == "plantdoc"
            and row["split"] == "test"
            and split != "field_dev"
        ):
            raise RuntimeError(
                "PlantDoc test leakage detected."
            )

    print("Similarity group integrity: PASSED")
    print("PlantDoc test isolation: PASSED")
    print("Image accounting: PASSED")

    print("\nPHASE 4: Creating manifests")

    OUTPUT.mkdir(parents=True)

    final_rows = []
    excluded_rows = []

    counts = Counter()
    source_counts = Counter()

    for path, row in records.items():

        record = dict(row)

        if path in excluded:

            record["reason"] = ";".join(
                sorted(excluded[path])
            )

            excluded_rows.append(record)
            continue

        split = assignments[path]

        record["original_split"] = row["split"]
        record["split"] = split
        record["crop"] = row["class"].split("___")[0]
        record["group_id"] = find(path)

        record["absolute_path"] = str(
            DATASET / path
        )

        final_rows.append(record)

        counts[(row["class"], split)] += 1

        source_counts[
            (row["source"], split)
        ] += 1

    fields = list(final_rows[0].keys())

    write_csv(
        OUTPUT / "all_splits.csv",
        final_rows,
        fields
    )

    write_csv(
        OUTPUT / "excluded_images.csv",
        excluded_rows,
        list(rows[0].keys()) + ["reason"]
    )

    for split in [
        "train", "valid", "test", "field_dev"
    ]:

        subset = [
            r for r in final_rows
            if r["split"] == split
        ]

        write_csv(
            OUTPUT / f"{split}.csv",
            subset,
            fields
        )

    for crop in [
        "Apple", "Corn", "Potato", "Tomato"
    ]:

        crop_dir = OUTPUT / crop
        crop_dir.mkdir()

        for split in [
            "train", "valid", "test", "field_dev"
        ]:

            subset = [
                r for r in final_rows
                if r["crop"] == crop
                and r["split"] == split
            ]

            write_csv(
                crop_dir / f"{split}.csv",
                subset,
                fields
            )

    print("\n" + "=" * 75)
    print("FINAL CLASS DISTRIBUTION")
    print("=" * 75)

    print(
        f"{'Class':43}"
        f"{'Train':>7}"
        f"{'Valid':>7}"
        f"{'Test':>7}"
        f"{'Field':>7}"
    )

    labels = sorted({
        r["class"] for r in final_rows
    })

    for label in labels:

        print(
            f"{label:43}"
            f"{counts[(label, 'train')]:7}"
            f"{counts[(label, 'valid')]:7}"
            f"{counts[(label, 'test')]:7}"
            f"{counts[(label, 'field_dev')]:7}"
        )

    print("\n===== SOURCE DISTRIBUTION =====")

    for (source, split), count in sorted(
        source_counts.items()
    ):
        print(f"{source:15} {split:12} {count:6}")

    print("\n===== EXCLUSION REASONS =====")

    reasons = Counter(
        reason
        for values in excluded.values()
        for reason in values
    )

    for reason, count in reasons.most_common():
        print(f"{reason}: {count}")

    print("\n===== FINAL SUMMARY =====")

    for split in [
        "train", "valid", "test", "field_dev"
    ]:

        total = sum(
            1 for r in final_rows
            if r["split"] == split
        )

        print(f"{split}: {total:,}")

    print("Total retained images:", len(final_rows))
    print("Total excluded images:", len(excluded))
    print("Total classes:", len(labels))
    print("Output folder:", OUTPUT)

    print("\nNo original images deleted or moved.")
    print("=" * 65)
    print("FINAL DATASET SPLITTING COMPLETE")


if __name__ == "__main__":
    main()