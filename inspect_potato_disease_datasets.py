import csv
import io
import json
import random
import hashlib
import zipfile

from pathlib import Path
from collections import Counter

from PIL import Image, ImageOps
import imagehash

from inspect_potato_field_dataset import (
    BKTree,
    image_number,
    write_csv,
    create_contact_sheet
)

import inspect_potato_field_dataset as previous


ROOT = Path(r"C:\AgroLens\AgroLens")
DOWNLOADS = Path.home() / "Downloads"

OUTPUT = ROOT / "potato_disease_inspection"

HEALTHY_MANIFEST = (
    ROOT / "potato_field_inspection"
    / "image_manifest.csv"
)

DATASETS = [
    (
        "earlyblt.zip",
        "earlyblt/",
        "Potato___Early_Blight"
    ),
    (
        "lateblt.zip",
        "lateblt/",
        "Potato___Late_Blight"
    )
]

SEED = 42
HASH_THRESHOLD = 6
SAMPLE_COUNT = 48

random.seed(SEED)

FIELDS = [
    "archive",
    "archive_path",
    "class",
    "image_number",
    "sha256",
    "phash",
    "width",
    "height",
    "capture_date",
    "camera"
]


def get_metadata(img):

    exif = img.getexif()

    try:
        nested = exif.get_ifd(34665)
    except Exception:
        nested = {}

    date = (
        nested.get(36867)
        or nested.get(36868)
        or exif.get(36867)
        or exif.get(306)
        or ""
    )

    camera = exif.get(272, "")

    return str(date), str(camera)


def main():

    OUTPUT.mkdir(exist_ok=True)

    previous.OUTPUT = OUTPUT

    print("=" * 65)
    print("AGROLENS POTATO DISEASE DATASET INSPECTION")
    print("=" * 65)

    all_rows = []
    seen_sha = {}
    tree = BKTree()

    hash_members = {}

    exact_duplicates = []
    near_duplicates = []
    cross_class = []
    invalid = []

    summaries = {}

    print("\nLoading existing healthy manifest...")

    with HEALTHY_MANIFEST.open(
        encoding="utf-8", newline=""
    ) as f:

        for row in csv.DictReader(f):

            row["archive"] = "healthy.zip"
            row["capture_date"] = ""
            row["camera"] = ""

            index = len(all_rows)

            value = int(row["phash"], 16)

            tree.add(value, index)

            hash_members.setdefault(
                value, []
            ).append(index)

            seen_sha[row["sha256"]] = index

            all_rows.append(row)

    healthy_count = len(all_rows)

    print(
        "Healthy unique images loaded:",
        healthy_count
    )

    print("\nChecking extended healthy EXIF metadata...")

    with zipfile.ZipFile(
        DOWNLOADS / "healthy.zip"
    ) as archive:

        sample = random.sample(
            all_rows,
            min(30, healthy_count)
        )

        for row in sample:

            with Image.open(
                io.BytesIO(
                    archive.read(row["archive_path"])
                )
            ) as img:

                date, camera = get_metadata(img)

                print(
                    row["archive_path"],
                    "|",
                    date or "Unavailable",
                    "|",
                    camera or "Unavailable"
                )

    for filename, prefix, class_name in DATASETS:

        print("\n" + "=" * 65)
        print("INSPECTING:", class_name)
        print("=" * 65)

        class_rows = []
        dimensions = Counter()
        cameras = Counter()
        dates = Counter()

        duplicate_count = 0
        invalid_count = 0
        near_count = 0
        cross_count = 0

        with zipfile.ZipFile(
            DOWNLOADS / filename
        ) as archive:

            names = [
                name for name in archive.namelist()
                if name.startswith(prefix)
                and name.lower().endswith(".jpg")
                and not Path(name).name.startswith("._")
            ]

            names.sort(key=image_number)

            print("Photographs:", len(names))

            for i, name in enumerate(names, 1):

                try:

                    data = archive.read(name)

                    sha = hashlib.sha256(
                        data
                    ).hexdigest()

                    with Image.open(
                        io.BytesIO(data)
                    ) as img:

                        img.verify()

                    with Image.open(
                        io.BytesIO(data)
                    ) as img:

                        date, camera = get_metadata(img)

                        img = ImageOps.exif_transpose(
                            img
                        ).convert("RGB")

                        img.load()

                        width, height = img.size

                        value = int(
                            str(imagehash.phash(img)),
                            16
                        )

                    dimensions[
                        f"{width}x{height}"
                    ] += 1

                    cameras[
                        camera or "Unavailable"
                    ] += 1

                    if date:
                        dates[date[:10]] += 1

                    if sha in seen_sha:

                        matched = all_rows[
                            seen_sha[sha]
                        ]

                        pair = {
                            "image": name,
                            "class": class_name,
                            "matched_image":
                                matched["archive_path"],
                            "matched_class":
                                matched["class"],
                            "distance": 0,
                            "type": "exact"
                        }

                        exact_duplicates.append(pair)

                        duplicate_count += 1

                        if matched["class"] != class_name:

                            cross_class.append(pair)

                            cross_count += 1

                    else:

                        matches = tree.search(
                            value, HASH_THRESHOLD
                        )

                        for matched_index, distance in matches:

                            representative = all_rows[
                                matched_index
                            ]

                            matched_hash = int(
                                representative["phash"],
                                16
                            )

                            for member in hash_members[
                                matched_hash
                            ]:

                                matched = all_rows[member]

                                pair = {
                                    "image": name,
                                    "class": class_name,
                                    "matched_image":
                                        matched["archive_path"],
                                    "matched_class":
                                        matched["class"],
                                    "distance": distance,
                                    "type": "perceptual"
                                }

                                near_duplicates.append(pair)

                                near_count += 1

                                if matched["class"] != class_name:

                                    cross_class.append(pair)

                                    cross_count += 1

                        row = {
                            "archive": filename,
                            "archive_path": name,
                            "class": class_name,
                            "image_number": image_number(name),
                            "sha256": sha,
                            "phash": f"{value:016x}",
                            "width": width,
                            "height": height,
                            "capture_date": date,
                            "camera": camera
                        }

                        index = len(all_rows)

                        tree.add(value, index)

                        hash_members.setdefault(
                            value, []
                        ).append(index)

                        seen_sha[sha] = index

                        all_rows.append(row)
                        class_rows.append(row)

                except Exception as e:

                    invalid.append({
                        "archive": filename,
                        "image": name,
                        "class": class_name,
                        "error": str(e)
                    })

                    invalid_count += 1

                if i % 500 == 0 or i == len(names):

                    print(
                        f"Processed {i}/{len(names)} | "
                        f"Unique: {len(class_rows)} | "
                        f"Exact duplicates: {duplicate_count} | "
                        f"Invalid: {invalid_count} | "
                        f"Cross-class matches: {cross_count}",
                        flush=True
                    )

            if not class_rows:
                raise RuntimeError(
                    f"No usable images: {class_name}"
                )

            short_name = prefix.rstrip("/")

            print("\nGenerating contact sheets...")

            sample = random.sample(
                class_rows,
                min(SAMPLE_COUNT, len(class_rows))
            )

            create_contact_sheet(
                archive,
                sample,
                f"{short_name}_random.jpg",
                f"Random sample: {class_name}"
            )

            start = max(
                0,
                len(class_rows) // 2
                - SAMPLE_COUNT // 2
            )

            create_contact_sheet(
                archive,
                class_rows[
                    start:start + SAMPLE_COUNT
                ],
                f"{short_name}_sequential.jpg",
                f"Sequential sample: {class_name}"
            )

        accounted = (
            len(class_rows)
            + duplicate_count
            + invalid_count
        )

        summaries[class_name] = {
            "total_photographs": len(names),
            "readable_unique_images": len(class_rows),
            "exact_duplicates": duplicate_count,
            "invalid_images": invalid_count,
            "near_duplicate_pairs": near_count,
            "cross_class_matches": cross_count,
            "images_with_capture_dates": sum(
                dates.values()
            ),
            "distinct_capture_dates": len(dates),
            "common_capture_dates": dates.most_common(10),
            "common_dimensions": dimensions.most_common(10),
            "camera_models": cameras.most_common(10),
            "accounting_passed": accounted == len(names)
        }

        print("\nCLASS SUMMARY")

        print(
            json.dumps(
                summaries[class_name],
                indent=2
            )
        )

        write_csv(
            OUTPUT / f"{short_name}_manifest.csv",
            class_rows,
            FIELDS
        )

    print("\nSaving combined reports...")

    pair_fields = [
        "image",
        "class",
        "matched_image",
        "matched_class",
        "distance",
        "type"
    ]

    write_csv(
        OUTPUT / "combined_manifest.csv",
        all_rows,
        FIELDS
    )

    write_csv(
        OUTPUT / "exact_duplicates.csv",
        exact_duplicates,
        pair_fields
    )

    write_csv(
        OUTPUT / "near_duplicates.csv",
        near_duplicates,
        pair_fields
    )

    write_csv(
        OUTPUT / "cross_class_matches.csv",
        cross_class,
        pair_fields
    )

    write_csv(
        OUTPUT / "invalid_images.csv",
        invalid,
        ["archive", "image", "class", "error"]
    )

    summary = {
        "healthy_unique_images": healthy_count,
        "disease_classes": summaries,
        "combined_unique_images": len(all_rows),
        "disease_exact_duplicates": len(exact_duplicates),
        "new_near_duplicate_pairs": len(near_duplicates),
        "cross_class_matches": len(cross_class),
        "disease_invalid_images": len(invalid),
        "phash_threshold": HASH_THRESHOLD,
        "random_seed": SEED
    }

    with (
        OUTPUT / "inspection_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)

    print("\n" + "=" * 65)
    print("FINAL INSPECTION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=2))

    print("\nOutput folder:", OUTPUT)

    print("\nNo original datasets modified.")
    print("No model checkpoints modified.")
    print("No photographs deleted.")

    print("\nINSPECTION COMPLETE")


if __name__ == "__main__":
    main()