import csv
import io
import json
import random
import hashlib
import zipfile
import re
from pathlib import Path
from collections import Counter

from PIL import Image, ImageOps, ImageDraw
import imagehash


ROOT = Path(r"C:\AgroLens\AgroLens")

ZIP_PATH = Path.home() / "Downloads" / "healthy.zip"

OUTPUT = ROOT / "potato_field_inspection"

SEED = 42
HASH_THRESHOLD = 6
SAMPLE_COUNT = 48

random.seed(SEED)


class BKTree:

    def __init__(self):
        self.root = None

    def add(self, value, index):

        if self.root is None:
            self.root = [value, index, {}]
            return

        node = self.root

        while True:

            distance = (value ^ node[0]).bit_count()

            if distance == 0:
                return

            children = node[2]

            if distance in children:
                node = children[distance]

            else:
                children[distance] = [
                    value, index, {}
                ]
                return

    def search(self, value, threshold):

        if self.root is None:
            return []

        matches = []
        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = (value ^ node[0]).bit_count()

            if distance <= threshold:
                matches.append(
                    (node[1], distance)
                )

            lower = distance - threshold
            upper = distance + threshold

            for edge, child in node[2].items():

                if lower <= edge <= upper:
                    stack.append(child)

        return matches


def image_number(name):

    match = re.search(
        r"(\d+)\.jpg$", name, re.IGNORECASE
    )

    return int(match.group(1)) if match else -1


def write_csv(path, rows, fields):

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def create_contact_sheet(
    archive, rows, filename, title
):

    columns = 6
    tile_width = 240
    tile_height = 210

    row_count = (
        len(rows) + columns - 1
    ) // columns

    sheet = Image.new(
        "RGB",
        (
            columns * tile_width,
            row_count * tile_height + 45
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    draw.text(
        (15, 15),
        title,
        fill="black"
    )

    for i, row in enumerate(rows):

        data = archive.read(row["archive_path"])

        with Image.open(io.BytesIO(data)) as img:

            img = ImageOps.exif_transpose(
                img
            ).convert("RGB")

            img.thumbnail((230, 180))

            x = (i % columns) * tile_width
            y = (i // columns) * tile_height + 45

            sheet.paste(
                img,
                (
                    x + (tile_width - img.width) // 2,
                    y
                )
            )

            draw.text(
                (x + 8, y + 185),
                Path(row["archive_path"]).name,
                fill="black"
            )

    sheet.save(
        OUTPUT / filename,
        quality=92
    )


def main():

    OUTPUT.mkdir(exist_ok=True)

    if not ZIP_PATH.is_file():
        raise FileNotFoundError(ZIP_PATH)

    print("=" * 65)
    print("AGROLENS POTATO FIELD DATASET INSPECTION")
    print("=" * 65)

    print("Archive:", ZIP_PATH)

    rows = []
    invalid = []
    duplicates = []
    near_duplicates = []

    seen_sha = {}
    tree = BKTree()

    dimensions = Counter()

    with zipfile.ZipFile(ZIP_PATH) as archive:

        names = [
            name for name in archive.namelist()
            if name.startswith("healthy/")
            and name.lower().endswith(".jpg")
        ]

        names.sort(key=image_number)

        print("Photographs:", len(names))
        print("\nInspecting images...\n")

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

                    img = ImageOps.exif_transpose(
                        img
                    ).convert("RGB")

                    img.load()

                    width, height = img.size

                    phash = int(
                        str(imagehash.phash(img)),
                        16
                    )

                dimensions[
                    f"{width}x{height}"
                ] += 1

                if sha in seen_sha:

                    duplicates.append({
                        "image": name,
                        "matched_image": seen_sha[sha]
                    })

                else:

                    matches = tree.search(
                        phash, HASH_THRESHOLD
                    )

                    for matched_index, distance in matches:

                        near_duplicates.append({
                            "image": name,
                            "matched_image": rows[
                                matched_index
                            ]["archive_path"],
                            "distance": distance
                        })

                    tree.add(phash, len(rows))

                    seen_sha[sha] = name

                    rows.append({
                        "archive_path": name,
                        "class": "Potato___Healthy",
                        "image_number": image_number(name),
                        "sha256": sha,
                        "phash": f"{phash:016x}",
                        "width": width,
                        "height": height
                    })

            except Exception as e:

                invalid.append({
                    "image": name,
                    "error": str(e)
                })

            if i % 250 == 0 or i == len(names):

                print(
                    f"Processed {i}/{len(names)} | "
                    f"Unique: {len(rows)} | "
                    f"Exact duplicates: {len(duplicates)} | "
                    f"Invalid: {len(invalid)}",
                    flush=True
                )

        if not rows:

            raise RuntimeError(
                "No readable unique images found."
            )

        print("\nGenerating random contact sheet...")

        sample = random.sample(
            rows,
            min(SAMPLE_COUNT, len(rows))
        )

        create_contact_sheet(
            archive,
            sample,
            "random_sample.jpg",
            "Random healthy Potato field photographs"
        )

        print("Generating sequential contact sheet...")

        start = max(
            0,
            len(rows) // 2 - SAMPLE_COUNT // 2
        )

        sequential = rows[
            start:start + SAMPLE_COUNT
        ]

        create_contact_sheet(
            archive,
            sequential,
            "sequential_sample.jpg",
            "Consecutive numbered photographs"
        )

    print("\nSaving inspection reports...")

    write_csv(
        OUTPUT / "image_manifest.csv",
        rows,
        [
            "archive_path",
            "class",
            "image_number",
            "sha256",
            "phash",
            "width",
            "height"
        ]
    )

    write_csv(
        OUTPUT / "exact_duplicates.csv",
        duplicates,
        ["image", "matched_image"]
    )

    write_csv(
        OUTPUT / "near_duplicates.csv",
        near_duplicates,
        ["image", "matched_image", "distance"]
    )

    write_csv(
        OUTPUT / "invalid_images.csv",
        invalid,
        ["image", "error"]
    )

    flagged = set()

    for pair in near_duplicates:

        flagged.add(pair["image"])
        flagged.add(pair["matched_image"])

    summary = {
        "archive": str(ZIP_PATH),
        "total_photographs": len(names),
        "readable_unique_images": len(rows),
        "exact_duplicates": len(duplicates),
        "invalid_images": len(invalid),
        "near_duplicate_pairs": len(near_duplicates),
        "near_duplicate_flagged_images": len(flagged),
        "phash_threshold": HASH_THRESHOLD,
        "random_seed": SEED,
        "common_dimensions": dimensions.most_common(10)
    }

    with (
        OUTPUT / "inspection_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)

    print("\n" + "=" * 65)
    print("INSPECTION SUMMARY")
    print("=" * 65)

    print("Total photographs:", len(names))
    print("Readable unique images:", len(rows))
    print("Exact duplicates:", len(duplicates))
    print("Invalid images:", len(invalid))
    print("Near-duplicate pairs:", len(near_duplicates))
    print("Near-duplicate flagged images:", len(flagged))

    print("\nMost common image dimensions:")

    for size, count in dimensions.most_common(5):

        print(size, ":", count)

    accounted = (
        len(rows)
        + len(duplicates)
        + len(invalid)
    )

    print(
        "\nImage accounting:",
        "PASSED" if accounted == len(names)
        else "FAILED"
    )

    print("\nOutput folder:", OUTPUT)

    print("Random contact sheet: random_sample.jpg")
    print("Sequential contact sheet: sequential_sample.jpg")

    print("\nNo original datasets modified.")
    print("No model checkpoints modified.")
    print("No photographs deleted.")
    print("INSPECTION COMPLETE")


if __name__ == "__main__":
    main()