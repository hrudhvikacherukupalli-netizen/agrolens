
import csv
import json
import random
import hashlib
import zipfile
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, ImageOps, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "apple_tomato_v2_candidates"
MANIFEST = SOURCE / "candidate_manifest.csv"

OUTPUT = ROOT / "apple_tomato_v2_review"
ZIP_OUTPUT = ROOT / "apple_tomato_v2_review.zip"

SEED = 42
SAMPLES_PER_CLASS = 24

COLS = 6
CELL_WIDTH = 240
CELL_HEIGHT = 230
HEADER_HEIGHT = 65

rng = random.Random(SEED)


def get_font(size):
    try:
        return ImageFont.truetype(
            "C:/Windows/Fonts/arial.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


TITLE_FONT = get_font(25)
LABEL_FONT = get_font(16)
SMALL_FONT = get_font(13)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_candidates():
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    with MANIFEST.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("Candidate manifest is empty.")

    groups = defaultdict(list)
    errors = []
    seen = set()

    print("Checking candidate image integrity...")

    for index, row in enumerate(rows, 1):
        path = Path(row["absolute_path"])

        try:
            if not path.is_file():
                raise FileNotFoundError(path)

            if not path.resolve().is_relative_to(
                SOURCE.resolve()
            ):
                raise ValueError("Unexpected image location")

            actual_sha = sha256(path)

            if actual_sha != row["sha256"]:
                raise ValueError("SHA256 mismatch")

            if actual_sha in seen:
                raise ValueError("Duplicate saved image")

            with Image.open(path) as image:
                image.verify()

            seen.add(actual_sha)
            groups[row["class"]].append(row)

        except Exception as error:
            errors.append({
                "image": str(path),
                "error": str(error),
            })

        if index % 500 == 0:
            print(f"Checked {index}/{len(rows)}")

    if errors:
        for error in errors[:10]:
            print(error)

        raise RuntimeError(
            f"{len(errors)} integrity errors. "
            "Review stopped."
        )

    print("Candidate integrity: PASS")
    print("Total verified files:", len(rows))

    return groups


def select_samples(rows):
    by_split = defaultdict(list)

    for row in rows:
        by_split[row["original_split"]].append(row)

    for split_rows in by_split.values():
        rng.shuffle(split_rows)

    selected = []
    splits = sorted(by_split)

    while len(selected) < SAMPLES_PER_CLASS:
        added = False

        for split in splits:
            if by_split[split]:
                selected.append(
                    by_split[split].pop()
                )
                added = True

            if len(selected) >= SAMPLES_PER_CLASS:
                break

        if not added:
            break

    return selected


def create_sheet(class_name, rows, total):
    row_count = (len(rows) + COLS - 1) // COLS

    width = COLS * CELL_WIDTH
    height = HEADER_HEIGHT + row_count * CELL_HEIGHT

    canvas = Image.new(
        "RGB", (width, height), "#EDF2EC"
    )

    draw = ImageDraw.Draw(canvas)

    draw.rectangle(
        (0, 0, width, HEADER_HEIGHT),
        fill="#203B2B"
    )

    title = class_name.replace(
        "___", " - "
    ).replace("_", " ")

    draw.text(
        (15, 8),
        title,
        font=TITLE_FONT,
        fill="white"
    )

    draw.text(
        (15, 39),
        f"Review sample: {len(rows)} of {total} candidates",
        font=SMALL_FONT,
        fill="#D9E8D3"
    )

    review_rows = []

    for index, row in enumerate(rows):
        col = index % COLS
        grid_row = index // COLS

        x = col * CELL_WIDTH
        y = HEADER_HEIGHT + grid_row * CELL_HEIGHT

        draw.rectangle(
            (
                x + 4,
                y + 4,
                x + CELL_WIDTH - 4,
                y + CELL_HEIGHT - 4
            ),
            fill="white",
            outline="#C8D4C5"
        )

        path = Path(row["absolute_path"])

        with Image.open(path) as image:
            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            image.thumbnail(
                (CELL_WIDTH - 18, 180),
                Image.Resampling.LANCZOS
            )

            image_x = x + (
                CELL_WIDTH - image.width
            ) // 2

            image_y = y + 8 + (
                180 - image.height
            ) // 2

            canvas.paste(
                image, (image_x, image_y)
            )

        sample_id = f"{class_name}_{index + 1:02d}"

        draw.text(
            (x + 10, y + 190),
            f"Sample {index + 1:02d}",
            font=LABEL_FONT,
            fill="#203B2B"
        )

        draw.text(
            (x + 10, y + 210),
            f"Source split: {row['original_split']}",
            font=SMALL_FONT,
            fill="#526452"
        )

        review_rows.append({
            "sample_id": sample_id,
            "class": class_name,
            "sample_number": index + 1,
            "source": row["source"],
            "original_split": row["original_split"],
            "archive_path": row["archive_path"],
            "absolute_path": row["absolute_path"],
            "sha256": row["sha256"],
            "review_status": "PENDING",
            "review_notes": "",
        })

    sheet_path = OUTPUT / f"{class_name}.jpg"

    canvas.save(
        sheet_path,
        format="JPEG",
        quality=92
    )

    return review_rows


def main():
    print("=" * 70)
    print("AGROLENS APPLE + TOMATO VISUAL REVIEW")
    print("=" * 70)

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    if ZIP_OUTPUT.exists():
        raise FileExistsError(ZIP_OUTPUT)

    groups = load_candidates()

    OUTPUT.mkdir(parents=True)

    review_manifest = []
    summary = {}

    for class_name, rows in sorted(groups.items()):
        samples = select_samples(rows)

        review_manifest.extend(
            create_sheet(
                class_name,
                samples,
                len(rows)
            )
        )

        split_counts = Counter(
            row["original_split"]
            for row in rows
        )

        status_counts = Counter(
            row["review_status"]
            for row in rows
        )

        summary[class_name] = {
            "total_candidates": len(rows),
            "review_samples": len(samples),
            "source_splits": dict(split_counts),
            "review_statuses": dict(status_counts),
            "approved_for_training": 0,
        }

        print(
            f"{class_name:45s} "
            f"{len(samples):3d}/{len(rows):3d} "
            "sampled"
        )

    with (OUTPUT / "review_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                review_manifest[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(review_manifest)

    report = {
        "total_candidates": sum(
            len(rows) for rows in groups.values()
        ),
        "total_review_samples": len(review_manifest),
        "total_contact_sheets": len(groups),
        "sampling_seed": SEED,
        "class_summary": summary,
        "approved_for_training": 0,
        "candidate_integrity": "PASS",
        "training_performed": False,
        "checkpoints_modified": False,
        "application_modified": False,
    }

    with (OUTPUT / "review_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    with zipfile.ZipFile(
        ZIP_OUTPUT,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for path in sorted(OUTPUT.iterdir()):
            if path.is_file():
                archive.write(
                    path,
                    arcname=path.name
                )

    print("\n" + "=" * 70)
    print("VISUAL REVIEW PACKAGE COMPLETE")
    print("=" * 70)

    print("Candidate integrity: PASS")
    print("Total candidates:", report["total_candidates"])
    print("Review samples:", len(review_manifest))
    print("Contact sheets:", len(groups))
    print("Approved for training: 0")
    print("ZIP file:", ZIP_OUTPUT)

    print(
        "ZIP size MB:",
        round(
            ZIP_OUTPUT.stat().st_size / 1024**2,
            2
        )
    )

    print("No training performed.")
    print("No checkpoint modified.")
    print("No application modified.")


if __name__ == "__main__":
    main()
