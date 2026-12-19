
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter

from PIL import Image, ImageOps, ImageDraw, ImageFont
import imagehash


# CONFIGURATION

ROOT = Path(r"C:\AgroLens\AgroLens")

DATASET = ROOT / "final_dataset_v1"

EXCLUDED = (
    ROOT / "final_splits_v1"
    / "excluded_images.csv"
)

OUTPUT = ROOT / "recovery_candidate_inspection"

TARGETS = {
    "Apple___Cedar_Apple_Rust": ("ACR", 79),
    "Tomato___Yellow_Leaf_Curl_Virus": ("TYC", 67)
}

IMAGES_PER_SHEET = 20
COLUMNS = 5
CELL_WIDTH = 280
CELL_HEIGHT = 260


# CSV HELPER

def write_csv(path, rows, fields):

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# SELECT CANDIDATES

def select_candidates():

    with EXCLUDED.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    candidates = [
        row for row in rows
        if row["source"] == "plantdoc"
        and row["split"] == "train"
        and row["class"] in TARGETS
        and row["reason"] ==
        "ambiguous_plantdoc_label"
    ]

    counts = Counter(
        row["class"] for row in candidates
    )

    for name, (_, expected) in TARGETS.items():

        print(f"{name}: {counts[name]}")

        if counts[name] != expected:

            raise ValueError(
                f"Unexpected count for {name}"
            )

    if len(candidates) != 146:

        raise ValueError(
            "Expected exactly 146 candidates"
        )

    return candidates


# VERIFY CANDIDATE INTEGRITY

def inspect_candidates(candidates):

    verified = []
    invalid = []

    counters = Counter()
    seen_hashes = set()

    for row in candidates:

        name = row["class"]

        counters[name] += 1

        prefix = TARGETS[name][0]

        candidate_id = (
            f"{prefix}-{counters[name]:03d}"
        )

        path = (
            DATASET / row["local_path"]
        ).resolve()

        try:

            if not path.is_relative_to(
                DATASET.resolve()
            ):

                raise ValueError(
                    "Unexpected image location"
                )

            if not path.is_file():

                raise FileNotFoundError(path)

            sha256 = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if sha256 != row["sha256"]:

                raise ValueError(
                    "SHA-256 mismatch"
                )

            if sha256 in seen_hashes:

                raise ValueError(
                    "Repeated exact image hash"
                )

            with Image.open(path) as image:

                image.verify()

            with Image.open(path) as image:

                image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

                image.load()

                width, height = image.size

                phash = str(
                    imagehash.phash(image)
                )

            seen_hashes.add(sha256)

            verified.append({
                "candidate_id": candidate_id,
                "class": name,
                "source": row["source"],
                "original_split": row["split"],
                "original_filename":
                    Path(row["archive_path"]).name,
                "archive_path": row["archive_path"],
                "absolute_path": str(path),
                "sha256": sha256,
                "phash": phash,
                "width": width,
                "height": height,
                "original_exclusion_reason":
                    row["reason"],
                "review_status": "PENDING",
                "source_label_verified": "NO",
                "source_url": "",
                "review_notes": ""
            })

        except Exception as error:

            invalid.append({
                "candidate_id": candidate_id,
                "class": name,
                "image": str(path),
                "error": str(error)
            })

    return verified, invalid


# CONTACT SHEET GENERATION

def get_font(size):

    try:

        return ImageFont.truetype(
            "arial.ttf", size
        )

    except OSError:

        return ImageFont.load_default()


def create_contact_sheets(rows):

    title_font = get_font(24)
    label_font = get_font(20)
    small_font = get_font(13)

    total_sheets = 0

    for name, (prefix, _) in TARGETS.items():

        selected = [
            row for row in rows
            if row["class"] == name
        ]

        for start in range(
            0, len(selected), IMAGES_PER_SHEET
        ):

            batch = selected[
                start:start + IMAGES_PER_SHEET
            ]

            number = start // IMAGES_PER_SHEET + 1

            grid_rows = (
                len(batch) + COLUMNS - 1
            ) // COLUMNS

            sheet = Image.new(
                "RGB",
                (
                    COLUMNS * CELL_WIDTH,
                    70 + grid_rows * CELL_HEIGHT
                ),
                "#eeeeee"
            )

            draw = ImageDraw.Draw(sheet)

            draw.text(
                (15, 10),
                name.replace("___", " - "),
                fill="#111111",
                font=title_font
            )

            draw.text(
                (15, 42),
                f"Sheet {number} | "
                "Unverified training candidates",
                fill="#444444",
                font=small_font
            )

            for i, row in enumerate(batch):

                x = (i % COLUMNS) * CELL_WIDTH

                y = 70 + (
                    i // COLUMNS
                ) * CELL_HEIGHT

                draw.rectangle(
                    (
                        x + 3,
                        y + 3,
                        x + CELL_WIDTH - 3,
                        y + CELL_HEIGHT - 3
                    ),
                    fill="white",
                    outline="#cccccc"
                )

                with Image.open(
                    row["absolute_path"]
                ) as source:

                    image = ImageOps.exif_transpose(
                        source
                    ).convert("RGB")

                    image.thumbnail(
                        (260, 195),
                        Image.Resampling.LANCZOS
                    )

                    image_x = x + (
                        CELL_WIDTH - image.width
                    ) // 2

                    image_y = y + 8 + (
                        195 - image.height
                    ) // 2

                    sheet.paste(
                        image, (image_x, image_y)
                    )

                draw.text(
                    (x + 10, y + 207),
                    row["candidate_id"],
                    fill="#111111",
                    font=label_font
                )

                filename = row["original_filename"]

                if len(filename) > 35:

                    filename = filename[:32] + "..."

                draw.text(
                    (x + 10, y + 234),
                    filename,
                    fill="#444444",
                    font=small_font
                )

            destination = (
                OUTPUT /
                f"{prefix}_sheet_{number:02d}.jpg"
            )

            sheet.save(destination, quality=95)

            total_sheets += 1

            print(f"Created: {destination.name}")

    return total_sheets


# MAIN

def main():

    print("=" * 75)
    print("AGROLENS RECOVERY CANDIDATE INSPECTION")
    print("=" * 75)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    print("\nSELECTING TRAINING CANDIDATES")

    candidates = select_candidates()

    print("\nVERIFYING IMAGE INTEGRITY")

    verified, invalid = inspect_candidates(
        candidates
    )

    OUTPUT.mkdir(parents=True)

    fields = [
        "candidate_id",
        "class",
        "source",
        "original_split",
        "original_filename",
        "archive_path",
        "absolute_path",
        "sha256",
        "phash",
        "width",
        "height",
        "original_exclusion_reason",
        "review_status",
        "source_label_verified",
        "source_url",
        "review_notes"
    ]

    write_csv(
        OUTPUT / "candidate_manifest.csv",
        verified,
        fields
    )

    write_csv(
        OUTPUT / "invalid_candidates.csv",
        invalid,
        [
            "candidate_id",
            "class",
            "image",
            "error"
        ]
    )

    print("\nGENERATING CONTACT SHEETS")

    total_sheets = create_contact_sheets(
        verified
    )

    counts = Counter(
        row["class"] for row in verified
    )

    summary = {
        "selected_candidates": len(candidates),
        "integrity_verified_candidates":
            len(verified),
        "invalid_candidates": len(invalid),
        "contact_sheets": total_sheets,
        "verified_class_counts": dict(counts),
        "approved_for_training": 0,
        "source_labels_verified": 0,
        "review_status": "PENDING",
        "excluded_test_images_restored": 0,
        "conflicting_label_images_restored": 0,
        "limitations": [
            "Image integrity does not verify disease identity.",
            "Original PlantDoc labels are ambiguous.",
            "Visual review alone cannot confirm pathogen identity.",
            "Source-label and evaluation-overlap verification "
            "are required before training."
        ]
    }

    with (
        OUTPUT / "inspection_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print("RECOVERY CANDIDATE INSPECTION COMPLETE")
    print("=" * 75)

    print("Selected candidates:", len(candidates))
    print("Integrity verified:", len(verified))
    print("Invalid candidates:", len(invalid))
    print("Contact sheets:", total_sheets)
    print("Approved for training: 0")

    print("\nVERIFIED CLASS COUNTS")

    for name in TARGETS:

        print(f"{name}: {counts[name]}")

    print("\nReports saved to:", OUTPUT)

    print("All candidates remain excluded from training.")
    print("No original photographs modified.")
    print("No test photographs restored.")
    print("No training splits modified.")
    print("No checkpoints modified.")


if __name__ == "__main__":

    main()
