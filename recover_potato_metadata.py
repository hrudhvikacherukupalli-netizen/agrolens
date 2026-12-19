import csv
import io
import json
import zipfile

from pathlib import Path
from collections import Counter

from PIL import Image

from inspect_potato_disease_datasets import (
    get_metadata
)


ROOT = Path(r"C:\AgroLens\AgroLens")

DOWNLOADS = Path.home() / "Downloads"

INPUT = (
    ROOT / "potato_disease_inspection"
    / "combined_manifest.csv"
)

OUTPUT = ROOT / "potato_metadata_v2"

HEALTHY_ZIP = DOWNLOADS / "healthy.zip"


def main():

    OUTPUT.mkdir(exist_ok=True)

    print("=" * 65)
    print("AGROLENS POTATO METADATA RECOVERY")
    print("=" * 65)

    with INPUT.open(
        encoding="utf-8", newline=""
    ) as f:

        reader = csv.DictReader(f)

        fields = list(reader.fieldnames)

        rows = list(reader)

    healthy_rows = [
        row for row in rows
        if row["class"] == "Potato___Healthy"
    ]

    print("Total unique images:", len(rows))

    print(
        "Healthy images requiring metadata:",
        len(healthy_rows)
    )

    recovered = 0
    missing = 0
    errors = []

    print("\nRecovering healthy EXIF metadata...\n")

    with zipfile.ZipFile(HEALTHY_ZIP) as archive:

        for i, row in enumerate(healthy_rows, 1):

            try:

                data = archive.read(
                    row["archive_path"]
                )

                with Image.open(
                    io.BytesIO(data)
                ) as img:

                    date, camera = get_metadata(img)

                row["capture_date"] = date
                row["camera"] = camera

                if date:
                    recovered += 1
                else:
                    missing += 1

            except Exception as e:

                errors.append({
                    "image": row["archive_path"],
                    "error": str(e)
                })

            if i % 500 == 0 or i == len(healthy_rows):

                print(
                    f"Processed {i}/{len(healthy_rows)} | "
                    f"Dates recovered: {recovered} | "
                    f"Missing: {missing} | "
                    f"Errors: {len(errors)}",
                    flush=True
                )

    manifest_path = (
        OUTPUT / "combined_manifest_with_metadata.csv"
    )

    with manifest_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    distribution = []

    summary = {
        "total_unique_images": len(rows),
        "healthy_dates_recovered": recovered,
        "healthy_dates_missing": missing,
        "metadata_errors": len(errors),
        "classes": {}
    }

    print("\n" + "=" * 65)
    print("COMPLETE CAPTURE DATE DISTRIBUTION")
    print("=" * 65)

    classes = sorted(
        set(row["class"] for row in rows)
    )

    for class_name in classes:

        class_rows = [
            row for row in rows
            if row["class"] == class_name
        ]

        dates = Counter(
            row["capture_date"][:10]
            or "Unavailable"
            for row in class_rows
        )

        cameras = Counter(
            row["camera"] or "Unavailable"
            for row in class_rows
        )

        print("\n" + class_name)

        print("Unique images:", len(class_rows))

        for date, count in dates.most_common():

            percentage = (
                count / len(class_rows) * 100
            )

            print(
                f"{date}: {count} "
                f"({percentage:.2f}%)"
            )

            distribution.append({
                "class": class_name,
                "capture_date": date,
                "image_count": count,
                "percentage": round(percentage, 2)
            })

        summary["classes"][class_name] = {
            "unique_images": len(class_rows),
            "distinct_capture_dates": len([
                date for date in dates
                if date != "Unavailable"
            ]),
            "missing_dates": dates.get(
                "Unavailable", 0
            ),
            "date_distribution": dict(dates),
            "camera_distribution": dict(cameras)
        }

    with (
        OUTPUT / "capture_date_distribution.csv"
    ).open("w", encoding="utf-8", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class",
                "capture_date",
                "image_count",
                "percentage"
            ]
        )

        writer.writeheader()
        writer.writerows(distribution)

    with (
        OUTPUT / "metadata_errors.csv"
    ).open("w", encoding="utf-8", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=["image", "error"]
        )

        writer.writeheader()
        writer.writerows(errors)

    with (
        OUTPUT / "metadata_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)

    accounted = (
        recovered + missing + len(errors)
    )

    print("\n" + "=" * 65)
    print("METADATA RECOVERY SUMMARY")
    print("=" * 65)

    print("Total unique images:", len(rows))
    print("Healthy images:", len(healthy_rows))
    print("Healthy dates recovered:", recovered)
    print("Healthy dates missing:", missing)
    print("Metadata errors:", len(errors))

    print(
        "Metadata accounting:",
        "PASSED"
        if accounted == len(healthy_rows)
        else "FAILED"
    )

    print("\nOutput folder:", OUTPUT)

    print("\nOriginal manifests preserved.")
    print("Original datasets preserved.")
    print("Model checkpoints untouched.")

    print("\nMETADATA RECOVERY COMPLETE")


if __name__ == "__main__":
    main()