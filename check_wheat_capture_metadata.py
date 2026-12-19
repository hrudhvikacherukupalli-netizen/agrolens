
from pathlib import Path
from collections import Counter
from datetime import datetime
import re

from PIL import Image

# ==========================================
# SETTINGS
# ==========================================

DATA_ROOT = Path("improvement_data")

CLASS_FOLDERS = [
    "Wheat___Brown_Rust",
    "Wheat___Yellow_Rust",
]

# Match capture dates in XMP metadata.
DATE_PATTERN = re.compile(
    r"(?:DateTimeOriginal|DateTimeDigitized|"
    r"CreateDate|DateCreated)"
    r"\s*(?:=|>)\s*[\"']?"
    r"(20\d{2}[-:]\d{2}[-:]\d{2})"
    r"[T ]"
    r"(\d{2}:\d{2}:\d{2})"
)

# ==========================================
# READ CAPTURE TIMESTAMPS
# ==========================================

total_images = 0
with_timestamp = Counter()
without_timestamp = Counter()
capture_dates = Counter()
capture_minutes = Counter()
errors = []

for class_name in CLASS_FOLDERS:

    folder = DATA_ROOT / class_name

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    for path in sorted(folder.glob("*.png")):

        total_images += 1

        try:
            with Image.open(path) as image:

                xmp = image.info.get("xmp", b"")

                if isinstance(xmp, bytes):
                    xmp = xmp.decode(
                        "utf-8",
                        errors="ignore"
                    )

                match = DATE_PATTERN.search(str(xmp))

                if match is None:
                    without_timestamp[class_name] += 1
                    continue

                date_text = match.group(1).replace(
                    ":", "-"
                )

                time_text = match.group(2)

                timestamp = datetime.strptime(
                    date_text + " " + time_text,
                    "%Y-%m-%d %H:%M:%S"
                )

                with_timestamp[class_name] += 1

                capture_dates[
                    (class_name, timestamp.date())
                ] += 1

                capture_minutes[
                    (
                        class_name,
                        timestamp.strftime(
                            "%Y-%m-%d %H:%M"
                        )
                    )
                ] += 1

        except Exception as error:
            errors.append((path.name, str(error)))

# ==========================================
# REPORT
# ==========================================

print("\n" + "=" * 65)
print("WHEAT RUST CAPTURE METADATA REPORT")
print("=" * 65)

print("Total images:", total_images)

print(
    "Images with capture timestamps:",
    sum(with_timestamp.values())
)

print(
    "Images without capture timestamps:",
    sum(without_timestamp.values())
)

for class_name in CLASS_FOLDERS:

    print("\nClass:", class_name)

    print(
        "  With timestamp:",
        with_timestamp[class_name]
    )

    print(
        "  Without timestamp:",
        without_timestamp[class_name]
    )

    unique_dates = sum(
        1
        for key in capture_dates
        if key[0] == class_name
    )

    print("  Distinct capture dates:", unique_dates)

print("\n" + "-" * 65)
print("LARGEST SAME-DATE GROUPS")
print("-" * 65)

for (class_name, date), count in (
    capture_dates.most_common(10)
):
    print(
        f"{class_name} | {date} | {count} images"
    )

print("\n" + "-" * 65)
print("LARGEST SAME-MINUTE GROUPS")
print("-" * 65)

for (class_name, minute), count in (
    capture_minutes.most_common(10)
):
    print(
        f"{class_name} | {minute} | {count} images"
    )

print("\nImages with metadata errors:", len(errors))

for filename, error in errors[:5]:
    print("  ", filename, error)

print("\nMetadata check complete.")
print("No image files or model weights were modified.")
