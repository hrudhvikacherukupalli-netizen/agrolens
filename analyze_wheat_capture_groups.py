
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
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

# A gap greater than 30 minutes starts
# a new potential capture session.
SESSION_GAP_MINUTES = 30

DATE_PATTERN = re.compile(
    r"(?:DateTimeOriginal|DateTimeDigitized|"
    r"CreateDate|DateCreated)"
    r"\s*(?:=|>)\s*[\"']?"
    r"(20\d{2}[-:]\d{2}[-:]\d{2})"
    r"[T ]"
    r"(\d{2}:\d{2}:\d{2})"
)

# ==========================================
# READ IMAGE TIMESTAMPS
# ==========================================

records = []

for class_name in CLASS_FOLDERS:

    folder = DATA_ROOT / class_name

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    for path in sorted(folder.glob("*.png")):

        with Image.open(path) as image:
            xmp = image.info.get("xmp", b"")

        if isinstance(xmp, bytes):
            xmp = xmp.decode(
                "utf-8",
                errors="ignore"
            )

        match = DATE_PATTERN.search(str(xmp))

        if match is None:
            raise RuntimeError(
                f"Missing timestamp: {path.name}"
            )

        date_text = match.group(1).replace(
            ":", "-"
        )

        timestamp = datetime.strptime(
            date_text + " " + match.group(2),
            "%Y-%m-%d %H:%M:%S"
        )

        records.append({
            "class": class_name,
            "filename": path.name,
            "timestamp": timestamp,
        })

# ==========================================
# SUMMARIZE CAPTURE DATES
# ==========================================

date_groups = defaultdict(list)

for record in records:
    date_groups[
        record["timestamp"].date()
    ].append(record)

print("\n" + "=" * 65)
print("WHEAT RUST CAPTURE GROUP ANALYSIS")
print("=" * 65)

print("Total images:", len(records))
print("Distinct capture dates:", len(date_groups))

print("\nCAPTURE DATES BY CLASS")
print("-" * 65)

for date in sorted(date_groups):

    group = date_groups[date]

    counts = Counter(
        item["class"] for item in group
    )

    print(
        f"{date} | "
        f"Brown Rust: {counts['Wheat___Brown_Rust']:3d} | "
        f"Yellow Rust: {counts['Wheat___Yellow_Rust']:3d}"
    )

shared_dates = [
    date
    for date, group in date_groups.items()
    if len({item["class"] for item in group}) > 1
]

print("\nDates shared by both classes:", len(shared_dates))

# ==========================================
# BUILD POTENTIAL CAPTURE SESSIONS
# ==========================================

sessions = []

for date in sorted(date_groups):

    group = sorted(
        date_groups[date],
        key=lambda item: item["timestamp"]
    )

    current_session = []

    for record in group:

        if current_session:

            gap = (
                record["timestamp"]
                - current_session[-1]["timestamp"]
            )

            if gap > timedelta(
                minutes=SESSION_GAP_MINUTES
            ):
                sessions.append(current_session)
                current_session = []

        current_session.append(record)

    if current_session:
        sessions.append(current_session)

print("\n" + "-" * 65)
print("POTENTIAL CAPTURE SESSIONS")
print("-" * 65)

print(
    "Session gap threshold:",
    SESSION_GAP_MINUTES,
    "minutes"
)

print("Potential sessions:", len(sessions))

session_sizes = Counter(
    len(session) for session in sessions
)

print("Session size distribution:")

for size, count in sorted(session_sizes.items()):
    print(f"  {size} images: {count} sessions")

print("\nLARGEST POTENTIAL SESSIONS")
print("-" * 65)

for session in sorted(
    sessions,
    key=len,
    reverse=True
)[:15]:

    start = session[0]["timestamp"]
    end = session[-1]["timestamp"]

    counts = Counter(
        item["class"] for item in session
    )

    print(
        f"{start:%Y-%m-%d %H:%M} "
        f"to {end:%H:%M} | "
        f"{len(session):3d} images | "
        f"Brown: {counts['Wheat___Brown_Rust']:3d} | "
        f"Yellow: {counts['Wheat___Yellow_Rust']:3d}"
    )

print("\n" + "-" * 65)
print("SESSION SUMMARY BY CLASS")
print("-" * 65)

for class_name in CLASS_FOLDERS:

    class_sessions = [
        session
        for session in sessions
        if any(
            item["class"] == class_name
            for item in session
        )
    ]

    print(
        class_name,
        ":",
        len(class_sessions),
        "potential sessions"
    )

print("\nAnalysis complete.")
print("No images or model files were modified.")
