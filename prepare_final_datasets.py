from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from collections import Counter
from PIL import Image
import hashlib
import csv
import io

ROOT = Path(r"C:\AgroLens\AgroLens")
DOWNLOADS = Path.home() / "Downloads"

PV_ZIP = DOWNLOADS / "archive.zip"
PD_ZIP = DOWNLOADS / "PlantDoc-Dataset-master.zip"

OUTPUT = ROOT / "final_dataset_v1"

PV_MAP = {
    "Apple___Apple_scab": "Apple___Apple_Scab",
    "Apple___Black_rot": "Apple___Black_Rot",
    "Apple___Cedar_apple_rust": "Apple___Cedar_Apple_Rust",
    "Apple___healthy": "Apple___Healthy",

    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":
        "Corn___Gray_Leaf_Spot",
    "Corn_(maize)___Common_rust_":
        "Corn___Common_Rust",
    "Corn_(maize)___Northern_Leaf_Blight":
        "Corn___Northern_Leaf_Blight",
    "Corn_(maize)___healthy":
        "Corn___Healthy",

    "Potato___Early_blight": "Potato___Early_Blight",
    "Potato___Late_blight": "Potato___Late_Blight",
    "Potato___healthy": "Potato___Healthy",

    "Tomato___Bacterial_spot": "Tomato___Bacterial_Spot",
    "Tomato___Early_blight": "Tomato___Early_Blight",
    "Tomato___Late_blight": "Tomato___Late_Blight",
    "Tomato___Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot":
        "Tomato___Septoria_Leaf_Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite":
        "Tomato___Spider_Mites",
    "Tomato___Target_Spot": "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":
        "Tomato___Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus":
        "Tomato___Mosaic_Virus",
    "Tomato___healthy": "Tomato___Healthy",
}

PD_MAP = {
    "Apple Scab Leaf": "Apple___Apple_Scab",
    "Apple leaf": "Apple___Healthy",
    "Apple rust leaf": "Apple___Cedar_Apple_Rust",

    "Corn Gray leaf spot": "Corn___Gray_Leaf_Spot",
    "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn___Common_Rust",

    "Potato leaf early blight": "Potato___Early_Blight",
    "Potato leaf late blight": "Potato___Late_Blight",

    "Tomato Early blight leaf": "Tomato___Early_Blight",
    "Tomato Septoria leaf spot":
        "Tomato___Septoria_Leaf_Spot",
    "Tomato leaf": "Tomato___Healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_Spot",
    "Tomato leaf late blight": "Tomato___Late_Blight",
    "Tomato leaf mosaic virus": "Tomato___Mosaic_Virus",
    "Tomato leaf yellow virus":
        "Tomato___Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf":
        "Tomato___Spider_Mites",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

seen_hashes = {}
manifest = []
duplicates = []
invalid = []
counts = Counter()


def process_image(z, name, source, split, label):
    try:
        data = z.read(name)

        with Image.open(io.BytesIO(data)) as img:
            img.verify()

        with Image.open(io.BytesIO(data)) as img:
            img.load()
            width, height = img.size

        digest = hashlib.sha256(data).hexdigest()

        if digest in seen_hashes:
            duplicates.append({
                "source": source,
                "split": split,
                "class": label,
                "archive_path": name,
                "duplicate_of": seen_hashes[digest]
            })
            return

        extension = PurePosixPath(name).suffix.lower()

        destination = (
            OUTPUT / source / split / label
            / f"{digest}{extension}"
        )

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        destination.write_bytes(data)

        relative_path = str(
            destination.relative_to(OUTPUT)
        )

        seen_hashes[digest] = relative_path

        manifest.append({
            "source": source,
            "split": split,
            "class": label,
            "archive_path": name,
            "local_path": relative_path,
            "sha256": digest,
            "width": width,
            "height": height
        })

        counts[(source, split, label)] += 1

        if len(manifest) % 1000 == 0:
            print(
                f"Processed {len(manifest):,} images...",
                flush=True
            )

    except Exception as error:
        invalid.append({
            "source": source,
            "archive_path": name,
            "error": str(error)
        })


def extract_plantdoc(split):
    print(f"\nProcessing PlantDoc {split}...")

    with ZipFile(PD_ZIP) as z:
        for name in z.namelist():
            p = PurePosixPath(name)

            if p.suffix.lower() not in EXTENSIONS:
                continue

            if len(p.parts) != 4:
                continue

            if p.parts[1] != split:
                continue

            folder = p.parts[2]

            if folder not in PD_MAP:
                continue

            process_image(
                z,
                name,
                "plantdoc",
                split,
                PD_MAP[folder]
            )


def extract_plantvillage():
    print("\nProcessing PlantVillage color images...")

    with ZipFile(PV_ZIP) as z:
        for name in z.namelist():
            p = PurePosixPath(name)

            if p.suffix.lower() not in EXTENSIONS:
                continue

            if len(p.parts) != 4:
                continue

            if p.parts[1] != "color":
                continue

            folder = p.parts[2]

            if folder not in PV_MAP:
                continue

            process_image(
                z,
                name,
                "plantvillage",
                "raw",
                PV_MAP[folder]
            )


def write_csv(filename, rows, fields):
    with open(
        OUTPUT / filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 60)
    print("AGROLENS FINAL DATASET PREPARATION")
    print("=" * 60)

    for archive in [PV_ZIP, PD_ZIP]:
        if not archive.exists():
            raise FileNotFoundError(archive)

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output folder already exists: {OUTPUT}\n"
            "Stopping to avoid overwriting existing data."
        )

    OUTPUT.mkdir(parents=True)

    # Process test images first so exact copies
    # cannot enter the training dataset.
    extract_plantdoc("test")
    extract_plantdoc("train")
    extract_plantvillage()

    write_csv(
        "dataset_manifest.csv",
        manifest,
        [
            "source", "split", "class",
            "archive_path", "local_path",
            "sha256", "width", "height"
        ]
    )

    write_csv(
        "duplicates.csv",
        duplicates,
        [
            "source", "split", "class",
            "archive_path", "duplicate_of"
        ]
    )

    write_csv(
        "invalid_images.csv",
        invalid,
        ["source", "archive_path", "error"]
    )

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    for (source, split, label), count in sorted(
        counts.items()
    ):
        print(
            f"{source:14} {split:6} "
            f"{label:45} {count:5}"
        )

    print("\n" + "=" * 60)
    print("Total usable images:", len(manifest))
    print("Exact duplicates skipped:", len(duplicates))
    print("Invalid images skipped:", len(invalid))
    print("Classification classes:",
          len({row["class"] for row in manifest}))
    print("Output folder:", OUTPUT)
    print("=" * 60)
    print("DATASET PREPARATION COMPLETE")


if __name__ == "__main__":
    main()