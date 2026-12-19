
import csv
import io
import json
import random
import hashlib
import zipfile
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, ImageOps
import imagehash


ROOT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"

APPLE_ZIP = DOWNLOADS / "plant-pathology-2021-fgvc8.zip"
TOMATO_ZIP = DOWNLOADS / "Tomato-Disease.zip"

OUTPUT = ROOT / "apple_tomato_v2_candidates"

SEED = 42
APPLE_LIMIT = 600
HASH_THRESHOLD = 6

random.seed(SEED)

APPLE_MAP = {
    "healthy": "Apple___Healthy",
    "scab": "Apple___Apple_Scab",
    "frog_eye_leaf_spot": "Apple___Black_Rot",
    "rust": "Apple___Cedar_Apple_Rust",
}

TOMATO_MAP = {
    "0": "Tomato___Early_Blight",
    "1": "Tomato___Healthy",
    "2": "Tomato___Late_Blight",
    "4": "Tomato___Leaf_Mold",
    "5": "Tomato___Mosaic_Virus",
    "6": "Tomato___Septoria_Leaf_Spot",
    "7": "Tomato___Spider_Mites",
    "8": "Tomato___Yellow_Leaf_Curl_Virus",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".jfif"
}

records = []
rejected = []
reference_sha = set()
reference_hashes = set()
accepted_sha = set()
accepted_hashes = set()
accepted_groups = set()
reference_errors = []


class BKTree:
    def __init__(self):
        self.root = None

    def add(self, value):
        if self.root is None:
            self.root = [value, {}]
            return

        node = self.root

        while True:
            distance = (node[0] ^ value).bit_count()

            if distance == 0:
                return

            if distance in node[1]:
                node = node[1][distance]
            else:
                node[1][distance] = [value, {}]
                return

    def near(self, value, threshold):
        if self.root is None:
            return False

        stack = [self.root]

        while stack:
            node = stack.pop()
            distance = (node[0] ^ value).bit_count()

            if distance <= threshold:
                return True

            low = distance - threshold
            high = distance + threshold

            for edge, child in node[1].items():
                if low <= edge <= high:
                    stack.append(child)

        return False


reference_tree = BKTree()
candidate_tree = BKTree()


def hashes(data):
    sha = hashlib.sha256(data).hexdigest()

    with Image.open(io.BytesIO(data)) as im:
        im.verify()

    with Image.open(io.BytesIO(data)) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        image.load()

    phash = int(str(imagehash.phash(image)), 16)

    return sha, phash, image


def add_reference(sha, phash):
    if sha:
        reference_sha.add(sha.lower())

    if phash not in reference_hashes:
        reference_hashes.add(phash)
        reference_tree.add(phash)


def load_reference_manifest(path):
    if not path.exists():
        reference_errors.append(
            f"Missing reference manifest: {path}"
        )
        return

    count = 0

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:

        for row in csv.DictReader(file):
            try:
                sha = row["sha256"]
                phash = int(row["phash"], 16)

                if len(sha) != 64:
                    raise ValueError("Invalid SHA256")

                add_reference(sha, phash)
                count += 1

            except Exception as error:
                reference_errors.append(
                    f"{path}: {error}"
                )

    print(f"Reference manifest: {path.name}: {count}")


def scan_reference_folder(folder):
    if not folder.exists():
        reference_errors.append(
            f"Missing reference folder: {folder}"
        )
        return

    count = 0

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            sha, phash, _ = hashes(path.read_bytes())
            add_reference(sha, phash)
            count += 1

            if count % 1000 == 0:
                print(
                    f"  {folder.name}: "
                    f"{count} images checked"
                )

        except Exception as error:
            reference_errors.append(
                f"{path}: {error}"
            )

    print(f"Reference folder: {folder.name}: {count}")


def reject(source, name, reason):
    rejected.append({
        "source": source,
        "archive_path": name,
        "reason": reason,
    })


def stage_image(
    archive,
    name,
    class_name,
    source,
    original_split,
    group_id,
    review_status
):
    try:
        data = archive.read(name)
        sha, phash, image = hashes(data)

        if min(image.size) < 100:
            reject(source, name, "image_too_small")
            return False

        if sha in reference_sha:
            reject(source, name, "existing_exact_duplicate")
            return False

        if reference_tree.near(phash, HASH_THRESHOLD):
            reject(source, name, "existing_near_duplicate")
            return False

        if sha in accepted_sha:
            reject(source, name, "candidate_exact_duplicate")
            return False

        if candidate_tree.near(phash, HASH_THRESHOLD):
            reject(source, name, "candidate_near_duplicate")
            return False

        if group_id in accepted_groups:
            reject(source, name, "repeated_source_group")
            return False

        folder = OUTPUT / "images" / class_name
        folder.mkdir(parents=True, exist_ok=True)

        destination = folder / f"{sha}.jpg"

        image.thumbnail(
            (768, 768),
            Image.Resampling.LANCZOS
        )

        image.save(
            destination,
            format="JPEG",
            quality=95
        )

        saved_sha = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        records.append({
            "source": source,
            "class": class_name,
            "archive_path": name,
            "absolute_path": str(destination),
            "original_split": original_split,
            "group_id": group_id,
            "original_sha256": sha,
            "sha256": saved_sha,
            "phash": f"{phash:016x}",
            "review_status": review_status,
            "approved_for_training": "NO",
        })

        accepted_sha.add(sha)
        accepted_hashes.add(phash)
        candidate_tree.add(phash)
        accepted_groups.add(group_id)

        return True

    except Exception as error:
        reject(
            source,
            name,
            f"invalid_image: {error}"
        )
        return False


def prepare_apple():
    print("\n" + "=" * 70)
    print("PREPARING APPLE CANDIDATES")
    print("=" * 70)

    with zipfile.ZipFile(APPLE_ZIP) as archive:

        rows = list(csv.DictReader(
            io.StringIO(
                archive.read("train.csv").decode("utf-8-sig")
            )
        ))

        groups = defaultdict(list)

        for row in rows:
            label = row["labels"].strip()

            if label not in APPLE_MAP:
                reject(
                    "apple_2021",
                    row["image"],
                    "unsupported_or_multiple_labels"
                )
                continue

            groups[label].append(row["image"])

        for label, filenames in sorted(groups.items()):
            random.shuffle(filenames)

            accepted = 0
            class_name = APPLE_MAP[label]

            status = (
                "RUST_SPECIES_REVIEW"
                if label == "rust"
                else "VISUAL_REVIEW_PENDING"
            )

            for filename in filenames:

                if accepted >= APPLE_LIMIT:
                    break

                success = stage_image(
                    archive=archive,
                    name=f"train_images/{filename}",
                    class_name=class_name,
                    source="apple_2021",
                    original_split="train",
                    group_id=f"apple_{filename}",
                    review_status=status
                )

                if success:
                    accepted += 1

                    if accepted % 100 == 0:
                        print(
                            f"{class_name}: "
                            f"{accepted}/{APPLE_LIMIT}"
                        )

            print(f"{class_name}: staged {accepted}")


def prepare_tomato():
    print("\n" + "=" * 70)
    print("PREPARING TOMATO CANDIDATES")
    print("=" * 70)

    with zipfile.ZipFile(TOMATO_ZIP) as archive:

        names = set(archive.namelist())

        annotations = sorted(
            name for name in names
            if name.endswith(".txt")
            and "/labels/" in name
        )

        # Prioritize held-out source splits when removing
        # repeated source filenames.
        priority = {
            "test": 0,
            "valid": 1,
            "val": 1,
            "train": 2,
        }

        annotations.sort(
            key=lambda name: priority.get(
                name.split("/")[1], 3
            )
        )

        for index, name in enumerate(annotations, 1):

            try:
                lines = [
                    line.split()
                    for line in archive.read(name)
                    .decode("utf-8").splitlines()
                    if line.strip()
                ]

                if not lines:
                    reject("tomato_2025", name, "empty_label")
                    continue

                if any(len(line) != 5 for line in lines):
                    reject(
                        "tomato_2025", name,
                        "invalid_annotation_format"
                    )
                    continue

                valid_boxes = True

                for line in lines:
                    x, y, w, h = map(float, line[1:])

                    if not (
                        0 <= x <= 1
                        and 0 <= y <= 1
                        and 0 < w <= 1
                        and 0 < h <= 1
                    ):
                        valid_boxes = False
                        break

                if not valid_boxes:
                    reject(
                        "tomato_2025", name,
                        "invalid_bounding_box"
                    )
                    continue

                ids = {line[0] for line in lines}

                if len(ids) != 1:
                    reject(
                        "tomato_2025", name,
                        "multiple_disease_labels"
                    )
                    continue

                class_id = next(iter(ids))

                if class_id not in TOMATO_MAP:
                    reject(
                        "tomato_2025", name,
                        "unsupported_class"
                    )
                    continue

                image_name = (
                    name.replace("/labels/", "/images/")
                    .rsplit(".", 1)[0] + ".jpg"
                )

                if image_name not in names:
                    reject(
                        "tomato_2025", name,
                        "missing_image"
                    )
                    continue

                original_name = (
                    Path(image_name).name
                    .split(".rf.")[0]
                    .lower()
                )

                suspicious_terms = [
                    "tomato-sauce",
                    "tomato_sauce",
                    "recipe",
                    "ketchup",
                ]

                if any(
                    term in original_name
                    for term in suspicious_terms
                ):
                    reject(
                        "tomato_2025", name,
                        "potential_non_leaf_image"
                    )
                    continue

                if class_id == "8" and "tmv" in original_name:
                    reject(
                        "tomato_2025", name,
                        "possible_virus_label_conflict"
                    )
                    continue

                if class_id == "6" and (
                    "early-blight" in original_name
                    or "early_blight" in original_name
                ):
                    reject(
                        "tomato_2025", name,
                        "possible_disease_label_conflict"
                    )
                    continue

                stage_image(
                    archive=archive,
                    name=image_name,
                    class_name=TOMATO_MAP[class_id],
                    source="tomato_2025",
                    original_split=name.split("/")[1],
                    group_id=f"tomato_{original_name}",
                    review_status="CLASS_MAPPING_REVIEW"
                )

                if index % 200 == 0:
                    print(
                        f"Tomato annotations checked: "
                        f"{index}/{len(annotations)}"
                    )

            except Exception as error:
                reject(
                    "tomato_2025",
                    name,
                    f"annotation_error: {error}"
                )


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 70)
    print("AGROLENS APPLE + TOMATO DATA PREPARATION")
    print("=" * 70)

    for archive in (APPLE_ZIP, TOMATO_ZIP):
        if not archive.exists():
            raise FileNotFoundError(archive)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    print("\nBuilding existing dataset reference index...")

    load_reference_manifest(
        ROOT / "final_dataset_v1" / "image_hashes.csv"
    )

    scan_reference_folder(ROOT / "plant_data")
    scan_reference_folder(ROOT / "final_external_test")
    scan_reference_folder(ROOT / "final_independent_test")
    scan_reference_folder(ROOT / "independent_quarantine")

    if reference_errors:
        print("\nREFERENCE CHECK FAILED")

        for error in reference_errors[:20]:
            print(error)

        raise RuntimeError(
            "Reference index incomplete. "
            "Preparation stopped to protect evaluation integrity."
        )

    print("\nReference integrity: PASS")
    print("Reference SHA256 hashes:", len(reference_sha))
    print("Reference perceptual hashes:", len(reference_hashes))

    OUTPUT.mkdir(parents=True)

    prepare_apple()
    prepare_tomato()

    fields = [
        "source",
        "class",
        "archive_path",
        "absolute_path",
        "original_split",
        "group_id",
        "original_sha256",
        "sha256",
        "phash",
        "review_status",
        "approved_for_training",
    ]

    write_csv(
        OUTPUT / "candidate_manifest.csv",
        records,
        fields
    )

    write_csv(
        OUTPUT / "rejected_images.csv",
        rejected,
        ["source", "archive_path", "reason"]
    )

    counts = Counter(row["class"] for row in records)
    rejection_counts = Counter(
        row["reason"] for row in rejected
    )

    summary = {
        "total_candidates": len(records),
        "class_counts": dict(counts),
        "total_rejected": len(rejected),
        "rejection_reasons": dict(rejection_counts),
        "reference_sha_count": len(reference_sha),
        "reference_phash_count": len(reference_hashes),
        "approved_for_training": 0,
        "apple_rust_species_verified": False,
        "tomato_class_mapping_verified": False,
        "training_performed": False,
        "checkpoints_modified": False,
        "application_modified": False,
    }

    with (OUTPUT / "preparation_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("FINAL CANDIDATE COUNTS")
    print("=" * 70)

    for class_name, count in sorted(counts.items()):
        print(f"{class_name:45s} {count:5d}")

    print("\nREJECTION SUMMARY")

    for reason, count in rejection_counts.most_common():
        print(f"{reason:45s} {count:5d}")

    print("\nTotal candidates:", len(records))
    print("Approved for training: 0")
    print("Output:", OUTPUT)

    print("\nPREPARATION COMPLETE")
    print("No training performed.")
    print("No checkpoint modified.")
    print("No application modified.")
    print("Candidate label review required before training.")


if __name__ == "__main__":
    main()
