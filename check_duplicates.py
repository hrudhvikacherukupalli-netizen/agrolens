
import os
import zipfile
import hashlib

zip_path = r"C:\Users\ch_am\Downloads\paddy-disease-classification.zip"
dataset = "plant_data"

def get_hash(data):
    return hashlib.sha256(data).hexdigest()

# Hash all existing AgroLens images
existing = {}

for split in ("train", "valid", "test"):
    folder = os.path.join(dataset, split, "Rice___Brown_Spot")

    for name in os.listdir(folder):
        path = os.path.join(folder, name)

        if os.path.isfile(path):
            with open(path, "rb") as f:
                existing[get_hash(f.read())] = path

# Compare Paddy Doctor images without extracting them
duplicates = []
unique_count = 0

with zipfile.ZipFile(zip_path, "r") as z:
    for name in z.namelist():
        if not name.startswith("train_images/brown_spot/"):
            continue

        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_hash = get_hash(z.read(name))

        if image_hash in existing:
            duplicates.append((name, existing[image_hash]))
        else:
            unique_count += 1

print("Unique images:", unique_count)
print("Exact duplicates:", len(duplicates))

for item in duplicates[:10]:
    print("Duplicate:", item)
