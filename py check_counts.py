
import os
from collections import Counter

extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for split in ("valid", "test"):
    folder = os.path.join("plant_data", split)
    counts = Counter()

    for class_name in os.listdir(folder):
        class_folder = os.path.join(folder, class_name)

        if os.path.isdir(class_folder):
            total = sum(
                1
                for root, dirs, files in os.walk(class_folder)
                for file in files
                if file.lower().endswith(extensions)
            )
            counts[class_name] = total

    print(f"\n--- {split.upper()} ---")
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    print("TOTAL:", sum(counts.values()))
