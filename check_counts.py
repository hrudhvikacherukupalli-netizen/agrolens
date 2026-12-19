
import os

extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for split in ("valid", "test"):
    folder = os.path.join("plant_data", split)
    total_all = 0

    print("\n---", split.upper(), "---")

    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)

        if os.path.isdir(path):
            count = sum(
                1 for f in os.listdir(path)
                if f.lower().endswith(extensions)
            )
            print(name, ":", count)
            total_all += count

    print("TOTAL:", total_all)
