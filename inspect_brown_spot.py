
import zipfile

zip_path = r"C:\Users\ch_am\Downloads\paddy-disease-classification.zip"

with zipfile.ZipFile(zip_path, "r") as z:
    files = [
        name for name in z.namelist()
        if name.startswith("train_images/brown_spot/")
        and name.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print("Brown Spot images found:", len(files))
    print("\nFirst 15 filenames:")

    for name in files[:15]:
        print(name)
