
import zipfile
import io
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

# ==========================================
# SETTINGS — BROWN RUST
# ==========================================

ZIP_PATH = (
    Path.home()
    / "Downloads"
    / "Long 2023 Plant Path 999 photos.zip"
)

OUTPUT = Path("new_wheat_brown_rust_preview.jpg")

NUM_IMAGES = 20
COLUMNS = 4
CELL_WIDTH = 300
IMAGE_HEIGHT = 210
LABEL_HEIGHT = 45

# ==========================================
# FIND BROWN RUST IMAGES
# ==========================================

with zipfile.ZipFile(ZIP_PATH) as archive:

    brown_images = sorted(
        name
        for name in archive.namelist()
        if (
            not name.endswith("/")
            and Path(name).suffix.lower()
            in {".jpg", ".jpeg", ".png", ".webp"}
            and (
                "brownrust" in Path(name).name.lower()
                or "brown_rust" in Path(name).name.lower()
            )
        )
    )

    print("Brown Rust images found:", len(brown_images))

    if not brown_images:
        raise RuntimeError("No Brown Rust images found")

    # Select 20 images spread across the archive.
    count = min(NUM_IMAGES, len(brown_images))

    selected = [
        brown_images[
            i * (len(brown_images) - 1) // max(count - 1, 1)
        ]
        for i in range(count)
    ]

    rows = (count + COLUMNS - 1) // COLUMNS

    canvas = Image.new(
        "RGB",
        (
            COLUMNS * CELL_WIDTH,
            rows * (IMAGE_HEIGHT + LABEL_HEIGHT)
        ),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    # ======================================
    # BUILD BROWN RUST CONTACT SHEET
    # ======================================

    for index, filename in enumerate(selected):

        column = index % COLUMNS
        row = index // COLUMNS

        x = column * CELL_WIDTH
        y = row * (IMAGE_HEIGHT + LABEL_HEIGHT)

        try:
            with archive.open(filename) as file:
                data = file.read()

            with Image.open(io.BytesIO(data)) as img:
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")
                img.thumbnail(
                    (CELL_WIDTH - 20, IMAGE_HEIGHT - 20)
                )

                image_x = x + (CELL_WIDTH - img.width) // 2
                image_y = y + (IMAGE_HEIGHT - img.height) // 2

                canvas.paste(img, (image_x, image_y))

            draw.text(
                (x + 10, y + IMAGE_HEIGHT + 5),
                f"Brown Rust - Image {index + 1}",
                fill="black"
            )

            draw.text(
                (x + 10, y + IMAGE_HEIGHT + 23),
                Path(filename).name[:36],
                fill="black"
            )

            print(
                f"{index + 1:02d}. {Path(filename).name}"
            )

        except Exception as error:
            print("Skipped:", filename, error)

canvas.save(OUTPUT, quality=95)

print("\nPreview saved:", OUTPUT.resolve())
print("Brown Rust preview complete.")
