
from pathlib import Path
import compare_apple_external_v2 as common

ROOT = Path(__file__).resolve().parent

source = (
    ROOT / "compare_apple_external_v2.py"
).read_text(encoding="utf-8-sig")

start = source.index("CLASSES = [")
end = source.index("]", start) + 1

classes = [
    "Tomato___Bacterial_Spot",
    "Tomato___Early_Blight",
    "Tomato___Healthy",
    "Tomato___Late_Blight",
    "Tomato___Leaf_Mold",
    "Tomato___Mosaic_Virus",
    "Tomato___Septoria_Leaf_Spot",
    "Tomato___Spider_Mites",
    "Tomato___Target_Spot",
    "Tomato___Yellow_Leaf_Curl_Virus",
]

source = (
    source[:start]
    + "CLASSES = " + repr(classes)
    + source[end:]
)

replacements = {
    "evaluate_apple_external as apple":
        "evaluate_tomato_external as tomato",

    '"Apple"': '"Tomato"',

    "apple_external_evaluation":
        "tomato_external_evaluation",

    "apple_external_comparison_v2":
        "tomato_external_comparison_v2",

    "APPLE": "TOMATO",

    "!= 17": "!= 54",
    "Expected 17": "Expected 54",
    "/17": "/54",

    '["correct"] != 10':
        '["correct"] != 18',

    "10/54": "18/54",

    "== 13": "== 38",

    '["correct"] != 6':
        '["correct"] != 15',

    "13-image": "38-image",
    "13-IMAGE": "38-IMAGE",
    "ALL 17": "ALL 54",

    "all_17_images": "all_54_images",

    "visually_plausible_13_images":
        "visually_plausible_38_images",

    "Apple___Cedar_Apple_Rust":
        "Tomato___Yellow_Leaf_Curl_Virus",

    "No new Cedar Apple Rust training images.":
        "No new Bacterial Spot or Target Spot images.",
}

for old, new in replacements.items():
    source = source.replace(old, new)

exec(
    compile(source, __file__, "exec"),
    {
        "__name__": "__main__",
        "__file__": __file__,
    }
)
