
from pathlib import Path

import torch
import torch.nn as nn
import streamlit as st

from PIL import ImageOps
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights


# ============================================================
# AGROLENS - MULTI-CROP MODEL ENGINE
# ============================================================

ROOT = Path(__file__).resolve().parent

SUPPORTED_CROPS = (
    "Corn",
    "Potato",
    "Apple",
    "Tomato",
)

CROP_ICONS = {
    "Corn": "🌽",
    "Potato": "🥔",
    "Apple": "🍎",
    "Tomato": "🍅",
}

EXPECTED_CLASSES = {
    "Corn": [
        "Corn___Common_Rust",
        "Corn___Gray_Leaf_Spot",
        "Corn___Healthy",
        "Corn___Northern_Leaf_Blight",
    ],

    "Potato": [
        "Potato___Early_Blight",
        "Potato___Healthy",
        "Potato___Late_Blight",
    ],

    "Apple": [
        "Apple___Apple_Scab",
        "Apple___Black_Rot",
        "Apple___Cedar_Apple_Rust",
        "Apple___Healthy",
    ],

    "Tomato": [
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
    ],
}


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_CONFIG = {
    "Corn": {
        "path": ROOT / "plant_disease_model.pth",
        "architecture": "mobilenet_v2",
        "version": "Original",
    },

    "Potato": {
        "path": ROOT / "final_models_v3"
                     / "Potato" / "best_model.pth",
        "architecture": "efficientnet_b0",
        "version": "V3",
    },

    "Apple": {
        "path": ROOT / "final_models_v1"
                     / "Apple" / "best_model.pth",
        "architecture": "efficientnet_b0",
        "version": "V1",
    },

    "Tomato": {
        "path": ROOT / "final_models_v1"
                     / "Tomato" / "best_model.pth",
        "architecture": "efficientnet_b0",
        "version": "V1",
    },
}

ALL_CLASSES = [
    label
    for crop in SUPPORTED_CROPS
    for label in EXPECTED_CLASSES[crop]
]

TOTAL_CLASSES = len(ALL_CLASSES)


# ============================================================
# DEVICE SELECTION
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def _load_cached_model(crop, checkpoint_path, modified_time):

    config = MODEL_CONFIG[crop]

    path = Path(checkpoint_path)

    device = get_device()

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    required_keys = {
        "class_names",
        "num_classes",
        "model_state_dict",
    }

    missing = required_keys - set(checkpoint)

    if missing:
        raise ValueError(
            f"Missing checkpoint fields: {sorted(missing)}"
        )

    class_names = list(checkpoint["class_names"])

    num_classes = int(checkpoint["num_classes"])

    if len(class_names) != num_classes:
        raise ValueError(
            f"{crop}: inconsistent checkpoint class count."
        )

    if len(set(class_names)) != len(class_names):
        raise ValueError(
            f"{crop}: duplicate checkpoint class names."
        )

    architecture = config["architecture"]

    if architecture == "mobilenet_v2":

        model = models.mobilenet_v2(weights=None)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes,
        )

        transform = (
            MobileNet_V2_Weights.IMAGENET1K_V1.transforms()
        )

    elif architecture == "efficientnet_b0":

        saved_architecture = checkpoint.get(
            "architecture",
            architecture,
        )

        if saved_architecture != architecture:
            raise ValueError(
                f"{crop}: unexpected architecture "
                f"{saved_architecture}"
            )

        saved_crop = checkpoint.get("crop", crop)

        if saved_crop != crop:
            raise ValueError(
                f"Expected {crop}, found {saved_crop}."
            )

        model = models.efficientnet_b0(weights=None)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes,
        )

        image_size = checkpoint.get("image_size", 224)

        if isinstance(image_size, int):
            resize_size = (image_size, image_size)
        else:
            resize_size = tuple(image_size)

        mean = checkpoint.get(
            "mean",
            [0.485, 0.456, 0.406],
        )

        std = checkpoint.get(
            "std",
            [0.229, 0.224, 0.225],
        )

        transform = transforms.Compose([
            transforms.Resize(resize_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=mean,
                std=std,
            ),
        ])

    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    allowed_indices = [
        index
        for index, label in enumerate(class_names)
        if label.startswith(crop + "___")
    ]

    actual_classes = {
        class_names[index]
        for index in allowed_indices
    }

    expected_classes = set(EXPECTED_CLASSES[crop])

    if actual_classes != expected_classes:

        missing_classes = expected_classes - actual_classes

        unexpected_classes = actual_classes - expected_classes

        raise ValueError(
            f"{crop}: checkpoint class mismatch.\n"
            f"Missing: {sorted(missing_classes)}\n"
            f"Unexpected: {sorted(unexpected_classes)}"
        )

    if architecture == "efficientnet_b0":
        if len(allowed_indices) != num_classes:
            raise ValueError(
                f"{crop}: checkpoint contains other crops."
            )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)

    model.eval()

    return {
        "model": model,
        "transform": transform,
        "class_names": class_names,
        "allowed_indices": allowed_indices,
        "device": device,
        "architecture": architecture,
        "version": config["version"],
        "path": str(path),
    }


def load_crop_model(crop):

    if crop not in SUPPORTED_CROPS:
        raise ValueError(
            f"Unsupported crop: {crop}"
        )

    path = MODEL_CONFIG[crop]["path"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{path}"
        )

    return _load_cached_model(
        crop,
        str(path),
        path.stat().st_mtime_ns,
    )


# ============================================================
# IMAGE PREDICTION
# ============================================================

def predict_crop(image, crop):

    bundle = load_crop_model(crop)

    model = bundle["model"]

    transform = bundle["transform"]

    device = bundle["device"]

    class_names = bundle["class_names"]

    allowed_indices = bundle["allowed_indices"]

    image = ImageOps.exif_transpose(image).convert("RGB")

    image_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(device)
    )

    with torch.inference_mode():

        output = model(image_tensor)

        crop_logits = output[:, allowed_indices]

        if not torch.isfinite(crop_logits).all().item():
            raise RuntimeError(
                "The model produced invalid prediction scores."
            )

        probabilities = torch.softmax(
            crop_logits,
            dim=1,
        )

        top_scores, top_positions = torch.topk(
            probabilities,
            k=min(3, len(allowed_indices)),
            dim=1,
        )

    predictions = []

    for score, position in zip(
        top_scores[0].tolist(),
        top_positions[0].tolist(),
    ):

        original_index = allowed_indices[position]

        label = class_names[original_index]

        predictions.append(
            (label, float(score) * 100.0)
        )

    label, confidence = predictions[0]

    alternatives = predictions[1:]

    second_score = (
        alternatives[0][1]
        if alternatives
        else 0.0
    )

    confidence_gap = confidence - second_score

    return {
        "crop": crop,
        "label": label,
        "confidence": confidence,
        "alternatives": alternatives,
        "confidence_gap": confidence_gap,
        "uncertain": (
            confidence < 70.0
            or confidence_gap < 20.0
        ),
        "model_version": bundle["version"],
        "architecture": bundle["architecture"],
    }


# ============================================================
# DISPLAY HELPERS
# ============================================================

def readable_name(label):
    return (
        label
        .replace("___", " — ")
        .replace("_", " ")
    )


def model_information(crop):

    config = MODEL_CONFIG[crop]

    return {
        "crop": crop,
        "architecture": config["architecture"],
        "version": config["version"],
        "checkpoint": str(config["path"]),
        "checkpoint_exists": config["path"].is_file(),
        "categories": len(EXPECTED_CLASSES[crop]),
    }


# ============================================================
# MODEL ENGINE SELF-TEST
# ============================================================

def run_self_test():

    from PIL import Image

    print("=" * 60)
    print("AGROLENS MODEL ENGINE SELF-TEST")
    print("=" * 60)

    print(f"Device: {get_device()}")
    print(f"Supported crops: {len(SUPPORTED_CROPS)}")
    print(f"Total categories: {TOTAL_CLASSES}")

    passed = 0

    for crop in SUPPORTED_CROPS:

        print("\n" + "-" * 60)
        print(f"Testing {crop}")

        try:

            bundle = load_crop_model(crop)

            print(
                f"Architecture: {bundle['architecture']}"
            )

            print(
                f"Version: {bundle['version']}"
            )

            print(
                f"Categories: "
                f"{len(bundle['allowed_indices'])}"
            )

            for index in bundle["allowed_indices"]:
                print(
                    f"  - {bundle['class_names'][index]}"
                )

            test_image = Image.new(
                "RGB",
                (300, 300),
                color=(100, 150, 80),
            )

            result = predict_crop(
                test_image,
                crop,
            )

            assert result["label"] in EXPECTED_CLASSES[crop]

            assert 0 <= result["confidence"] <= 100

            assert len(result["alternatives"]) == min(
                2,
                len(EXPECTED_CLASSES[crop]) - 1,
            )

            assert all(
                label in EXPECTED_CLASSES[crop]
                for label, score in result["alternatives"]
            )

            print("Checkpoint loading: PASS")
            print("Class validation: PASS")
            print("Image preprocessing: PASS")
            print("Prediction execution: PASS")
            print("Crop isolation: PASS")

            passed += 1

        except Exception as error:

            print(f"FAILED: {type(error).__name__}")
            print(str(error))

    print("\n" + "=" * 60)

    print(
        f"MODEL ENGINE TEST: "
        f"{passed}/{len(SUPPORTED_CROPS)} PASSED"
    )

    print("=" * 60)

    print(
        "This is a functional test, "
        "not an accuracy evaluation."
    )

    if passed != len(SUPPORTED_CROPS):
        raise SystemExit(1)


if __name__ == "__main__":
    run_self_test()
