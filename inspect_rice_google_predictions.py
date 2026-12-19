
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models


ROOT = Path(r"C:\AgroLens\AgroLens")

IMAGE_DIR = (
    ROOT / "rice_google_test" / "Rice___Brown_Spot"
)

MODEL_PATHS = {
    "Original": ROOT / "plant_disease_model.pth",
    "V6 Classifier": (
        ROOT / "plant_disease_model_v6_classifier.pth"
    ),
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TRANSFORM = (
    models.MobileNet_V2_Weights
    .IMAGENET1K_V1.transforms()
)


def load_model(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(class_names),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    return model, class_names


@torch.inference_mode()
def predict(model, class_names, image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = TRANSFORM(image).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    logits = model(tensor)[0]

    rice_indices = [
        index
        for index, name in enumerate(class_names)
        if name.startswith("Rice___")
    ]

    rice_logits = logits[rice_indices]
    probabilities = torch.softmax(
        rice_logits,
        dim=0,
    ).cpu().tolist()

    results = [
        (class_names[index], probability)
        for index, probability in zip(
            rice_indices,
            probabilities,
        )
    ]

    results.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return results


def main():
    print("Device:", DEVICE)

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    images = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    print("Images found:", len(images))

    if not images:
        print("No photographs found.")
        return

    loaded_models = {
        name: load_model(path)
        for name, path in MODEL_PATHS.items()
    }

    for image_path in images:
        print("\n" + "=" * 65)
        print("IMAGE:", image_path.name)
        print("EXPECTED: Rice___Brown_Spot")

        for model_name, (
            model,
            class_names,
        ) in loaded_models.items():

            results = predict(
                model,
                class_names,
                image_path,
            )

            predicted, confidence = results[0]

            print("\nMODEL:", model_name)
            print("PREDICTED:", predicted)
            print(
                "CONFIDENCE:",
                f"{confidence * 100:.2f}%",
            )

            print("All Rice probabilities:")

            for class_name, probability in results:
                print(
                    f"  {class_name}: "
                    f"{probability * 100:.2f}%"
                )

    print("\n" + "=" * 65)
    print("Inspection complete.")
    print("No files were modified.")


if __name__ == "__main__":
    main()
