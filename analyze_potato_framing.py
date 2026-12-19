import csv
import json
from pathlib import Path
from collections import Counter

from PIL import Image, ImageOps

from compare_potato_v2 import (
    load_model,
    predict,
    collect_images,
    calculate_metrics,
    MODEL_PATHS,
    CLASSES
)


ROOT = Path(r"C:\AgroLens\AgroLens")

OUTPUT = ROOT / "potato_framing_analysis"


def crop_region(image, scale, x, y):

    width, height = image.size

    crop_width = max(1, int(width * scale))
    crop_height = max(1, int(height * scale))

    left = int((width - crop_width) * x)
    top = int((height - crop_height) * y)

    return image.crop((
        left,
        top,
        left + crop_width,
        top + crop_height
    ))


def generate_views(image):

    return {

        "original": image,

        "center_75": crop_region(
            image, 0.75, 0.5, 0.5
        ),

        "center_50": crop_region(
            image, 0.50, 0.5, 0.5
        ),

        "top_left_50": crop_region(
            image, 0.50, 0.0, 0.0
        ),

        "top_right_50": crop_region(
            image, 0.50, 1.0, 0.0
        ),

        "bottom_left_50": crop_region(
            image, 0.50, 0.0, 1.0
        ),

        "bottom_right_50": crop_region(
            image, 0.50, 1.0, 1.0
        )

    }


def save_csv(path, rows):

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 70)
    print("AGROLENS POTATO IMAGE FRAMING ANALYSIS")
    print("=" * 70)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    images = collect_images()

    model = load_model(
        "V2",
        MODEL_PATHS["V2"]
    )

    OUTPUT.mkdir()

    rows = []
    detailed_rows = []

    for i, (path, actual) in enumerate(
        images, 1
    ):

        with Image.open(path) as img:

            image = ImageOps.exif_transpose(
                img
            ).convert("RGB")

        views = generate_views(image)

        row = {
            "image": str(path),
            "actual": actual
        }

        predictions = {}
        confidences = {}

        print(
            f"\nImage {i}/{len(images)}"
            f" | {path.name}"
            f" | {actual}"
        )

        for view_name, view in views.items():

            predicted, confidence = predict(
                model,
                view
            )

            predictions[view_name] = predicted
            confidences[view_name] = confidence

            row[
                f"{view_name}_prediction"
            ] = predicted

            row[
                f"{view_name}_confidence"
            ] = confidence

            row[
                f"{view_name}_correct"
            ] = predicted == actual

            detailed_rows.append({

                "image": str(path),

                "actual": actual,

                "view": view_name,

                "prediction": predicted,

                "confidence": confidence,

                "correct": predicted == actual

            })

            status = (
                "CORRECT"
                if predicted == actual
                else "WRONG"
            )

            print(
                f"{view_name:18s} | "
                f"{predicted.replace('Potato___', ''):15s}"
                f" | {confidence * 100:6.2f}%"
                f" | {status}"
            )

        # Majority voting across all seven views.
        # Ties are resolved using the original
        # prediction when possible.

        votes = Counter(predictions.values())

        maximum_votes = max(votes.values())

        tied_classes = [

            name for name, count in votes.items()

            if count == maximum_votes

        ]

        if predictions["original"] in tied_classes:

            majority = predictions["original"]

        else:

            majority = max(

                tied_classes,

                key=lambda name: sum(

                    confidences[view]

                    for view in predictions

                    if predictions[view] == name

                )

            )

        row["majority_prediction"] = majority

        row["majority_correct"] = (
            majority == actual
        )

        row["majority_votes"] = maximum_votes

        row["any_view_correct"] = any(

            predicted == actual

            for predicted in predictions.values()

        )

        row["healthy_views"] = votes.get(
            "Potato___Healthy", 0
        )

        print(
            "Majority prediction:",
            majority,
            f"({maximum_votes}/7 votes)"
        )

        print(
            "Any view correct:",
            row["any_view_correct"]
        )

        # Save diagnostic crops for healthy images.

        if actual == "Potato___Healthy":

            folder = (
                OUTPUT / "healthy_views"
                / path.stem
            )

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            for view_name, view in views.items():

                preview = view.copy()

                preview.thumbnail((700, 700))

                preview.save(
                    folder / f"{view_name}.jpg",
                    quality=92
                )

        rows.append(row)

    methods = [

        "original",

        "center_75",

        "center_50",

        "top_left_50",

        "top_right_50",

        "bottom_left_50",

        "bottom_right_50",

        "majority"

    ]

    results = {

        method: calculate_metrics(
            rows,
            method
        )

        for method in methods

    }

    print("\n" + "=" * 85)
    print("FRAMING COMPARISON")
    print("=" * 85)

    print(

        f"{'Method':20s}"

        f"{'Early':>10s}"

        f"{'Healthy':>10s}"

        f"{'Late':>10s}"

        f"{'Accuracy':>12s}"

        f"{'Macro F1':>12s}"

    )

    for method, metrics in results.items():

        counts = []

        for class_name in CLASSES:

            values = metrics[
                "class_metrics"
            ][class_name]

            counts.append(
                f"{values['correct']}"
                f"/{values['support']}"
            )

        accuracy = (
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        macro_f1 = (
            f"{metrics['macro_f1'] * 100:.2f}%"
        )

        print(

            f"{method:20s}"

            f"{counts[0]:>10s}"

            f"{counts[1]:>10s}"

            f"{counts[2]:>10s}"

            f"{accuracy:>12s}"

            f"{macro_f1:>12s}"

        )

    print("\n" + "=" * 70)
    print("ANY-VIEW DIAGNOSTIC RESULTS")
    print("=" * 70)

    diagnostic_results = {}

    for class_name in CLASSES:

        class_rows = [

            row for row in rows

            if row["actual"] == class_name

        ]

        correct = sum(

            row["any_view_correct"]

            for row in class_rows

        )

        total = len(class_rows)

        diagnostic_results[class_name] = {

            "correct": correct,

            "total": total,

            "rate": correct / total

        }

        print(

            class_name,

            "|",

            f"{correct}/{total}",

            f"({correct / total * 100:.2f}%)"

        )

    print(
        "\nAny-view results are diagnostic only."
    )

    print(
        "They use the known label and are not "
        "deployable classifier accuracy."
    )

    print("\n" + "=" * 70)
    print("HEALTHY IMAGE DIAGNOSTICS")
    print("=" * 70)

    for row in rows:

        if row["actual"] != "Potato___Healthy":
            continue

        print(

            Path(row["image"]).name,

            "| Healthy predictions:",

            f"{row['healthy_views']}/7",

            "| Majority:",

            row["majority_prediction"]

        )

    save_csv(
        OUTPUT / "framing_predictions.csv",
        rows
    )

    save_csv(
        OUTPUT / "individual_view_predictions.csv",
        detailed_rows
    )

    summary = {

        "model": "Potato V2",

        "dataset": "Google development",

        "total_images": len(images),

        "views_per_image": 7,

        "total_view_predictions":
            len(detailed_rows),

        "results": results,

        "any_view_diagnostics":
            diagnostic_results

    }

    with (
        OUTPUT / "framing_results.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=2)

    print("\nOutput folder:", OUTPUT)

    print("\nOriginal photographs preserved.")
    print("Model checkpoints preserved.")
    print("Original application preserved.")

    print("\nFRAMING ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()