"""App configuration: dataset path, k-NN settings, and remedy hints."""

import os

REFERENCE_DATASET_PATH = os.environ.get("AGROLENS_DATASET", "dataset")
K_NEIGHBORS_DEFAULT = 5

# Cosine distance (sklearn: 0 = identical, larger = less similar). Used for uncertainty.
UNCERTAIN_MEAN_COSINE_DISTANCE = float(
    os.environ.get("AGROLENS_UNCERTAIN_MEAN_DIST", "0.38")
)
UNCERTAIN_NEAREST_COSINE_DISTANCE = float(
    os.environ.get("AGROLENS_UNCERTAIN_NEAREST_DIST", "0.30")
)

UNABLE_TO_DETERMINE_MESSAGE = (
    "This application **cannot determine** whether this leaf is healthy or not from the "
    "current reference set. The match to your photo is too weak, or the nearest images "
    "disagree too much (including healthy vs. not healthy). "
    "**Add more leaf photos** to the reference folders—several clear examples per class, "
    "including healthy leaves and each disease you care about—then try again or use "
    "**Reload index** after updating files."
)


def label_implies_healthy(label: str) -> bool:
    low = label.lower()
    return "healthy" in low

# Substring keys matched against folder / predicted labels (lowercase).
REMEDIES = {
    "healthy": (
        "Your leaf looks consistent with a healthy reference. Keep steady watering "
        "(avoid soggy soil), good light for the species, and balanced nutrition."
    ),
    "bacterial": (
        "Bacterial issues: remove badly affected leaves with clean tools, avoid overhead "
        "watering, improve airflow, and use a copper-based or labeled bactericide where "
        "appropriate for your crop. Confirm with a local extension service if unsure."
    ),
    "blight": (
        "Blight: prune infected tissue, space plants for airflow, water at the base, "
        "remove fallen debris, and apply labeled fungicides early in an outbreak."
    ),
    "rust": (
        "Rust fungi: remove infected leaves, avoid wet foliage overnight, and use "
        "fungicides labeled for rust on your plant type."
    ),
    "mosaic": (
        "Viral mosaic: there is no cure—remove infected plants, control aphids/vectors, "
        "sanitize tools, and use virus-free seed or stock."
    ),
    "mildew": (
        "Powdery/downy mildew: increase airflow, reduce leaf wetness, and apply "
        "appropriate fungicides or horticultural oils per label."
    ),
    "spot": (
        "Leaf spot: avoid splashing water on leaves, thin canopy for drying, and use "
        "fungicides if spots spread; identify pathogen when possible."
    ),
    "default": (
        "General care: isolate new symptoms, photograph and monitor spread, improve "
        "drainage and airflow, avoid over-fertilizing, and consult a plant clinic or "
        "extension agent for a precise diagnosis and legal treatment options in your area."
    ),
}


def remedy_for_label(label: str) -> str:
    low = label.lower().replace(" ", "_").replace("-", "_")
    if "healthy" in low:
        return REMEDIES["healthy"]
    for key in ("bacterial", "blight", "rust", "mosaic", "mildew", "spot"):
        if key in low:
            return REMEDIES[key]
    return REMEDIES["default"]
