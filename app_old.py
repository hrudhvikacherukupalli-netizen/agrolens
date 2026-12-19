"""Streamlit UI: upload a leaf image, match against reference folders via k-NN on embeddings."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from sklearn.neighbors import NearestNeighbors

import config
from embeddings import EmbeddingModel, build_reference_matrix, embed_single, load_embedding_model


@st.cache_resource
def get_model() -> EmbeddingModel:
    return load_embedding_model()


@st.cache_data(show_spinner="Indexing reference images…")
def get_reference_index(dataset_path_str: str):
    root = Path(dataset_path_str).expanduser().resolve()
    model = get_model()
    X, _, labels, paths = build_reference_matrix(model, root)
    return X, labels, paths


def predict_knn(
    query: np.ndarray,
    X: np.ndarray,
    labels: list,
    paths: list,
    k: int,
) -> tuple[str, list[tuple[str, float, str]]]:
    k = max(1, min(k, len(X)))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine")
    nn.fit(X)
    dist, idx = nn.kneighbors(query, return_distance=True)
    neighbor_labels = [labels[i] for i in idx[0]]
    pred = Counter(neighbor_labels).most_common(1)[0][0]
    neighbors: list[tuple[str, float, str]] = []
    for j, i in enumerate(idx[0]):
        neighbors.append((labels[i], float(dist[0][j]), str(paths[i])))
    return pred, neighbors


def can_determine_leaf_health(
    neighbors: list[tuple[str, float, str]],
) -> tuple[bool, str]:
    """False when match is too weak or neighbors disagree (especially healthy vs not)."""
    if not neighbors:
        return False, config.UNABLE_TO_DETERMINE_MESSAGE

    labs = [n[0] for n in neighbors]
    dists = [n[1] for n in neighbors]
    k = len(neighbors)
    mean_d = float(np.mean(dists))
    min_d = float(np.min(dists))

    if mean_d > config.UNCERTAIN_MEAN_COSINE_DISTANCE:
        return False, config.UNABLE_TO_DETERMINE_MESSAGE
    if min_d > config.UNCERTAIN_NEAREST_COSINE_DISTANCE:
        return False, config.UNABLE_TO_DETERMINE_MESSAGE

    counts = Counter(labs)
    ranked = counts.most_common(2)
    if len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) <= 1:
        return False, config.UNABLE_TO_DETERMINE_MESSAGE

    healthy_votes = sum(1 for lb in labs if config.label_implies_healthy(lb))
    other_votes = k - healthy_votes
    if healthy_votes > 0 and other_votes > 0 and abs(healthy_votes - other_votes) <= 1:
        return False, config.UNABLE_TO_DETERMINE_MESSAGE

    return True, ""


def main():
    st.set_page_config(page_title="AgroLens", page_icon="🌿", layout="centered")
    st.title("AgroLens")
    st.caption("Compare your leaf photo to reference folders using image embeddings (no training).")

    with st.sidebar:
        st.header("Settings")
        dataset_path = st.text_input(
            "Reference images folder",
            value=config.REFERENCE_DATASET_PATH,
            help="Each subfolder name is a class (e.g. Healthy, Disease_Name).",
        )
        k = st.number_input(
            "k (neighbors)",
            min_value=1,
            max_value=25,
            value=config.K_NEIGHBORS_DEFAULT,
        )
        if st.button("Reload index"):
            st.cache_data.clear()
            st.rerun()

    try:
        X, labels, paths = get_reference_index(dataset_path)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    st.success(f"Indexed **{len(labels)}** reference images from `{Path(dataset_path).resolve()}`.")

    uploaded = st.file_uploader("Upload a leaf image", type=["png", "jpg", "jpeg", "webp", "bmp"])

    if uploaded is None:
        st.info("Upload an image to see the nearest reference class and care suggestions.")
        return

    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception as e:
        st.error(f"Could not read image: {e}")
        return

    model = get_model()
    q = embed_single(model, image)
    pred, neighbors = predict_knn(q, X, labels, paths, int(k))

    ok, uncertain_msg = can_determine_leaf_health(neighbors)

    if not ok:
        st.warning(uncertain_msg)
        st.subheader("Reference context (low confidence)")
        st.caption(
            f"Tentative nearest label (do not use for health decisions): `{pred}`"
        )
    else:
        st.subheader("Prediction")
        st.write(f"**Most likely class:** `{pred}`")

        remedy = config.remedy_for_label(pred)
        st.subheader("Suggestions")
        st.write(remedy)

    st.subheader(f"Nearest {len(neighbors)} reference(s)")
    for rank, (lab, dist, pth) in enumerate(neighbors, start=1):
        st.write(f"{rank}. `{lab}` — distance {dist:.4f} — `{pth}`")


if __name__ == "__main__":
    main()
