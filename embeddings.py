"""Image embeddings with MobileNetV2 (ImageNet) and reference index for k-NN."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
DEFAULT_EMBED_BATCH = 32


class EmbeddingModel:
    """MobileNetV2 truncated at the penultimate layer; outputs L2-normalized vectors."""

    def __init__(self):
        weights = MobileNet_V2_Weights.IMAGENET1K_V1
        net = mobilenet_v2(weights=weights)
        net.classifier = torch.nn.Identity()
        net.eval()
        self.net = net
        self.preprocess = weights.transforms()

    @torch.inference_mode()
    def _embed_tensor_batch(self, batch: torch.Tensor) -> np.ndarray:
        out = self.net(batch)
        v = out.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
        return v / norms

    def embed_pil_images(
        self, images: List[Image.Image], batch_size: int = DEFAULT_EMBED_BATCH
    ) -> np.ndarray:
        if not images:
            return np.zeros((0, 1280), dtype=np.float32)
        chunks: List[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            part = images[start : start + batch_size]
            tensors = []
            for im in part:
                if im.mode != "RGB":
                    im = im.convert("RGB")
                tensors.append(self.preprocess(im))
            batch = torch.stack(tensors)
            chunks.append(self._embed_tensor_batch(batch))
        return np.vstack(chunks)


def load_embedding_model() -> EmbeddingModel:
    return EmbeddingModel()


def embed_single(model: EmbeddingModel, image: Image.Image) -> np.ndarray:
    return model.embed_pil_images([image], batch_size=1)


def iter_labeled_images(root: Path) -> List[Tuple[str, Path, Image.Image]]:
    """Each immediate subfolder of root is a class label; load all images."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root.resolve()}")

    rows: List[Tuple[str, Path, Image.Image]] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = class_dir.name
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    with Image.open(path) as im:
                        im = im.copy()
                    rows.append((label, path, im))
                except OSError:
                    continue
    return rows


def build_reference_matrix(
    model: EmbeddingModel, root: Path
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Path]]:
    """Returns X (n, dim), dummy y for sklearn, list of labels per row, paths."""
    items = iter_labeled_images(root)
    if not items:
        raise ValueError(
            f"No images found under {root.resolve()}. "
            "Use one subfolder per class (e.g. dataset/Healthy/, dataset/Tomato_Blight/)."
        )
    labels = [t[0] for t in items]
    paths = [t[1] for t in items]
    images = [t[2] for t in items]
    X = model.embed_pil_images(images)
    y = np.arange(len(labels))
    return X, y, labels, paths
