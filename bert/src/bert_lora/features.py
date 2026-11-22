"""Per-genre normalization of the embeddings, numerically identical to the frozen pipeline
(`frozen_svm.build_features`): float32, divide by std only where std > 1e-8.

L2 normalization is NOT here: as in the frozen model it is a step of the classifier pipeline
(StandardScaler -> Normalizer -> LinearSVC, see `frozen_svm.build_classifier`).
"""
from __future__ import annotations

import numpy as np


def genre_normalize(x, genres, center: bool = False, scale_by_genre: bool = False) -> np.ndarray:
    """Subtract (and optionally divide by the std of) the per-genre mean. `genres`: one label per row."""
    if scale_by_genre and not center:
        raise ValueError("scale_by_genre requires center=True")
    out = np.array(x, dtype=np.float32, copy=True)
    if not center:
        return out
    genres = np.asarray(genres)
    for g in np.unique(genres):
        idx = genres == g
        out[idx] -= out[idx].mean(axis=0, keepdims=True)
        if scale_by_genre:
            std = out[idx].std(axis=0, keepdims=True)
            out[idx] /= np.where(std > 1e-8, std, 1.0)
    return out
