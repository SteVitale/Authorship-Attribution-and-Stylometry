"""[NEW FILE] Post-embedding transformations of the research space (same as the frozen-BERT + SVM model).

Applied AFTER the encoder, right before the SVMHead:  center -> scale_by_genre -> l2_normalize.
"""
from itertools import product

import numpy as np


def genre_normalize(X, genres, center=False, scale_by_genre=False, eps=1e-8):
    """Subtracts the mean embedding of each genre (and optionally divides by its std).

    Statistics are computed on the embeddings of each genre present in X. No author label is used, but for
    validation/test the statistics come from the validation/test embeddings themselves (transductive).
    """
    if scale_by_genre and not center:
        raise ValueError("scale_by_genre requires center=True")
    if not center:
        return X
    X = np.array(X, dtype=np.float64, copy=True) # copy: never modify the caller's embeddings
    genres = np.asarray(genres)
    for g in np.unique(genres):
        idx = genres == g
        X[idx] -= X[idx].mean(axis=0)
        if scale_by_genre:
            X[idx] /= X[idx].std(axis=0) + eps
    return X


def unit_norm(X, eps=1e-12):
    """Unit-length vectors: only the direction (angle) of the embedding is kept."""
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def build_features(X, genres, center=False, scale_by_genre=False, l2_normalize=False):
    """center -> scale_by_genre -> l2_normalize (same order as the research space)."""
    X = genre_normalize(X, genres, center, scale_by_genre)
    return unit_norm(X) if l2_normalize else X


def iter_head_configs(space):
    """Yields dicts {center, scale_by_genre, l2_normalize}, skipping the invalid scale_by_genre=True / center=False."""
    keys = list(space)
    for values in product(*(space[k] for k in keys)):
        cfg = dict(zip(keys, values))
        if cfg.get("scale_by_genre") and not cfg.get("center"):
            continue
        yield cfg