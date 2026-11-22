"""Post-embedding transformations for BertAA (center -> scale_by_genre -> l2_normalize)."""
import numpy as np


def genre_normalize(X, genres, center: bool = False, scale_by_genre: bool = False, eps: float = 1e-8):
    if scale_by_genre and not center:
        raise ValueError("scale_by_genre requires center=True")
    if not center or genres is None:
        return np.asarray(X, dtype=np.float64)
    X_out = np.array(X, dtype=np.float64, copy=True)
    g_arr = np.asarray(genres)
    for g in np.unique(g_arr):
        idx = g_arr == g
        if not np.any(idx):
            continue
        X_out[idx] -= X_out[idx].mean(axis=0)
        if scale_by_genre:
            X_out[idx] /= X_out[idx].std(axis=0) + eps
    return X_out


def unit_norm(X, eps: float = 1e-12):
    X_arr = np.asarray(X, dtype=np.float64)
    return X_arr / (np.linalg.norm(X_arr, axis=1, keepdims=True) + eps)


def build_features(X, genres=None, center: bool = False, scale_by_genre: bool = False, l2_normalize: bool = False):
    feats = genre_normalize(X, genres, center=center, scale_by_genre=scale_by_genre)
    return unit_norm(feats) if l2_normalize else feats
