"""Feature construction: cached BERT chunk embeddings + optional per-genre geometric normalization."""
import numpy as np

from embed import get_embeddings

EPS = 1e-8


def normalize_by_genre(x: np.ndarray, chunk_doc: np.ndarray, doc_genres: np.ndarray,
                       scale: bool) -> np.ndarray:
    """Transductive per-genre normalization of the chunk embeddings.

    center only (scale=False): x - mean_genre
    z-score     (scale=True):  (x - mean_genre) / std_genre      (per dimension)

    No author label is used, so it is legitimate also on the evaluation genre. Every genre
    should belong to exactly one split (run.describe warns otherwise), so statistics never
    mix documents of different splits.
    """
    x = x.copy()
    genre = doc_genres[chunk_doc]
    for g in np.unique(genre):
        m = genre == g
        x[m] -= x[m].mean(axis=0)
        if scale:
            x[m] /= x[m].std(axis=0) + EPS
    return x


def make_features(cfg, docs, p: dict):
    """Chunk embeddings of all documents for the feature-level hyperparameters in `p`.

    Uses: mask_mode, chunk_size, pooling, layer_group, center, scale_by_genre.
    `docs` must be the documents read with the same mask_mode. (l2_normalize is applied inside
    the classifier pipeline, after the standardization: see run.make_classifier.)
    """
    if p["scale_by_genre"] and not p["center"]:
        raise ValueError("scale_by_genre requires center=True")
    x, chunk_doc = get_embeddings(cfg, docs, p["chunk_size"], p["mask_mode"],
                                  p["pooling"], p["layer_group"])
    if p["center"]:
        x = normalize_by_genre(x, chunk_doc, docs.genre.to_numpy(), p["scale_by_genre"])
    return x, chunk_doc
