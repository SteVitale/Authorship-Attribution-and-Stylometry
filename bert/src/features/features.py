"""Unified feature construction for both tracks (Stefano's frozen BERT + Matthew's LoRA BertAA).

Pipeline applied to chunk embeddings X [n_chunks, hidden_dim]:
  1. Load cached chunk embeddings from `frozen_embed.py` or `lora_embed.py` (via `cfg.encoder_mode`)
  2. Optional transductive per-genre normalization: `center` and `scale_by_genre`
  3. Optional stateless L2 normalization when `cfg.standardize=False` (Matthew's variant);
     when `cfg.standardize=True` (Stefano's default), L2 normalization is applied inside the
     classifier pipeline AFTER `StandardScaler` so standardization does not undo unit norms.
"""
import numpy as np

from src.models.frozen_embed import get_frozen_embeddings
from src.models.lora_embed import assign_lora_subsplit, get_lora_embeddings

EPS = 1e-8
L2_EPS = 1e-12


def normalize_by_genre(
    x: np.ndarray,
    chunk_doc: np.ndarray,
    doc_genres: np.ndarray,
    scale: bool,
    eps: float = EPS,
) -> np.ndarray:
    """Transductive per-genre normalization of the chunk embeddings (shared by Stefano & Matthew).

    - center only (scale=False): x - mean_genre
    - z-score     (scale=True):  (x - mean_genre) / (std_genre + eps)

    Uses float64 internally (from Matthew's `features_2.py`) for numerical stability across
    large chunk matrices. No author label is used, so statistics never leak target labels.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    genre = doc_genres[chunk_doc]
    for g in np.unique(genre):
        m = genre == g
        x[m] -= x[m].mean(axis=0)
        if scale:
            x[m] /= x[m].std(axis=0) + eps
    return x


def l2_normalize_rows(x: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    """Row-wise unit L2 norm (from Matthew's `features_2.py:unit_norm`)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norms + eps)


def make_features(cfg, docs, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Build chunk feature matrix `x` and document index array `chunk_doc` for feature params `p`.

    Uses `mask_mode`, `chunk_size`, `pooling`, `layer_group`, `center`, `scale_by_genre`.
    Dispatches automatically to `frozen_embed` or `lora_embed` according to `cfg.encoder_mode`.
    """
    if p["scale_by_genre"] and not p["center"]:
        raise ValueError("scale_by_genre requires center=True")

    if cfg.encoder_mode == "frozen":
        x, chunk_doc = get_frozen_embeddings(
            cfg, docs, p["chunk_size"], p["mask_mode"], p["pooling"], p["layer_group"]
        )
    elif cfg.encoder_mode == "lora":
        x, chunk_doc = get_lora_embeddings(
            cfg, docs, p["chunk_size"], p["mask_mode"], p["pooling"], p["layer_group"]
        )
    else:
        raise ValueError(f"Unknown encoder_mode '{cfg.encoder_mode}'")

    if p["center"]:
        x = normalize_by_genre(x, chunk_doc, docs.genre.to_numpy(), p["scale_by_genre"])
    else:
        x = np.array(x, dtype=np.float64, copy=False)

    # [STEFANO] If standardize=True, L2 norm is applied AFTER StandardScaler inside the classifier pipeline.
    # [MATTHEW] If standardize=False, L2 norm is applied directly to the (optionally centered) embeddings here.
    if not cfg.standardize and p.get("l2_normalize", False):
        x = l2_normalize_rows(x)

    return x, chunk_doc


def get_svm_train_mask(cfg, docs, chunk_doc: np.ndarray, train_splits: list | tuple) -> np.ndarray:
    """Boolean chunk mask selecting which chunks are allowed to train StandardScaler and SVM.

    - For `frozen` (or `lora` with `lora_svm_ratio == 0.0`): uses all chunks in `train_splits`.
    - For `lora` with `lora_svm_ratio > 0.0` (Matthew's leakage guard): restricts `"train"`
      documents to the `"svm"` subsplit (`1 - lora_svm_ratio` was used to fine-tune LoRA),
      while keeping any additional split in `train_splits` (e.g. `"validation"` if `--refit-on-val`).
    """
    doc_splits = docs.split.to_numpy()
    allowed_docs = np.isin(doc_splits, list(train_splits))

    if cfg.encoder_mode == "lora" and cfg.lora_svm_ratio > 0.0 and "train" in train_splits:
        _, svm_subsplit_docs = assign_lora_subsplit(docs, cfg.lora_svm_ratio, seed=cfg.seed)
        is_train_doc = doc_splits == "train"
        allowed_docs = (allowed_docs & ~is_train_doc) | (is_train_doc & svm_subsplit_docs)

    return allowed_docs[chunk_doc]