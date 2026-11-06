"""Document-level splits: random hold-out + k-fold, or cross-genre."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


# ---------- Random mode ----------

def split_train_test(doc_labels: np.ndarray, test_size: float, seed: int):
    """Hold-out split on documents, stratified by author.

    Returns two arrays of document indices: (train, test).
    """
    idx = np.arange(len(doc_labels))
    return train_test_split(idx, test_size=test_size,
                            stratify=doc_labels, random_state=seed)


def make_folds(train_idx: np.ndarray, doc_labels: np.ndarray,
               n_folds: int, seed: int) -> list:
    """K folds on the training documents, stratified by author.

    Returns a list of (train_doc_idx, val_doc_idx).
    The folds are fixed once, so every trial uses the same ones.
    """
    labels = doc_labels[train_idx]
    counts = np.bincount(labels)
    if counts[counts > 0].min() < n_folds:
        raise ValueError(f"Every author needs at least {n_folds} training "
                         f"documents for {n_folds}-fold cross-validation.")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(train_idx[tr], train_idx[va])
            for tr, va in skf.split(train_idx, labels)]


# ---------- Cross-genre mode (leave-one-genre-out) ----------

def split_cross_genre(genres, test_genre):
    """Test = all documents of one genre. Train = all the other genres."""
    genres = np.asarray(genres)
    if test_genre not in genres:
        raise ValueError(f"Genre '{test_genre}' not found in the data.")
    return np.where(genres != test_genre)[0], np.where(genres == test_genre)[0]


def make_genre_folds(train_idx: np.ndarray, genres) -> list:
    """Leave-one-genre-out folds on the train documents.

    Each fold validates on one genre and trains on the other train genres.
    Returns a list of (train_doc_idx, val_doc_idx).
    """
    train_genres = np.asarray(genres)[train_idx]
    names = np.unique(train_genres)
    if len(names) < 2:
        raise ValueError("Cross-genre needs at least 3 genres in total.")
    return [(train_idx[train_genres != g], train_idx[train_genres == g])
            for g in names]


def _warn_unseen(train_idx, eval_idx, doc_labels, name):
    """Authors that appear in eval but never in train cannot be predicted."""
    unseen = set(doc_labels[eval_idx]) - set(doc_labels[train_idx])
    if unseen:
        print(f"WARNING [{name}]: {len(unseen)} author(s) have no training "
              f"documents (an author needs documents in several genres).")


# ---------- Entry point used by train.py ----------

def make_experiments(cfg, docs, doc_labels) -> list:
    """Return a list of (name, train_docs, test_docs, folds).

    random mode:      one experiment.
    cross_genre mode: one experiment per held-out genre
                      (or only cfg.test_genre if it is set).
    """
    y = doc_labels.numpy()

    if cfg.split_mode == "random":
        train, test = split_train_test(y, cfg.test_size, cfg.seed)
        folds = make_folds(train, y, cfg.n_folds, cfg.seed)
        return [("random", train, test, folds)]

    if cfg.split_mode != "cross_genre":
        raise ValueError("split_mode must be 'random' or 'cross_genre'")

    genres = docs[cfg.genre_col].to_numpy()
    held_out = [cfg.test_genre] if cfg.test_genre else sorted(set(genres))
    experiments = []
    for genre in held_out:
        train, test = split_cross_genre(genres, genre)
        folds = make_genre_folds(train, genres)
        _warn_unseen(train, test, y, f"test genre {genre}")
        for i, (tr, va) in enumerate(folds):
            _warn_unseen(tr, va, y, f"test genre {genre}, fold {i}")
        experiments.append((f"cross_genre_{genre}", train, test, folds))
    return experiments
