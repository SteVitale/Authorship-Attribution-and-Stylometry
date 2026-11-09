"""Document-level splits for the Lab (Early Victorian VL) and Exam (Late Victorian TS) protocol."""
import numpy as np
from sklearn.model_selection import train_test_split


def _warn_unseen(train_idx, eval_idx, doc_labels, name):
    """Warn if an author appears in eval but never in train."""
    unseen = set(doc_labels[eval_idx]) - set(doc_labels[train_idx])
    if unseen:
        print(f"WARNING [{name}]: {len(unseen)} author(s) have no training documents.")


def make_lab_folds(docs, genre_col: str, doc_labels: np.ndarray) -> list:
    """Return the 2 cross-genre folds on the Lab (early) dataset:
      - Fold 0: train on 100% fiction -> validate on 100% nonfiction
      - Fold 1: train on 100% nonfiction -> validate on 100% fiction
    Used by run_search() to select hyperparameters and the average optimal epoch.
    """
    genres = docs[genre_col].to_numpy()
    f_idx = np.where(genres == "fiction")[0]
    nf_idx = np.where(genres == "nonfiction")[0]

    if len(f_idx) == 0 or len(nf_idx) == 0:
        raise ValueError(f"Both 'fiction' and 'nonfiction' must be present. Found: {np.unique(genres)}")

    _warn_unseen(f_idx, nf_idx, doc_labels, "lab fold fiction->nonfiction")
    _warn_unseen(nf_idx, f_idx, doc_labels, "lab fold nonfiction->fiction")

    return [
        (f_idx, nf_idx),   # Fold 0: TR = fiction, VL = nonfiction
        (nf_idx, f_idx),   # Fold 1: TR = nonfiction, VL = fiction
    ]


def make_phase_experiments(cfg, docs, doc_labels) -> list:
    """Return a list of (exp_name, role, train_docs, eval_docs) for the active phase.

    - In 'lab' (Early Victorian):
        1. ('lab_fiction_to_nonfiction', 'VL', fiction_docs, nonfiction_docs)
        2. ('lab_nonfiction_to_fiction', 'VL', nonfiction_docs, fiction_docs)
    - In 'exam' (Late Victorian):
        1. ('exam_fiction_to_nonfiction', 'TS', fiction_docs, nonfiction_docs)
        2. ('exam_nonfiction_to_fiction', 'TS', nonfiction_docs, fiction_docs)
        3. ('exam_ingenre_fiction_70_30', 'TS_INGENRE', 70% fiction_docs, 30% fiction_docs)
    """
    y = doc_labels.numpy() if hasattr(doc_labels, "numpy") else np.asarray(doc_labels)
    genres = docs[cfg.genre_col].to_numpy()

    f_idx = np.where(genres == "fiction")[0]
    nf_idx = np.where(genres == "nonfiction")[0]

    if len(f_idx) == 0 or len(nf_idx) == 0:
        raise ValueError(f"Expected 'fiction' and 'nonfiction' in {cfg.data_dir}, got {np.unique(genres)}")

    prefix = "lab" if cfg.phase == "lab" else "exam"
    role = "VL" if cfg.phase == "lab" else "TS"

    experiments = [
        (f"{prefix}_fiction_to_nonfiction", role, f_idx, nf_idx),
        (f"{prefix}_nonfiction_to_fiction", role, nf_idx, f_idx),
    ]

    for name, _, tr, ev in experiments:
        _warn_unseen(tr, ev, y, name)

    # Optional in-genre 70/30 reference (same authors, new books of the SAME genre): shows how much is
    # lost when the genre changes, and works as a health check of the pipeline.
    if cfg.include_ingenre_ref:
        ref_genre = cfg.ingenre_genre
        ref_idx = np.where(genres == ref_genre)[0]
        tr_ref, te_ref = train_test_split(
            ref_idx,
            test_size=cfg.ingenre_test_size,
            stratify=y[ref_idx],
            random_state=cfg.seed,
        )
        pct_tr = int(round((1.0 - cfg.ingenre_test_size) * 100))
        pct_te = int(round(cfg.ingenre_test_size * 100))
        exp_name = f"{prefix}_ingenre_{ref_genre}_{pct_tr}_{pct_te}"
        _warn_unseen(tr_ref, te_ref, y, exp_name)
        experiments.append((exp_name, "VL_INGENRE" if cfg.phase == "lab" else "TS_INGENRE", tr_ref, te_ref))

    return experiments