"""SVM-side helpers of FrozenBert, shared by the main process and the worker processes.

Deliberately imports only numpy / scikit-learn (no torch, no transformers, no pandas): every worker
is a freshly spawned process that imports this module, so keeping it light saves RAM and start-up time.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


def _rss_gb() -> float:
    """Current resident memory of this process (Linux)."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 1e9


def _peak_rss_gb() -> float:
    """This process' OWN peak resident memory (VmHWM). Not ru_maxrss: in a spawned worker that one
    inherits the peak of the parent process and would report the parent's memory, not the worker's."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def evaluate_svm(clf, x: np.ndarray, chunk_doc: np.ndarray, doc_authors: np.ndarray):
    """Score a fitted LinearSVC pipeline on chunks and aggregate scores at document level."""
    chunk_true = doc_authors[chunk_doc]
    chunk_pred = clf.predict(x)

    scores = clf.decision_function(x)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    docs, inverse = np.unique(chunk_doc, return_inverse=True)
    sums = np.zeros((len(docs), scores.shape[1]))
    np.add.at(sums, inverse, scores)
    doc_scores = sums / np.bincount(inverse)[:, None]
    doc_pred = clf.classes_[doc_scores.argmax(axis=1)]
    doc_true = doc_authors[docs]

    metrics = {
        "chunk_acc": float(accuracy_score(chunk_true, chunk_pred)),
        "doc_acc": float(accuracy_score(doc_true, doc_pred)),
        "doc_macro_f1": float(
            f1_score(doc_true, doc_pred, labels=sorted(set(doc_true)), average="macro", zero_division=0)
        ),
    }
    return metrics, docs, doc_true, doc_pred


def build_features(npz_path, layer_group: str, genre: np.ndarray, center: bool, scale_by_genre: bool) -> np.ndarray:
    """Chunk matrix X from the embedding cache, with the optional per-genre centering / scaling.

    `genre` holds one (integer) genre code per chunk, in the same row order as the cache.
    """
    with np.load(npz_path, allow_pickle=False) as npz:
        x = npz[layer_group].astype(np.float32, copy=True)
    if x.shape[0] != len(genre):
        raise ValueError(f"{npz_path}: {x.shape[0]} embeddings but {len(genre)} chunks (stale cache?)")

    if center:
        for g in np.unique(genre):
            idx = genre == g
            mean = x[idx].mean(axis=0, keepdims=True)
            x[idx] -= mean
            if scale_by_genre:
                std = x[idx].std(axis=0, keepdims=True)
                x[idx] /= np.where(std > 1e-8, std, 1.0)
    return x


def build_classifier(p: dict, svm_tol: float, svm_max_iter: int, seed: int):
    steps = [StandardScaler()]
    if p["l2_normalize"]:
        steps.append(Normalizer(norm="l2"))
    steps.append(
        LinearSVC(
            C=float(p["C"]),
            class_weight="balanced",
            dual="auto",
            tol=svm_tol,
            max_iter=svm_max_iter,
            random_state=seed,
        )
    )
    return make_pipeline(*steps)


def run_task(task: dict) -> dict:
    """Worker entry point: build X once, then fit (and optionally score) every job of the task.

    Everything the task needs is in the `task` dict (paths, masks, labels): the worker never sees
    the documents' text and never touches any shared state, so a task cannot leak into another one.
    Each job is `(idx, params)`; `idx` is echoed back so the parent can restore the grid order.
    """
    base_rss_gb = _rss_gb()  # before any data: what the worker's imports alone cost
    with threadpool_limits(limits=1):  # 1 BLAS thread per worker: the parallelism is across workers
        x = build_features(task["npz_path"], task["layer_group"], task["genre"],
                           task["center"], task["scale_by_genre"])
        chunk_doc, authors = task["chunk_doc"], task["authors"]
        fit_mask, eval_mask = task["fit_mask"], task["eval_mask"]

        x_fit, y_fit = x[fit_mask], authors[chunk_doc[fit_mask]]
        x_eval = None if eval_mask is None else x[eval_mask]
        del x  # the full matrix is no longer needed: keep the worker's RAM low

        results = []
        for idx, p in task["jobs"]:
            clf = build_classifier(p, *task["svm"])
            t0 = time.time()
            clf.fit(x_fit, y_fit)
            fit_s = time.time() - t0
            metrics = None
            if x_eval is not None:
                metrics, *_ = evaluate_svm(clf, x_eval, chunk_doc[eval_mask], authors)
            results.append({
                "idx": idx,
                "params": p,
                "metrics": metrics,
                "model": clf if task["keep_model"] else None,
                "fit_s": fit_s,
            })
    return {
        "results": results,
        "base_rss_gb": base_rss_gb,
        "peak_rss_gb": _peak_rss_gb(),
    }