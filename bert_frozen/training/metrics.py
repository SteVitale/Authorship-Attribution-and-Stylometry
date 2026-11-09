"""Evaluation metrics, at chunk level and at document level."""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)


def compute_metrics(y_true, y_pred) -> dict:
    # Macro-F1 over the authors that are really present in the evaluated set
    # (an absent author that is wrongly predicted still lowers the recall of others).
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=sorted(set(y_true)),
                             average="macro", zero_division=0),
    }


def doc_probs(probs, chunk_doc):
    """Mean probability of the chunks of every document: (document rows, [n_docs, n_classes])."""
    docs, inverse = torch.unique(chunk_doc, return_inverse=True)
    sums = torch.zeros(len(docs), probs.shape[1]).index_add_(0, inverse, probs)
    return docs, sums / torch.bincount(inverse).unsqueeze(1)


def aggregate_by_doc(probs, chunk_doc, doc_labels):
    """Average the chunk probabilities of each document.

    Returns (true author, predicted author) for every document.
    """
    docs, p = doc_probs(probs, chunk_doc)
    return doc_labels[docs].tolist(), p.argmax(dim=1).tolist()


def evaluate_predictions(probs, chunk_doc, doc_labels) -> dict:
    """Chunk-level and document-level metrics from chunk probabilities."""
    chunk = compute_metrics(doc_labels[chunk_doc].tolist(),
                            probs.argmax(dim=1).tolist())
    doc_true, doc_pred = aggregate_by_doc(probs, chunk_doc, doc_labels)
    doc = compute_metrics(doc_true, doc_pred)
    docs, p = doc_probs(probs, chunk_doc)
    y = doc_labels[docs]
    doc_nll = -torch.log(p[torch.arange(len(y)), y].clamp(min=1e-9)).mean().item()   # log-loss of the book-level prediction
    return {
        "doc_nll": doc_nll,
        "doc_macro_f1": doc["macro_f1"],
        "doc_accuracy": doc["accuracy"],
        "chunk_macro_f1": chunk["macro_f1"],
        "chunk_accuracy": chunk["accuracy"],
    }


def full_report(y_true, y_pred, author_names) -> dict:
    """Per-author precision / recall / F1."""
    return classification_report(y_true, y_pred, labels=range(len(author_names)),
                                 target_names=author_names, output_dict=True,
                                 zero_division=0)


def confusion(y_true, y_pred, n_classes) -> list:
    """Rows = true author, columns = predicted author."""
    return confusion_matrix(y_true, y_pred, labels=range(n_classes)).tolist()


def bootstrap_ci(y_true, y_pred, n_boot: int, seed: int = 0) -> dict:
    """95% confidence intervals of document accuracy and macro-F1 (resampling documents)."""
    rng = np.random.default_rng(seed)
    t, p = np.asarray(y_true), np.asarray(y_pred)
    accs, f1s = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        m = compute_metrics(t[i].tolist(), p[i].tolist())
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    a_lo, a_hi = np.percentile(accs, [2.5, 97.5])
    f_lo, f_hi = np.percentile(f1s, [2.5, 97.5])
    return {"doc_accuracy": {"low": float(a_lo), "high": float(a_hi)},
            "doc_macro_f1": {"low": float(f_lo), "high": float(f_hi)}}