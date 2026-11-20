"""Unified evaluation metrics (Stefano + Matthew).

Combines:
  - [STEFANO] Chunk accuracy, document accuracy, document macro-F1, confusion matrix, exact McNemar test
  - [MATTHEW] Chunk balanced (macro) accuracy, document balanced (macro) accuracy, chunk macro-F1,
              and formatted per-author classification blocks

Document-level prediction is identical in both pipelines: average of the SVM decision scores
across all chunks belonging to the same document, followed by argmax over `clf.classes_`.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate(clf, x, chunk_doc, doc_authors):
    """Score a trained classifier on a set of chunks.

    Document-level prediction = average of the SVM decision scores of its chunks, then argmax.

    Args:
        clf:         fitted sklearn estimator (needs predict, decision_function, classes_)
        x:           chunk embeddings [n_chunks, d]
        chunk_doc:   document row index of each chunk [n_chunks]
        doc_authors: true author of every document row (array of strings)

    Returns:
        metrics  dict with Stefano's (`chunk_acc`, `doc_acc`, `doc_macro_f1`) and
                 Matthew's (`chunk_macro_acc`, `chunk_macro_f1`, `doc_macro_acc`) metrics
        docs     document row indices that were evaluated
        doc_true true author of each evaluated document
        doc_pred predicted author of each evaluated document
    """
    # Chunk level
    chunk_true = doc_authors[chunk_doc]
    chunk_pred = clf.predict(x)
    chunk_labels = sorted(set(chunk_true))

    # Document level: mean decision score over the chunks of each document (shared by Stefano & Matthew)
    scores = clf.decision_function(x)
    if scores.ndim == 1:                                      # binary problem: one score per chunk
        scores = np.column_stack([-scores, scores])
    docs, inverse = np.unique(chunk_doc, return_inverse=True)
    sums = np.zeros((len(docs), scores.shape[1]))
    np.add.at(sums, inverse, scores)
    doc_scores = sums / np.bincount(inverse)[:, None]
    doc_pred = clf.classes_[doc_scores.argmax(axis=1)]
    doc_true = doc_authors[docs]
    doc_labels = sorted(set(doc_true))

    metrics = {
        # [STEFANO] Primary metrics from metrics.py
        "chunk_acc": float(accuracy_score(chunk_true, chunk_pred)),
        "doc_acc": float(accuracy_score(doc_true, doc_pred)),
        "doc_macro_f1": float(
            f1_score(doc_true, doc_pred, labels=doc_labels, average="macro", zero_division=0)
        ),
        # [MATTHEW] Balanced (macro) accuracy & chunk macro-F1 from pipeline.py / svm_head.py
        "chunk_macro_acc": float(balanced_accuracy_score(chunk_true, chunk_pred)),
        "chunk_macro_f1": float(
            f1_score(chunk_true, chunk_pred, labels=chunk_labels, average="macro", zero_division=0)
        ),
        "doc_macro_acc": float(balanced_accuracy_score(doc_true, doc_pred)),
    }
    return metrics, docs, doc_true, doc_pred


def confusion_df(doc_true, doc_pred, authors) -> pd.DataFrame:
    """[STEFANO] Document-level confusion matrix (rows = true author, columns = predicted author)."""
    cm = confusion_matrix(doc_true, doc_pred, labels=authors)
    return pd.DataFrame(cm, index=authors, columns=authors)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray):
    """[STEFANO] Exact McNemar test on two boolean arrays (document correct / wrong) of the SAME documents.

    Only the discordant documents matter:
        b = A right, B wrong       c = A wrong, B right
    Under H0 (same error rate) b ~ Binomial(b + c, 0.5).

    Returns (b, c, two-sided p-value).
    """
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5).pvalue)


def doc_classification_report(doc_true, doc_pred, authors=None) -> str:
    """[MATTHEW] Per-author precision / recall / F1 report at the document level."""
    labels = list(authors) if authors is not None else sorted(set(doc_true))
    return classification_report(doc_true, doc_pred, labels=labels, zero_division=0)


def format_eval_block(title: str, metrics: dict, doc_true=None, doc_pred=None, authors=None) -> str:
    """[MATTHEW] Readable summary block combining Stefano's and Matthew's metrics for text logs."""
    lines = [
        f"--- {title} ---",
        f"Document Macro-F1  [Stefano]: {metrics['doc_macro_f1']:.4f}",
        f"Document Accuracy  [Stefano]: {metrics['doc_acc']:.4f}",
        f"Document Macro-Acc [Matthew]: {metrics['doc_macro_acc']:.4f}",
        f"Chunk Accuracy     [Stefano]: {metrics['chunk_acc']:.4f}",
        f"Chunk Macro-Acc    [Matthew]: {metrics['chunk_macro_acc']:.4f}",
        f"Chunk Macro-F1     [Matthew]: {metrics['chunk_macro_f1']:.4f}",
    ]
    if doc_true is not None and doc_pred is not None:
        lines.append("\nDocument Classification Report:")
        lines.append(doc_classification_report(doc_true, doc_pred, authors=authors))
    return "\n".join(lines) + "\n"