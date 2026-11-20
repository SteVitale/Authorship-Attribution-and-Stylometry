"""Evaluation: chunk accuracy, document accuracy, document macro-F1, confusion matrix, McNemar test."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def evaluate(clf, x, chunk_doc, doc_authors):
    """Score a trained classifier on a set of chunks.

    Document-level prediction = average of the SVM decision scores of its chunks, then argmax.

    Args:
        clf:         fitted sklearn estimator (needs predict, decision_function, classes_)
        x:           chunk embeddings [n_chunks, d]
        chunk_doc:   document row index of each chunk [n_chunks]
        doc_authors: true author of every document row (array of strings)

    Returns:
        metrics  dict(chunk_acc, doc_acc, doc_macro_f1)
        docs     document row indices that were evaluated
        doc_true true author of each evaluated document
        doc_pred predicted author of each evaluated document
    """
    # Chunk level
    chunk_true = doc_authors[chunk_doc]
    chunk_pred = clf.predict(x)

    # Document level: mean decision score over the chunks of each document
    scores = clf.decision_function(x)
    if scores.ndim == 1:                                      # binary problem: one score per chunk
        scores = np.column_stack([-scores, scores])
    docs, inverse = np.unique(chunk_doc, return_inverse=True)
    sums = np.zeros((len(docs), scores.shape[1]))
    np.add.at(sums, inverse, scores)
    doc_scores = sums / np.bincount(inverse)[:, None]
    doc_pred = clf.classes_[doc_scores.argmax(axis=1)]
    doc_true = doc_authors[docs]

    metrics = {
        "chunk_acc": accuracy_score(chunk_true, chunk_pred),
        "doc_acc": accuracy_score(doc_true, doc_pred),
        # macro-F1 over the authors present in the evaluated set
        "doc_macro_f1": f1_score(doc_true, doc_pred, labels=sorted(set(doc_true)),
                                 average="macro", zero_division=0),
    }
    return metrics, docs, doc_true, doc_pred


def confusion_df(doc_true, doc_pred, authors) -> pd.DataFrame:
    """Document-level confusion matrix (rows = true author, columns = predicted author)."""
    cm = confusion_matrix(doc_true, doc_pred, labels=authors)
    return pd.DataFrame(cm, index=authors, columns=authors)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray):
    """Exact McNemar test on two boolean arrays (document correct / wrong) of the SAME documents.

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
