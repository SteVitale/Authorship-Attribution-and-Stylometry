"""Evaluation metrics, at chunk level and at document level."""
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def aggregate_by_doc(probs, chunk_doc, doc_labels):
    """Average the chunk probabilities of each document.

    Returns (true author, predicted author) for every document.
    """
    docs = torch.unique(chunk_doc)
    pred = [probs[chunk_doc == d].mean(dim=0).argmax().item() for d in docs]
    return doc_labels[docs].tolist(), pred


def evaluate_predictions(probs, chunk_doc, doc_labels) -> dict:
    """Chunk-level and document-level metrics from chunk probabilities."""
    chunk = compute_metrics(doc_labels[chunk_doc].tolist(),
                            probs.argmax(dim=1).tolist())
    doc_true, doc_pred = aggregate_by_doc(probs, chunk_doc, doc_labels)
    doc = compute_metrics(doc_true, doc_pred)
    return {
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
