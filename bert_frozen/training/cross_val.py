"""K-fold cross-validation of one set of hyperparameters."""
import numpy as np

from common.config import Config
from preprocessing.loading import select_chunks
from training.fit import train_model
from training.metrics import evaluate_predictions


def cross_validate(params: dict, cfg: Config, emb, doc_labels,
                   folds: list, num_classes: int, device) -> dict:
    """Train on k-1 folds, score on the held-out fold, repeat k times.

    emb = (embeddings, chunk_doc) for the chunk size of these params.
    Returns the mean and std of each metric over the folds.
    """
    x, chunk_doc = emb
    scores = []
    for i, (train_docs, val_docs) in enumerate(folds):
        x_tr, y_tr, _ = select_chunks(x, chunk_doc, doc_labels, train_docs)
        x_va, _, d_va = select_chunks(x, chunk_doc, doc_labels, val_docs)

        trainer = train_model(params, cfg, x_tr, y_tr, num_classes,
                              device, seed=cfg.seed + i)
        probs = trainer.predict_proba(x_va)
        scores.append(evaluate_predictions(probs, d_va, doc_labels))

    result = {}
    for key in scores[0]:
        values = [s[key] for s in scores]
        result[f"{key}_mean"] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values))
    return result
