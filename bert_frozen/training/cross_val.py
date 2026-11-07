"""Cross-validation of one set of hyperparameters."""
import numpy as np

from common.config import Config
from preprocessing.loading import DocInfo, select_chunks
from training.fit import train_model
from training.metrics import evaluate_predictions


def cross_validate(params: dict, cfg: Config, emb, info: DocInfo,
                   folds: list, device) -> dict:
    """Train on the train part of each fold with early stopping, score on the rest."""
    x, chunk_doc = emb
    scores, best_epochs = [], []

    for i, (train_docs, val_docs) in enumerate(folds):
        x_tr, y_tr, g_tr, _ = select_chunks(x, chunk_doc, info, train_docs)
        x_va, y_va, g_va, d_va = select_chunks(x, chunk_doc, info, val_docs)

        trainer = train_model(params, cfg, x_tr, y_tr, g_tr, info, device,
                              seed=cfg.seed + i, val_data=(x_va, y_va, g_va))

        best_epochs.append(trainer.best_epoch)
        probs = trainer.predict_proba(x_va)
        s = evaluate_predictions(probs, d_va, info.labels)
        s["val_loss"] = trainer.best_loss
        scores.append(s)

    result = {}
    for key in scores[0]:
        values = [s[key] for s in scores]
        result[f"{key}_mean"] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values))

    # Average optimal stopping epoch across folds (used for the final retraining)
    result["best_epochs_mean"] = int(round(float(np.mean(best_epochs))))
    return result
