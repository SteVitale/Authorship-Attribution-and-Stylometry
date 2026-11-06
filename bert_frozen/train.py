"""Entry point of the whole experiment.

1. Split documents into train / test (random, or leave-one-genre-out)
2. K-fold cross-validation on the train documents + hyperparameter search
3. Retrain the best configuration on all train documents (ensemble)
4. Final evaluation on the test documents (used only once)

Run:  python train.py
"""
import json
import os

import torch

from common.config import Config
from common.utils import get_device, set_seed
from preprocessing.labels import AuthorLabels
from preprocessing.loading import read_documents, select_chunks
from preprocessing.splits import make_experiments
from training.ensemble import predict_ensemble, train_ensemble
from training.extract import build_embeddings, load_embeddings
from training.metrics import aggregate_by_doc, evaluate_predictions, full_report
from training.search import run_search


def run_experiment(cfg, name, train_docs, test_docs, folds, docs,
                   embeddings, doc_labels, labels, device):
    """Search -> retrain -> test, for one train/test split."""
    print(f"\n===== Experiment: {name} =====")
    out_dir = os.path.join(cfg.output_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    ids = docs[cfg.doc_col].astype(str)
    with open(os.path.join(out_dir, "splits.json"), "w") as f:
        json.dump({"train": ids.iloc[train_docs].tolist(),
                   "test": ids.iloc[test_docs].tolist()}, f, indent=2)

    # Search with cross-validation (train documents only)
    best, _ = run_search(cfg, embeddings, doc_labels, folds,
                         labels.num_classes, device, out_dir)
    print(f"Best configuration: {best}")

    # Retrain the winner on all train documents
    x, chunk_doc = embeddings[best["chunk_size"]]
    x_tr, y_tr, _ = select_chunks(x, chunk_doc, doc_labels, train_docs)
    models = train_ensemble(best, cfg, x_tr, y_tr, labels.num_classes, device)

    # Final test (test documents, used once)
    x_te, _, d_te = select_chunks(x, chunk_doc, doc_labels, test_docs)
    probs = predict_ensemble(models, x_te)
    metrics = evaluate_predictions(probs, d_te, doc_labels)
    print("TEST |", {k: round(v, 4) for k, v in metrics.items()})

    # Save results
    doc_true, doc_pred = aggregate_by_doc(probs, d_te, doc_labels)
    result = {"best_params": best, "test": metrics,
              "per_author": full_report(doc_true, doc_pred, labels.names)}
    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    torch.save([m.model.state_dict() for m in models],
               os.path.join(out_dir, "ensemble.pt"))


def main():
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device()
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Documents and author ids
    docs = read_documents(cfg.data_path)
    labels = AuthorLabels(docs[cfg.label_col])
    labels.save(os.path.join(cfg.output_dir, "labels.json"))
    doc_labels = torch.tensor(labels.encode(docs[cfg.label_col]))
    print(f"{len(docs)} documents, {labels.num_classes} authors")

    # Splits on documents (before chunking)
    experiments = make_experiments(cfg, docs, doc_labels)

    # Frozen BERT embeddings, one cache per chunk size (shared by all experiments)
    build_embeddings(cfg, docs, device)
    embeddings = {cs: load_embeddings(cfg, cs)
                  for cs in cfg.search_space["chunk_size"]}

    for name, train_docs, test_docs, folds in experiments:
        run_experiment(cfg, name, train_docs, test_docs, folds, docs,
                       embeddings, doc_labels, labels, device)


if __name__ == "__main__":
    main()
