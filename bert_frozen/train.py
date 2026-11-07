"""Entry point of the whole experiment."""
import json
import argparse
import os

import pandas as pd
import torch

from common.config import Config
from common.utils import get_device, set_seed
from preprocessing.labels import AuthorLabels
from preprocessing.loading import DocInfo, center_by_genre, read_documents, select_chunks
from preprocessing.splits import make_experiments
from training.ensemble import predict_ensemble, train_ensemble
from training.extract import build_embeddings, corpus_fingerprint, load_embeddings
from training.metrics import (aggregate_by_doc, bootstrap_ci, confusion,
                              evaluate_predictions, full_report)
from training.search import run_search


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item())  # numpy scalars -> python


def parse_args():
    parser = argparse.ArgumentParser(description="Frozen BERT + MLP Authorship Attribution")
    parser.add_argument(
        "--generate-cache",
        action="store_true",
        help="Only extract and cache BERT embeddings, then exit without training.",
    )
    return parser.parse_args()

def run_experiment(cfg, name, train_docs, test_docs, folds, docs,
                   embeddings, info, labels, device):
    """Search -> (optional) retrain & test, for one train/test split."""
    print(f"\n================ Experiment: {name} ================")
    out_dir = os.path.join(cfg.output_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    ids = docs[cfg.doc_col].astype(str)
    save_json({"train": ids.iloc[train_docs].tolist(),
               "test": ids.iloc[test_docs].tolist()}, os.path.join(out_dir, "splits.json"))

    # 1. Hyperparameter search (skip if best_params.json already exists)
    best_path = os.path.join(out_dir, "best_params.json")
    if os.path.exists(best_path):
        with open(best_path) as f:
            best = json.load(f)
        print(f"\nLoaded existing best CV configuration from {best_path}: {best}")
    else:
        best, _ = run_search(cfg, embeddings, info, folds, device, out_dir)
        print(f"\nBest CV configuration (with optimal epochs): {best}")
        save_json(best, best_path)

    # 1. Hyperparameter search with cross-validation (train documents only)
    #best, _ = run_search(cfg, embeddings, info, folds, device, out_dir)
    #print(f"\nBest CV configuration (with optimal epochs): {best}")
    #save_json(best, os.path.join(out_dir, "best_params.json"))

    # 2. Golden rule: the test set is touched only if explicitly requested
    if not cfg.run_test:
        print("[GOLDEN RULE] cfg.run_test is False: skipping final training and test evaluation.")
        return

    # 3. Retrain an ensemble on ALL train documents
    x, chunk_doc = embeddings[best["chunk_size"]]
    x_tr, y_tr, g_tr, _ = select_chunks(x, chunk_doc, info, train_docs)
    models = train_ensemble(best, cfg, x_tr, y_tr, g_tr, info, device)

    # 4. Single evaluation on the held-out test set
    x_te, _, _, d_te = select_chunks(x, chunk_doc, info, test_docs)
    probs = predict_ensemble(models, x_te)
    metrics = evaluate_predictions(probs, d_te, info.labels)
    print("FINAL TEST |", {k: round(v, 4) for k, v in metrics.items()})

    doc_true, doc_pred = aggregate_by_doc(probs, d_te, info.labels)
    result = {"best_params": best, "test": metrics,
              "test_ci": bootstrap_ci(doc_true, doc_pred, cfg.n_bootstrap),
              "per_author": full_report(doc_true, doc_pred, labels.names),
              "confusion_matrix": {"authors": labels.names,
                                   "rows_true_cols_pred": confusion(doc_true, doc_pred,
                                                                    labels.num_classes)}}
    save_json(result, os.path.join(out_dir, "test_metrics.json"))
    torch.save([m.model.state_dict() for m in models], os.path.join(out_dir, "ensemble.pt"))


def main():
    args = parse_args()
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    os.makedirs(cfg.output_dir, exist_ok=True)

    docs = read_documents(cfg)
    labels = AuthorLabels(docs[cfg.label_col])
    labels.save(os.path.join(cfg.output_dir, "labels.json"))

    genre_ids = {g: i for i, g in enumerate(sorted(docs[cfg.genre_col].unique()))}
    info = DocInfo(
        labels=torch.tensor(labels.encode(docs[cfg.label_col])),
        genres=torch.tensor([genre_ids[g] for g in docs[cfg.genre_col]]),
        num_classes=labels.num_classes,
        n_genres=len(genre_ids),
    )
    print(f"{len(docs)} documents, {labels.num_classes} authors, genres: {list(genre_ids)}")
    print("\nDocuments per author x genre:")
    print(pd.crosstab(docs[cfg.label_col], docs[cfg.genre_col]))

    experiments = make_experiments(cfg, docs, info.labels)

    fp = corpus_fingerprint(cfg, docs)
    build_embeddings(cfg, docs, device, fp)

    if args.generate_cache:
        print("\n[--generate-cache] Embeddings successfully generated and cached. Exiting.")
        return

    embeddings = {}
    for cs in cfg.search_space["chunk_size"]:
        x, chunk_doc = load_embeddings(cfg, cs, fp)
        if cfg.center_by_genre:
            x = center_by_genre(x, chunk_doc, info.genres)
        embeddings[cs] = (x, chunk_doc)

    for name, train_docs, test_docs, folds in experiments:
        run_experiment(cfg, name, train_docs, test_docs, folds, docs,
                       embeddings, info, labels, device)


if __name__ == "__main__":
    main()
