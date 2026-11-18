"""Authorship attribution: frozen BERT embeddings + linear SVM.

Pipeline:  documents -> clean (+ optional spaCy masking) -> chunks -> frozen BERT
           -> (optional per-genre centering) -> standardize -> linear SVM -> chunk/document predictions

Three modes:
    python run.py cache    # build ALL caches needed by the grid in config.py (masked texts + BERT embeddings), then stop
    python run.py search   # grid search: train on TR, score on VL -> search_results.csv (+ val_* files)
    python run.py test     # best setting per (mask, center): train on TR, score on TS -> test_* files
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config import Config
from data import read_documents
from embed import center_by_genre, get_embeddings
from metrics import confusion_df, evaluate, mcnemar_exact


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def describe(docs):
    """Print how many documents each split/genre has and check that authors are shared across splits."""
    print(f"\n{len(docs)} documents, {docs.author.nunique()} authors")
    print(pd.crosstab(docs.split, docs.genre))
    train_authors = set(docs.author[docs.split == "train"])
    for split in ("validation", "test"):
        unseen = set(docs.author[docs.split == split]) - train_authors
        if unseen:
            print(f"WARNING: {len(unseen)} author(s) of '{split}' have no training documents.")


def make_features(cfg, docs, mask, chunk_size, center):
    """Chunk embeddings of all documents, optionally centered by genre.

    Every genre belongs to exactly one split, so the genre means never mix documents of
    different splits. No author label is used.
    """
    x, chunk_doc = get_embeddings(cfg, docs, chunk_size, mask)
    if center:
        x = center_by_genre(x, chunk_doc, docs.genre.to_numpy())
    return x, chunk_doc


def train_and_evaluate(cfg, docs, x, chunk_doc, C, train_splits, eval_split):
    """Train the SVM on the documents of `train_splits`, evaluate on those of `eval_split`."""
    split = docs.split.to_numpy()
    authors = docs.author.to_numpy()
    tr = np.isin(split[chunk_doc], train_splits)        # chunk-level masks
    ev = split[chunk_doc] == eval_split

    # Standardize features (statistics of the TRAIN chunks only), then linear soft-margin SVM.
    # class_weight="balanced": every author counts the same, whatever the number of chunks.
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=C, class_weight="balanced", dual="auto", max_iter=5000, random_state=cfg.seed),
    )
    clf.fit(x[tr], authors[chunk_doc[tr]])
    return evaluate(clf, x[ev], chunk_doc[ev], authors)


def condition_name(mask, center):
    return f"mask{int(mask)}_center{int(center)}"


# --------------------------------------------------------------------------
# Mode 0: build the caches and stop
# --------------------------------------------------------------------------
def build_cache(cfg):
    """Create every cache file the grid needs, then stop (no SVM is trained).

    Needed files: one masked-text cache (if mask=True is in the grid) and one embedding file
    for every (mask, chunk_size) pair. `center` and `C` need no cache: they are applied
    afterwards, on the cached embeddings. Already existing files are skipped.
    """
    g = cfg.grid
    n_files = len(g["mask"]) * len(g["chunk_size"])
    k = 0
    for mask in g["mask"]:
        docs = read_documents(cfg, mask)                 # also creates the masked-text cache
        for chunk_size in g["chunk_size"]:
            k += 1
            print(f"[cache {k}/{n_files}] mask={mask} chunk_size={chunk_size}")
            get_embeddings(cfg, docs, chunk_size, mask)  # computes and saves if missing
    print(f"\nCache ready in '{cfg.cache_dir}/': `python run.py search` will now only train SVMs.")


# --------------------------------------------------------------------------
# Mode 1: hyperparameter search (TR -> VL)
# --------------------------------------------------------------------------
def search(cfg):
    g = cfg.grid
    rows = []
    for mask in g["mask"]:
        docs = read_documents(cfg, mask)
        if not rows:
            describe(docs)
        for chunk_size, center in itertools.product(g["chunk_size"], g["center"]):
            x, chunk_doc = make_features(cfg, docs, mask, chunk_size, center)
            for C in g["C"]:
                m, *_ = train_and_evaluate(cfg, docs, x, chunk_doc, C, ["train"], "validation")
                rows.append({"mask": mask, "center": center, "chunk_size": chunk_size, "C": C, **m})
                print(f"mask={mask!s:5} center={center!s:5} chunk={chunk_size:3d} C={C:<5} -> "
                      f"chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | "
                      f"doc macro-F1 {m['doc_macro_f1']:.3f}")

    table = pd.DataFrame(rows).sort_values("doc_macro_f1", ascending=False)
    os.makedirs(cfg.output_dir, exist_ok=True)
    table.to_csv(os.path.join(cfg.output_dir, "search_results.csv"), index=False)
    print("\nBest setting per (mask, center) on VL:")
    print(best_per_condition(table).to_string(index=False))

    # Confusion matrices and McNemar tests on VL (selection was done on VL: use them as diagnostics)
    evaluate_conditions(cfg, best_per_condition(table), ["train"], "validation", "val")


# --------------------------------------------------------------------------
# Detailed evaluation of the 4 (mask, center) conditions: confusion matrix + McNemar
# --------------------------------------------------------------------------
def best_per_condition(table):
    """Row with the highest VL doc_macro_f1 for each (mask, center) condition."""
    return table.loc[table.groupby(["mask", "center"])["doc_macro_f1"].idxmax()]


def evaluate_conditions(cfg, best, train_splits, eval_split, tag):
    """Train each condition with its best (chunk_size, C) and evaluate it on `eval_split`.

    Writes (tag = "val" or "test"): <tag>_results.csv, <tag>_confusion_<condition>.csv, <tag>_mcnemar.csv
    """
    print(f"\n=== {tag.upper()}: train on {train_splits} -> evaluate on '{eval_split}' ===")
    results, correct, docs_by_mask = [], {}, {}
    for r in best.itertuples():
        mask, center = bool(r.mask), bool(r.center)
        name = condition_name(mask, center)
        if mask not in docs_by_mask:
            docs_by_mask[mask] = read_documents(cfg, mask)
        docs = docs_by_mask[mask]

        x, chunk_doc = make_features(cfg, docs, mask, int(r.chunk_size), center)
        m, ev_docs, doc_true, doc_pred = train_and_evaluate(cfg, docs, x, chunk_doc, r.C, train_splits, eval_split)
        results.append({"condition": name, "chunk_size": int(r.chunk_size), "C": r.C, **m})
        print(f"{name:16} chunk={int(r.chunk_size):3d} C={r.C:<5} -> chunk acc {m['chunk_acc']:.3f} | "
              f"doc acc {m['doc_acc']:.3f} | doc macro-F1 {m['doc_macro_f1']:.3f}")

        # Document confusion matrix
        authors = sorted(docs.author.unique())
        confusion_df(doc_true, doc_pred, authors).to_csv(
            os.path.join(cfg.output_dir, f"{tag}_confusion_{name}.csv"))

        # Correct/wrong flag of each document (indexed by doc_id, to compare conditions)
        correct[name] = pd.Series(doc_true == doc_pred, index=docs.doc_id.to_numpy()[ev_docs])

    pd.DataFrame(results).to_csv(os.path.join(cfg.output_dir, f"{tag}_results.csv"), index=False)

    # McNemar: baseline (no masking, no centering) vs every other condition
    base = condition_name(False, False)
    if base not in correct:
        print(f"\nNo McNemar test: the baseline condition ({base}) is not in the grid.")
        return
    rows = []
    for name, flags in correct.items():
        if name == base:
            continue
        both = pd.concat([correct[base], flags], axis=1, join="inner").to_numpy(dtype=bool)
        b, c, p = mcnemar_exact(both[:, 0], both[:, 1])
        rows.append({"A": base, "B": name, "n_docs": len(both),
                     "A_right_B_wrong": b, "A_wrong_B_right": c, "p_value": p})
    mc = pd.DataFrame(rows)
    mc.to_csv(os.path.join(cfg.output_dir, f"{tag}_mcnemar.csv"), index=False)
    print(f"\nMcNemar (exact, document level, {eval_split}), baseline vs other conditions:")
    print(mc.to_string(index=False))


# --------------------------------------------------------------------------
# Mode 2: final evaluation (TR [+ VL] -> TS)
# --------------------------------------------------------------------------
def test(cfg):
    path = os.path.join(cfg.output_dir, "search_results.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run `python run.py search` first.")
    best = best_per_condition(pd.read_csv(path))     # (chunk_size, C) chosen on VL
    evaluate_conditions(cfg, best, list(cfg.final_train_splits), "test", "test")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen BERT + linear SVM for authorship attribution")
    parser.add_argument("mode", choices=["cache", "search", "test"])
    parser.add_argument("--split-dir", help="dataset_splits folder (default: Config.split_dir)")
    parser.add_argument("--refit-on-val", action="store_true",
                        help="test mode: train the final model on TR + VL instead of TR only")
    args = parser.parse_args()

    cfg = Config()
    if args.split_dir:
        cfg.split_dir = args.split_dir
    if args.refit_on_val:
        cfg.final_train_splits = ("train", "validation")

    {"cache": build_cache, "search": search, "test": test}[args.mode](cfg)