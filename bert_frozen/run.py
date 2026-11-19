"""Authorship attribution: frozen BERT embeddings + linear SVM.

Pipeline:  documents -> clean -> (spaCy masking) -> (strip punctuation) -> chunks -> frozen BERT
           (layer group, mean/cls pooling) -> (per-genre centering / z-score) -> standardize -> (L2 norm) -> linear SVM
           -> chunk/document predictions

Three modes:
    python run.py cache    # build ALL caches needed by the grid in config.py (masked texts + BERT embeddings), then stop
    python run.py search   # grid search: train on TR, score on VL -> search_results.csv (+ val_* files)
    python run.py test     # best setting per condition: train on TR, score on TS -> test_* files
"""
import argparse
import itertools
import os
import time

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC

from config import FEATURE_KEYS, PARAM_KEYS, Config
from data import read_documents
from embed import get_embeddings
from features import make_features
from metrics import confusion_df, evaluate, mcnemar_exact

BOOL_KEYS = ("strip_punct", "center", "scale_by_genre", "l2_normalize")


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


def make_classifier(cfg, p):
    """Standardize (statistics of the TRAIN chunks only) -> optional L2 norm -> linear soft-margin SVM.

    L2 normalization comes AFTER the standardization: StandardScaler rescales every dimension
    and would otherwise bring back norm differences between chunks. Normalizer is stateless,
    so it cannot leak information from the evaluation data.
    class_weight="balanced": every author counts the same, whatever the number of chunks.
    """
    steps = [StandardScaler()]
    if p["l2_normalize"]:
        steps.append(Normalizer(norm="l2"))
    steps.append(LinearSVC(C=p["C"], class_weight="balanced", dual="auto",
                           tol=cfg.svm_tol, max_iter=cfg.svm_max_iter, random_state=cfg.seed))
    return make_pipeline(*steps)


def train_and_evaluate(cfg, docs, x, chunk_doc, p, train_splits, eval_split):
    """Train the SVM on the documents of `train_splits`, evaluate on those of `eval_split`."""
    split = docs.split.to_numpy()
    authors = docs.author.to_numpy()
    tr = np.isin(split[chunk_doc], train_splits)        # chunk-level masks
    ev = split[chunk_doc] == eval_split

    clf = make_classifier(cfg, p)
    clf.fit(x[tr], authors[chunk_doc[tr]])
    return evaluate(clf, x[ev], chunk_doc[ev], authors)


def condition_name(p, axes):
    """Name of an ablation condition, e.g. 'mask_mode-none__center-0'."""
    return "__".join(f"{k}-{int(p[k]) if isinstance(p[k], (bool, np.bool_)) else p[k]}" for k in axes)


def clean_params(rec):
    """Hyperparameters of a table row, with plain Python types (values read from CSV are numpy/str)."""
    p = {k: rec[k] for k in PARAM_KEYS}
    for k in BOOL_KEYS:
        p[k] = bool(p[k])
    p["chunk_size"], p["C"] = int(p["chunk_size"]), float(p["C"])
    for k in ("mask_mode", "pooling", "layer_group"):
        p[k] = str(p[k])
    return p


def fmt(p):
    return " ".join(f"{k}={p[k]}" for k in PARAM_KEYS)


def fmt_time(seconds):
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"


# --------------------------------------------------------------------------
# Mode 0: build the caches and stop
# --------------------------------------------------------------------------
def build_cache(cfg):
    """Create every cache file the grid needs, then stop (no SVM is trained).

    Needed: masked texts (one spaCy pass for all modes) and one embedding file for every
    (mask_mode, strip_punct, chunk_size, pooling). `layer_group`, `center`, `scale_by_genre`,
    `l2_normalize` and `C` need no BERT run. Already existing files are skipped.
    """
    g = cfg.grid
    combos = list(itertools.product(g["strip_punct"], g["chunk_size"], g["pooling"]))
    n_files, k = len(g["mask_mode"]) * len(combos), 0
    for mask_mode in g["mask_mode"]:
        docs = read_documents(cfg, mask_mode)
        for strip_punct, chunk_size, pooling in combos:
            k += 1
            print(f"[cache {k}/{n_files}] mask_mode={mask_mode} strip_punct={strip_punct} chunk_size={chunk_size} pooling={pooling}")
            get_embeddings(cfg, docs, chunk_size, mask_mode, strip_punct, pooling, next(iter(cfg.layer_groups)))
    print(f"\nCache ready in '{cfg.cache_dir}/': `python run.py search` will now only train SVMs.")


# --------------------------------------------------------------------------
# Mode 1: hyperparameter search (TR -> VL)
# --------------------------------------------------------------------------
def search(cfg):
    rows, docs, cur_mode = [], None, None
    total, t0 = sum(1 for _ in cfg.grid_points()), time.time()
    print(f"Grid search: {total} combinations")
    points = cfg.grid_points()
    # consecutive points with the same feature-level values share the same X: build it once
    for feat, group in itertools.groupby(points, key=lambda p: tuple(p[k] for k in FEATURE_KEYS)):
        fp = dict(zip(FEATURE_KEYS, feat))
        if fp["mask_mode"] != cur_mode:
            docs, cur_mode = read_documents(cfg, fp["mask_mode"]), fp["mask_mode"]
            if not rows:
                describe(docs)
        x, chunk_doc = make_features(cfg, docs, fp)
        for p in group:
            m, *_ = train_and_evaluate(cfg, docs, x, chunk_doc, p, ["train"], "validation")
            rows.append({**p, **m})
            done, elapsed = len(rows), time.time() - t0
            eta = elapsed / done * (total - done)         # rough: chunk_size 256 is the slowest
            print(f"[{done}/{total} | {fmt_time(elapsed)} | ETA {fmt_time(eta)}] {fmt(p)} -> chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | "
                  f"doc macro-F1 {m['doc_macro_f1']:.3f}")
        os.makedirs(cfg.output_dir, exist_ok=True)       # progress is never lost if the run is interrupted
        pd.DataFrame(rows).to_csv(os.path.join(cfg.output_dir, "search_partial.csv"), index=False)

    table = pd.DataFrame(rows).sort_values(["doc_macro_f1", "doc_acc"], ascending=False)
    os.makedirs(cfg.output_dir, exist_ok=True)
    table.to_csv(os.path.join(cfg.output_dir, "search_results.csv"), index=False)
    best = best_per_condition(cfg, table)
    print("\nBest setting per condition on VL:")
    print(best.to_string(index=False))

    # Results and confusion matrices on VL (selection was done on VL: diagnostics only).
    # McNemar is computed only on TS (`run.py test`).
    evaluate_conditions(cfg, best, ["train"], "validation", "val", mcnemar=False)


def merge(cfg, dirs):
    """Join the search_results.csv of several runs (e.g. one per computer / layer_group).

    Writes <output_dir>/search_results.csv (so `run.py test` works as usual) and the val_* diagnostics.
    """
    tables = [pd.read_csv(os.path.join(d, "search_results.csv"), keep_default_na=False) for d in dirs]
    table = pd.concat(tables, ignore_index=True).drop_duplicates(subset=list(PARAM_KEYS))
    table = table.sort_values(["doc_macro_f1", "doc_acc"], ascending=False)
    os.makedirs(cfg.output_dir, exist_ok=True)
    table.to_csv(os.path.join(cfg.output_dir, "search_results.csv"), index=False)
    print(f"Merged {len(table)} combinations from {len(dirs)} folders.")
    best = best_per_condition(cfg, table)
    print(best.to_string(index=False))
    evaluate_conditions(cfg, best, ["train"], "validation", "val", mcnemar=False)


# --------------------------------------------------------------------------
# Detailed evaluation of the conditions: confusion matrix + McNemar
# --------------------------------------------------------------------------
def best_per_condition(cfg, table):
    """Row with the highest VL doc_macro_f1 (ties: higher doc_acc) for each condition.

    A condition is one combination of the values of `cfg.condition_axes`; every other
    hyperparameter is tuned inside it.
    """
    ranked = table.sort_values(["doc_macro_f1", "doc_acc"], ascending=False, kind="stable")
    return ranked.groupby(list(cfg.condition_axes), sort=True).head(1).sort_values(
        list(cfg.condition_axes)).reset_index(drop=True)


def evaluate_conditions(cfg, best, train_splits, eval_split, tag, mcnemar=True):
    """Train each condition with its best hyperparameters and evaluate it on `eval_split`.

    Writes (tag = "val" or "test"): <tag>_results.csv, <tag>_confusion_<condition>.csv
    and, if `mcnemar`, <tag>_mcnemar.csv
    """
    print(f"\n=== {tag.upper()}: train on {train_splits} -> evaluate on '{eval_split}' ===")
    axes = cfg.condition_axes
    os.makedirs(cfg.output_dir, exist_ok=True)
    results, correct, docs, cur_mode = [], {}, None, None
    for rec in sorted(best.to_dict("records"), key=lambda r: str(r["mask_mode"])):   # few spaCy reloads
        p = clean_params(rec)
        name = condition_name(p, axes)
        if p["mask_mode"] != cur_mode:
            docs, cur_mode = read_documents(cfg, p["mask_mode"]), p["mask_mode"]

        x, chunk_doc = make_features(cfg, docs, p)
        m, ev_docs, doc_true, doc_pred = train_and_evaluate(cfg, docs, x, chunk_doc, p, train_splits, eval_split)
        results.append({"condition": name, **p, **m})
        print(f"{name} | {fmt(p)} -> chunk acc {m['chunk_acc']:.3f} | "
              f"doc acc {m['doc_acc']:.3f} | doc macro-F1 {m['doc_macro_f1']:.3f}")

        authors = sorted(docs.author.unique())
        confusion_df(doc_true, doc_pred, authors).to_csv(
            os.path.join(cfg.output_dir, f"{tag}_confusion_{name}.csv"))

        # Correct/wrong flag of each document (indexed by doc_id, to compare conditions)
        correct[name] = pd.Series(doc_true == doc_pred, index=docs.doc_id.to_numpy()[ev_docs])

    pd.DataFrame(results).to_csv(os.path.join(cfg.output_dir, f"{tag}_results.csv"), index=False)

    if not mcnemar:
        return

    # McNemar: baseline vs every other condition
    base = condition_name(cfg.baseline, axes)
    if base not in correct:
        print(f"\nNo McNemar test: the baseline condition ({base}) is not among the conditions.")
        return
    rows = []
    for name, flags in correct.items():
        if name == base:
            continue
        both = pd.concat([correct[base], flags], axis=1, join="inner").to_numpy(dtype=bool)
        b, c, p_value = mcnemar_exact(both[:, 0], both[:, 1])
        rows.append({"A": base, "B": name, "n_docs": len(both),
                     "A_right_B_wrong": b, "A_wrong_B_right": c, "p_value": p_value})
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
    # keep_default_na=False: the string "none" (mask_mode) must not become NaN
    table = pd.read_csv(path, keep_default_na=False)
    best = best_per_condition(cfg, table)             # hyperparameters chosen on VL
    evaluate_conditions(cfg, best, list(cfg.final_train_splits), "test", "test")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen BERT + linear SVM for authorship attribution")
    parser.add_argument("mode", choices=["cache", "search", "test", "merge"])
    parser.add_argument("--split-dir", help="dataset_splits folder (default: Config.split_dir)")
    parser.add_argument("--layer-group", help="restrict the grid to one layer group (to split `search` across computers)")
    parser.add_argument("--output-dir", help="results folder (default: Config.output_dir)")
    parser.add_argument("--from-dirs", nargs="+", help="merge mode: output folders to join")
    parser.add_argument("--refit-on-val", action="store_true",
                        help="test mode: train the final model on TR + VL instead of TR only")
    args = parser.parse_args()

    cfg = Config()
    if args.split_dir:
        cfg.split_dir = args.split_dir
    if args.refit_on_val:
        cfg.final_train_splits = ("train", "validation")

    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.layer_group:
        if args.layer_group not in cfg.layer_groups:
            parser.error(f"--layer-group must be one of {list(cfg.layer_groups)}")
        cfg.grid["layer_group"] = [args.layer_group]

    if args.mode == "merge":
        if not args.from_dirs:
            parser.error("merge needs --from-dirs <dir> <dir> ...")
        merge(cfg, args.from_dirs)
    else:
        {"cache": build_cache, "search": search, "test": test}[args.mode](cfg)