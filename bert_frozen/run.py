"""Authorship attribution: frozen BERT embeddings + linear SVM.

Pipeline:  pre-masked documents (none | ner | content) -> chunks -> frozen BERT (layer group, mean/cls pooling)
           -> (per-genre centering / z-score) -> standardize -> (L2 norm) -> linear SVM
           -> chunk/document predictions

Modes:
    python run.py cache    # build ALL embedding caches needed by the grid in config.py, then stop
    python run.py search   # grid search: train on TR, score on VL -> search_results.csv (+ val_* files)
    python run.py test     # best setting per condition: train on TR, score on TS -> test_* files
    python run.py merge    # join the search_results.csv of several runs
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

from config import FEATURE_KEYS, PARAM_KEYS, POOLINGS, Config
from data import check_consistency, read_documents
from embed import get_embeddings
from features import make_features
from metrics import confusion_df, evaluate, mcnemar_exact

BOOL_KEYS = ("center", "scale_by_genre", "l2_normalize")
# Model selection ranking (always computed on VL): macro-F1, then document accuracy, then chunk accuracy
RANK_KEYS = ["doc_macro_f1", "doc_acc", "chunk_acc"]


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def describe(docs):
    """Print how many documents each split/genre has and check the split design."""
    print(f"\n{len(docs)} documents, {docs.author.nunique()} authors")
    print(pd.crosstab(docs.split, docs.genre))
    train_authors = set(docs.author[docs.split == "train"])
    for split in ("validation", "test"):
        unseen = set(docs.author[docs.split == split]) - train_authors
        if unseen:
            print(f"WARNING: {len(unseen)} author(s) of '{split}' have no training documents.")
    n_splits = docs.groupby("genre")["split"].nunique()
    shared = list(n_splits[n_splits > 1].index)
    if shared:
        print(f"WARNING: genre(s) {shared} appear in more than one split: the genre-shift design is "
              f"violated and per-genre centering would mix documents of different splits.")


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
    if eval_split in train_splits:
        raise ValueError(f"evaluation split '{eval_split}' is among the training splits {list(train_splits)}")
    split = docs.split.to_numpy()
    authors = docs.author.to_numpy()
    tr = np.isin(split[chunk_doc], list(train_splits))  # chunk-level masks
    ev = split[chunk_doc] == eval_split

    clf = make_classifier(cfg, p)
    clf.fit(x[tr], authors[chunk_doc[tr]])
    return evaluate(clf, x[ev], chunk_doc[ev], authors)


def condition_name(p, axes):
    """Name of an ablation condition, e.g. 'mask_mode-none__center-0'."""
    return "__".join(f"{k}-{int(p[k]) if isinstance(p[k], (bool, np.bool_)) else p[k]}" for k in axes)


def to_bool(value):
    """bool() of a table value; also correct for the strings "True"/"False" read from a CSV."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    return bool(value)


def clean_params(rec):
    """Hyperparameters of a table row, with plain Python types (values read from CSV are numpy/str)."""
    p = {k: rec[k] for k in PARAM_KEYS}
    for k in BOOL_KEYS:
        p[k] = to_bool(p[k])
    p["chunk_size"], p["C"] = int(p["chunk_size"]), float(p["C"])
    for k in ("mask_mode", "pooling", "layer_group"):
        p[k] = str(p[k])
    return p


def fmt(p):
    return " ".join(f"{k}={p[k]}" for k in PARAM_KEYS)


def fmt_time(seconds):
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"


def rank(table):
    """Sort a results table from best to worst (VL macro-F1, then doc accuracy, then chunk accuracy)."""
    return table.sort_values(RANK_KEYS, ascending=False, kind="stable")


# --------------------------------------------------------------------------
# Mode 0: build the caches and stop
# --------------------------------------------------------------------------
def build_cache(cfg):
    """Create every embedding cache the grid needs, then stop (no SVM is trained).

    Needed: one BERT run for every (mask_mode, chunk_size); it writes both `_mean` and `_cls` files and
    all layer groups. `center`, `scale_by_genre`, `l2_normalize` and `C` need no BERT run.
    Up-to-date files are skipped.
    """
    check_consistency(cfg)
    g = cfg.grid
    n_runs, k = len(g["mask_mode"]) * len(g["chunk_size"]), 0
    first_group = next(iter(cfg.layer_groups))
    for mask_mode in g["mask_mode"]:
        docs = read_documents(cfg, mask_mode)
        for chunk_size in g["chunk_size"]:
            k += 1
            print(f"[cache {k}/{n_runs}] mask_mode={mask_mode} chunk_size={chunk_size}")
            for pooling in POOLINGS:                      # the first call builds both, the next ones only check
                get_embeddings(cfg, docs, chunk_size, mask_mode, pooling, first_group)
    print(f"\nCache ready in '{cfg.cache_dir}/': `python run.py search` will now only train SVMs.")


# --------------------------------------------------------------------------
# Mode 1: hyperparameter search (TR -> VL)
# --------------------------------------------------------------------------
def search(cfg):
    check_consistency(cfg)
    rows, docs, cur_mode = [], None, None
    total, t0 = sum(1 for _ in cfg.grid_points()), time.time()
    print(f"Grid search: {total} combinations")
    # consecutive points with the same feature-level values share the same X: build it once
    for feat, group in itertools.groupby(cfg.grid_points(), key=lambda p: tuple(p[k] for k in FEATURE_KEYS)):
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
            eta = elapsed / done * (total - done)         # rough estimate
            print(f"[{done}/{total} | {fmt_time(elapsed)} | ETA {fmt_time(eta)}] {fmt(p)} -> "
                  f"chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | "
                  f"doc macro-F1 {m['doc_macro_f1']:.3f}")
        os.makedirs(cfg.output_dir, exist_ok=True)       # progress is never lost if the run is interrupted
        pd.DataFrame(rows).to_csv(os.path.join(cfg.output_dir, "search_partial.csv"), index=False)

    table = rank(pd.DataFrame(rows))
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
    table = rank(table)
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
    """Row with the best VL ranking (doc_macro_f1, doc_acc, chunk_acc) for each condition.

    A condition is one combination of the values of `cfg.condition_axes`; every other
    hyperparameter is tuned inside it.
    """
    return rank(table).groupby(list(cfg.condition_axes), sort=True).head(1).sort_values(
        list(cfg.condition_axes)).reset_index(drop=True)


def evaluate_conditions(cfg, best, train_splits, eval_split, tag, mcnemar=True):
    """Train each condition with its best hyperparameters and evaluate it on `eval_split`.

    Writes (tag = "val" or "test"): <tag>_results.csv, <tag>_confusion_<condition>.csv
    and, if `mcnemar`, <tag>_mcnemar.csv
    """
    print(f"\n=== {tag.upper()}: train on {list(train_splits)} -> evaluate on '{eval_split}' ===")
    axes = cfg.condition_axes
    os.makedirs(cfg.output_dir, exist_ok=True)
    results, correct, docs, cur_mode = [], {}, None, None
    for rec in sorted(best.to_dict("records"), key=lambda r: str(r["mask_mode"])):   # one read per mask_mode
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
    check_consistency(cfg)
    # keep_default_na=False: the string "none" (mask_mode) must not become NaN
    table = pd.read_csv(path, keep_default_na=False)
    best = best_per_condition(cfg, table)             # hyperparameters chosen on VL
    evaluate_conditions(cfg, best, list(cfg.final_train_splits), "test", "test")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen BERT + linear SVM for authorship attribution")
    parser.add_argument("mode", choices=["cache", "search", "test", "merge"])
    parser.add_argument("--masked-root", help="masked_dataset folder (default: Config.masked_root)")
    parser.add_argument("--layer-group", help="restrict the grid to one layer group (to split `search` across computers)")
    parser.add_argument("--output-dir", help="results folder (default: Config.output_dir)")
    parser.add_argument("--from-dirs", nargs="+", help="merge mode: output folders to join")
    parser.add_argument("--refit-on-val", action="store_true",
                        help="test mode: train the final model on TR + VL instead of TR only")
    args = parser.parse_args()

    cfg = Config()
    if args.masked_root:
        cfg.masked_root = args.masked_root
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
