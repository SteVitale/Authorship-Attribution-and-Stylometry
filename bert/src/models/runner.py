"""Shared orchestration engine for both tracks:
  - `run_frozen_bert.py`  (Stefano: encoder_mode="frozen")
  - `run_tuned_bertaa.py` (Matthew: encoder_mode="lora")

Ensures identical dataset checks, leakage assertions, feature construction, SVM training,
model selection, confusion matrices, per-author reports, and exact McNemar tests.
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.config.config import FEATURE_KEYS, PARAM_KEYS, POOLINGS
from src.data.data import check_consistency, read_documents
from src.features.features import get_svm_train_mask, make_features
from src.metrics.metrics import (
    confusion_df,
    evaluate,
    format_eval_block,
    mcnemar_exact,
)
from src.models.frozen_embed import get_frozen_embeddings
from src.models.lora_embed import (
    assign_lora_subsplit,
    get_lora_embeddings,
    train_lora_encoder,
)

BOOL_KEYS = ("center", "scale_by_genre", "l2_normalize")

# [STEFANO] Primary ranking on VL: document macro-F1 -> document accuracy -> chunk accuracy
RANK_KEYS_STEFANO = ["doc_macro_f1", "doc_acc", "chunk_acc"]
# [MATTHEW] Alternative ranking on VL: balanced (macro) accuracy
RANK_KEYS_MATTHEW = ["doc_macro_acc", "chunk_macro_acc", "doc_macro_f1"]


# --------------------------------------------------------------------------
# Dataset & Leakage Checks (Stefano's describe + Matthew's check_no_leakage)
# --------------------------------------------------------------------------
def describe(docs: pd.DataFrame, cfg) -> None:
    """Print split/genre breakdown and verify zero book-level leakage across splits."""
    print(f"\n[{cfg.encoder_mode.upper()}] {len(docs)} documents, {docs.author.nunique()} authors")
    print(pd.crosstab(docs.split, docs.genre))

    # [MATTHEW] Verify disjoint doc_ids across train / validation / test
    by_split = {s: set(docs.doc_id[docs.split == s]) for s in docs.split.unique()}
    for s1, s2 in itertools.combinations(sorted(by_split), 2):
        overlap = by_split[s1] & by_split[s2]
        if overlap:
            raise ValueError(f"LEAKAGE: {len(overlap)} doc_id(s) shared between '{s1}' and '{s2}': {sorted(overlap)[:5]}")

    # [STEFANO] Unseen authors & genre-shift checks
    train_authors = set(docs.author[docs.split == "train"])
    for split in ("validation", "test"):
        unseen = set(docs.author[docs.split == split]) - train_authors
        if unseen:
            print(f"WARNING: {len(unseen)} author(s) of '{split}' have no training documents.")

    n_splits = docs.groupby("genre")["split"].nunique()
    shared = list(n_splits[n_splits > 1].index)
    if shared:
        print(
            f"WARNING: genre(s) {shared} appear in more than one split: the genre-shift design is "
            f"violated and per-genre centering would mix documents of different splits."
        )

    # [MATTHEW] Book-level subsplit summary for LoRA vs SVM
    if cfg.encoder_mode == "lora":
        enc_mask, svm_mask = assign_lora_subsplit(docs, cfg.lora_svm_ratio, seed=cfg.seed)
        both = int(np.sum(enc_mask & svm_mask))
        print(
            f"[LoRA subsplit | lora_svm_ratio={cfg.lora_svm_ratio}] "
            f"train books -> LoRA encoder: {int(enc_mask.sum())} | SVM head: {int(svm_mask.sum())} "
            f"(overlap: {both} books)"
        )


# --------------------------------------------------------------------------
# Classifier & Train/Eval Step (Stefano's LinearSVC + Matthew's SVC kernels)
# --------------------------------------------------------------------------
def make_classifier(cfg, p: dict):
    """Build the downstream SVM pipeline.

    - [STEFANO] standardize=True:  StandardScaler (fit on train chunks) -> optional L2 Normalizer -> SVM.
    - [MATTHEW] standardize=False: L2 norm already applied in `make_features()` -> SVM directly.
    """
    steps = []
    if cfg.standardize:
        steps.append(StandardScaler())
        if p["l2_normalize"]:
            steps.append(Normalizer(norm="l2"))

    if cfg.svm_kernel == "linear":
        clf = LinearSVC(
            C=p["C"],
            class_weight="balanced",
            dual="auto",
            tol=cfg.svm_tol,
            max_iter=cfg.svm_max_iter,
            random_state=cfg.seed,
        )
    else:
        # [MATTHEW] Non-linear kernels ('rbf', 'poly') from svm_head.py
        clf = SVC(
            C=p["C"],
            kernel=cfg.svm_kernel,
            gamma="scale",
            class_weight="balanced",
            decision_function_shape="ovr",
            tol=cfg.svm_tol,
            max_iter=cfg.svm_max_iter,
            random_state=cfg.seed,
        )
    steps.append(clf)
    return make_pipeline(*steps)


def train_and_evaluate(cfg, docs: pd.DataFrame, x: np.ndarray, chunk_doc: np.ndarray, p: dict, train_splits, eval_split: str):
    """Train the SVM on `train_splits` (respecting `lora_svm_ratio` when active) and score `eval_split`."""
    if eval_split in train_splits:
        raise ValueError(f"evaluation split '{eval_split}' is among the training splits {list(train_splits)}")

    authors = docs.author.to_numpy()
    tr = get_svm_train_mask(cfg, docs, chunk_doc, train_splits)
    ev = docs.split.to_numpy()[chunk_doc] == eval_split

    clf = make_classifier(cfg, p)
    clf.fit(x[tr], authors[chunk_doc[tr]])
    return evaluate(clf, x[ev], chunk_doc[ev], authors)


# --------------------------------------------------------------------------
# Formatting, Parameter Parsing & Ranking Helpers
# --------------------------------------------------------------------------
def condition_name(p: dict, axes: tuple) -> str:
    """Name of an ablation condition, e.g. 'mask_mode-none__center-0__layer_group-last'."""
    return "__".join(f"{k}-{int(p[k]) if isinstance(p[k], (bool, np.bool_)) else p[k]}" for k in axes)


def to_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    return bool(value)


def clean_params(rec: dict) -> dict:
    p = {k: rec[k] for k in PARAM_KEYS}
    for k in BOOL_KEYS:
        p[k] = to_bool(p[k])
    p["chunk_size"], p["C"] = int(p["chunk_size"]), float(p["C"])
    for k in ("mask_mode", "pooling", "layer_group"):
        p[k] = str(p[k])
    return p


def fmt(p: dict) -> str:
    return " ".join(f"{k}={p[k]}" for k in PARAM_KEYS)


def fmt_time(seconds: float) -> str:
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"


def get_rank_keys(rank_by: str = "stefano") -> list[str]:
    if rank_by == "stefano":
        return RANK_KEYS_STEFANO
    if rank_by == "matthew":
        return RANK_KEYS_MATTHEW
    raise ValueError(f"Unknown rank_by='{rank_by}' (choose 'stefano' or 'matthew')")


def rank(table: pd.DataFrame, rank_by: str = "stefano") -> pd.DataFrame:
    return table.sort_values(get_rank_keys(rank_by), ascending=False, kind="stable")


def best_per_condition(cfg, table: pd.DataFrame, rank_by: str = "stefano") -> pd.DataFrame:
    return (
        rank(table, rank_by=rank_by)
        .groupby(list(cfg.condition_axes), sort=True)
        .head(1)
        .sort_values(list(cfg.condition_axes))
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# Stage 1 (LoRA only): Fine-tune LoRA adapters across the encoder grid
# --------------------------------------------------------------------------
def train_lora_grid(cfg, force: bool = False) -> None:
    """[MATTHEW] Stage 1: Fine-tune LoRA adapters for every (mask_mode, chunk_size, layer_group) in `cfg.grid`."""
    if cfg.encoder_mode != "lora":
        raise ValueError("train_lora_grid requires cfg.encoder_mode == 'lora'")
    check_consistency(cfg)
    g = cfg.grid
    combos = list(itertools.product(g["mask_mode"], g["chunk_size"], g["layer_group"]))
    print(f"LoRA Stage 1 fine-tuning: {len(combos)} encoder configurations")

    docs, cur_mode = None, None
    t0 = time.time()
    for idx, (mask_mode, chunk_size, layer_group) in enumerate(combos, start=1):
        if mask_mode != cur_mode:
            docs, cur_mode = read_documents(cfg, mask_mode), mask_mode
            if idx == 1:
                describe(docs, cfg)
        print(f"\n[train-lora {idx}/{len(combos)}] mask_mode={mask_mode} chunk_size={chunk_size} layer_group={layer_group}")
        train_lora_encoder(cfg, docs, mask_mode, chunk_size, layer_group, force=force)
    print(f"\nAll {len(combos)} LoRA checkpoints ready in '{cfg.checkpoints_dir}/' ({fmt_time(time.time() - t0)}).")


# --------------------------------------------------------------------------
# Mode 0: Build embedding caches and stop
# --------------------------------------------------------------------------
def build_cache(cfg) -> None:
    """Create every embedding cache the grid needs, then stop (no SVM is trained)."""
    check_consistency(cfg)
    g = cfg.grid

    if cfg.encoder_mode == "frozen":
        n_runs, k = len(g["mask_mode"]) * len(g["chunk_size"]), 0
        first_group = next(iter(cfg.layer_groups))
        for mask_mode in g["mask_mode"]:
            docs = read_documents(cfg, mask_mode)
            for chunk_size in g["chunk_size"]:
                k += 1
                print(f"[cache {k}/{n_runs} | frozen] mask_mode={mask_mode} chunk_size={chunk_size}")
                for pooling in POOLINGS:
                    get_frozen_embeddings(cfg, docs, chunk_size, mask_mode, pooling, first_group)
    else:
        combos = list(itertools.product(g["mask_mode"], g["chunk_size"], g["layer_group"]))
        docs, cur_mode = None, None
        for k, (mask_mode, chunk_size, layer_group) in enumerate(combos, start=1):
            if mask_mode != cur_mode:
                docs, cur_mode = read_documents(cfg, mask_mode), mask_mode
            print(f"[cache {k}/{len(combos)} | lora] mask_mode={mask_mode} chunk_size={chunk_size} layer_group={layer_group}")
            for pooling in POOLINGS:
                get_lora_embeddings(cfg, docs, chunk_size, mask_mode, pooling, layer_group)

    print(f"\nCache ready in '{cfg.cache_dir}/{cfg.encoder_mode}/'.")


# --------------------------------------------------------------------------
# Mode 1: Hyperparameter search (TR -> VL)
# --------------------------------------------------------------------------
def search(cfg, rank_by: str = "stefano") -> None:
    check_consistency(cfg)
    rows, docs, cur_mode = [], None, None
    total, t0 = sum(1 for _ in cfg.grid_points()), time.time()
    print(f"Grid search [{cfg.encoder_mode.upper()}]: {total} combinations (ranking by '{rank_by}')")

    for feat, group in itertools.groupby(cfg.grid_points(), key=lambda p: tuple(p[k] for k in FEATURE_KEYS)):
        fp = dict(zip(FEATURE_KEYS, feat))
        if fp["mask_mode"] != cur_mode:
            docs, cur_mode = read_documents(cfg, fp["mask_mode"]), fp["mask_mode"]
            if not rows:
                describe(docs, cfg)
        x, chunk_doc = make_features(cfg, docs, fp)
        for p in group:
            m, *_ = train_and_evaluate(cfg, docs, x, chunk_doc, p, ["train"], "validation")
            rows.append({
                "encoder_mode": cfg.encoder_mode,
                "model_name": cfg.model_name,
                "svm_kernel": cfg.svm_kernel,
                "standardize": cfg.standardize,
                "lora_svm_ratio": cfg.lora_svm_ratio if cfg.encoder_mode == "lora" else 0.0,
                **p,
                **m,
            })
            done, elapsed = len(rows), time.time() - t0
            eta = elapsed / done * (total - done)
            print(
                f"[{done}/{total} | {fmt_time(elapsed)} | ETA {fmt_time(eta)}] {fmt(p)} -> "
                f"doc macro-F1 {m['doc_macro_f1']:.3f} | doc acc {m['doc_acc']:.3f} | "
                f"doc macro-acc {m['doc_macro_acc']:.3f} | chunk acc {m['chunk_acc']:.3f}"
            )
        os.makedirs(cfg.output_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(cfg.output_dir, "search_partial.csv"), index=False)

    table = rank(pd.DataFrame(rows), rank_by=rank_by)
    os.makedirs(cfg.output_dir, exist_ok=True)
    table.to_csv(os.path.join(cfg.output_dir, "search_results.csv"), index=False)

    best = best_per_condition(cfg, table, rank_by=rank_by)
    print(f"\nBest setting per condition on VL [{cfg.encoder_mode.upper()}]:")
    print(best.to_string(index=False))

    evaluate_conditions(cfg, best, ["train"], "validation", "val", mcnemar=False)


def merge(cfg, dirs: list[str], rank_by: str = "stefano") -> None:
    """Join the search_results.csv of several runs (e.g. split across GPUs / layer groups)."""
    tables = [pd.read_csv(os.path.join(d, "search_results.csv"), keep_default_na=False) for d in dirs]
    table = pd.concat(tables, ignore_index=True).drop_duplicates(subset=list(PARAM_KEYS))
    table = rank(table, rank_by=rank_by)
    os.makedirs(cfg.output_dir, exist_ok=True)
    table.to_csv(os.path.join(cfg.output_dir, "search_results.csv"), index=False)
    print(f"Merged {len(table)} combinations from {len(dirs)} folders -> {cfg.output_dir}/search_results.csv")
    best = best_per_condition(cfg, table, rank_by=rank_by)
    print(best.to_string(index=False))
    evaluate_conditions(cfg, best, ["train"], "validation", "val", mcnemar=False)


# --------------------------------------------------------------------------
# Detailed evaluation per condition: confusion matrix, report & McNemar
# --------------------------------------------------------------------------
def evaluate_conditions(cfg, best: pd.DataFrame, train_splits: list[str], eval_split: str, tag: str, mcnemar: bool = True) -> None:
    print(f"\n=== {tag.upper()} [{cfg.encoder_mode.upper()}]: train on {list(train_splits)} -> evaluate on '{eval_split}' ===")
    axes = cfg.condition_axes
    os.makedirs(cfg.output_dir, exist_ok=True)

    results, correct, pred_rows, docs, cur_mode = [], {}, [], None, None
    for rec in sorted(best.to_dict("records"), key=lambda r: str(r["mask_mode"])):
        p = clean_params(rec)
        name = condition_name(p, axes)
        if p["mask_mode"] != cur_mode:
            docs, cur_mode = read_documents(cfg, p["mask_mode"]), p["mask_mode"]

        x, chunk_doc = make_features(cfg, docs, p)
        m, ev_docs, doc_true, doc_pred = train_and_evaluate(cfg, docs, x, chunk_doc, p, train_splits, eval_split)
        results.append({
            "encoder_mode": cfg.encoder_mode,
            "model_name": cfg.model_name,
            "svm_kernel": cfg.svm_kernel,
            "standardize": cfg.standardize,
            "condition": name,
            **p,
            **m,
        })
        print(
            f"{name} | {fmt(p)} -> doc macro-F1 {m['doc_macro_f1']:.3f} | "
            f"doc acc {m['doc_acc']:.3f} | doc macro-acc {m['doc_macro_acc']:.3f} | chunk acc {m['chunk_acc']:.3f}"
        )

        authors = sorted(docs.author.unique())
        confusion_df(doc_true, doc_pred, authors).to_csv(
            os.path.join(cfg.output_dir, f"{tag}_confusion_{name}.csv")
        )

        # [MATTHEW] Detailed text log with per-author classification report
        report_txt = (
            f"=== {tag.upper()} CONDITION REPORT [{cfg.encoder_mode.upper()}] ===\n"
            f"Condition: {name}\n"
            f"Model: {cfg.model_name} | Kernel: {cfg.svm_kernel} | Standardize: {cfg.standardize}\n"
            f"Params: {fmt(p)}\n\n"
            + format_eval_block(f"{eval_split.upper()} ({name})", m, doc_true, doc_pred, authors=authors)
        )
        with open(os.path.join(cfg.output_dir, f"{tag}_report_{name}.txt"), "w", encoding="utf-8") as f:
            f.write(report_txt)

        ev_doc_ids = docs.doc_id.to_numpy()[ev_docs]
        correct[name] = pd.Series(doc_true == doc_pred, index=ev_doc_ids)
        for did, yt, yp in zip(ev_doc_ids, doc_true, doc_pred):
            pred_rows.append({"condition": name, "doc_id": did, "true_author": yt, "pred_author": yp, "correct": bool(yt == yp)})

    pd.DataFrame(results).to_csv(os.path.join(cfg.output_dir, f"{tag}_results.csv"), index=False)
    pd.DataFrame(pred_rows).to_csv(os.path.join(cfg.output_dir, f"{tag}_doc_predictions.csv"), index=False)

    if not mcnemar:
        return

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
        rows.append({
            "A": base,
            "B": name,
            "n_docs": len(both),
            "A_right_B_wrong": b,
            "A_wrong_B_right": c,
            "p_value": p_value,
        })
    mc = pd.DataFrame(rows)
    mc.to_csv(os.path.join(cfg.output_dir, f"{tag}_mcnemar.csv"), index=False)
    print(f"\nMcNemar (exact, document level, {eval_split}), baseline vs other conditions:")
    print(mc.to_string(index=False))


# --------------------------------------------------------------------------
# Mode 2: Final evaluation (TR [+ VL] -> TS) + optional cross-track McNemar
# --------------------------------------------------------------------------
def test(cfg, rank_by: str = "stefano", compare_predictions_csv: str | None = None) -> None:
    path = os.path.join(cfg.output_dir, "search_results.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run `search` first.")
    check_consistency(cfg)
    table = pd.read_csv(path, keep_default_na=False)
    best = best_per_condition(cfg, table, rank_by=rank_by)
    evaluate_conditions(cfg, best, list(cfg.final_train_splits), "test", "test", mcnemar=True)

    # Optional head-to-head McNemar test between two tracks (e.g. frozen vs lora) on the exact same test books
    if compare_predictions_csv:
        if not os.path.exists(compare_predictions_csv):
            raise FileNotFoundError(f"Comparison file not found: {compare_predictions_csv}")
        cur_preds = pd.read_csv(os.path.join(cfg.output_dir, "test_doc_predictions.csv"))
        other_preds = pd.read_csv(compare_predictions_csv)
        comp_rows = []
        for cond in sorted(set(cur_preds["condition"]) & set(other_preds["condition"])):
            a = other_preds[other_preds["condition"] == cond].set_index("doc_id")["correct"]
            b = cur_preds[cur_preds["condition"] == cond].set_index("doc_id")["correct"]
            both = pd.concat([a, b], axis=1, join="inner").to_numpy(dtype=bool)
            n_b, n_c, p_val = mcnemar_exact(both[:, 0], both[:, 1])
            comp_rows.append({
                "condition": cond,
                "n_docs": len(both),
                "other_right_current_wrong": n_b,
                "other_wrong_current_right": n_c,
                "p_value": p_val,
            })
        comp_df = pd.DataFrame(comp_rows)
        out_comp = os.path.join(cfg.output_dir, "test_mcnemar_vs_other_track.csv")
        comp_df.to_csv(out_comp, index=False)
        print(f"\nCross-track McNemar (other track vs {cfg.encoder_mode}) -> {out_comp}:")
        print(comp_df.to_string(index=False))