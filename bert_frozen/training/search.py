"""Coarse-to-fine hyperparameter search with cross-validation."""
import itertools
import os
import random

import pandas as pd

from common.config import Config
from training.cross_val import cross_validate


def _dict_combinations(space: dict) -> list:
    """All combinations of the space, without duplicates."""
    out, seen = [], set()
    for values in itertools.product(*space.values()):
        c = dict(zip(space, values))
        if c.get("n_hidden_layers") == 0:           # linear head: hidden_dim and dropout are not used
            c["hidden_dim"], c["dropout"] = space["hidden_dim"][0], space["dropout"][0]
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def make_coarse_trials(space: dict, n_trials: int, seed: int) -> list:
    """Random sample of hyperparameter combinations for Stage 1."""
    combos = _dict_combinations(space)
    random.Random(seed).shuffle(combos)
    return combos if n_trials is None else combos[:n_trials]


def build_fine_grid(top_trials: list, full_space: dict, seen_trials: list,
                    max_trials: int, seed: int) -> list:
    """Grid built from the values of the top-K coarse trials (Stage 2), capped."""
    # chunk_size is locked to the best trial; the others use the values seen in the top-K
    fine_space = {"chunk_size": [top_trials[0]["chunk_size"]]}
    for key in full_space:
        if key != "chunk_size":
            fine_space[key] = sorted({t[key] for t in top_trials})

    seen = {tuple(sorted(d.items())) for d in seen_trials}
    candidates = [c for c in _dict_combinations(fine_space)
                  if tuple(sorted(c.items())) not in seen]
    random.Random(seed).shuffle(candidates)
    return candidates[:max_trials]


def _run_trials(trials, stage, cfg, embeddings, info, folds, device, results):
    for i, params in enumerate(trials, start=1):
        s = cross_validate(params, cfg, embeddings[params["chunk_size"]],
                           info, folds, device)
        # Higher is better, whatever the metric
        if cfg.selection_metric == "doc_nll":
            s["select_score"] = -s["doc_nll_mean"]
        elif cfg.selection_metric == "val_loss":
            s["select_score"] = -s["val_loss_mean"]
        else:
            s["select_score"] = s["doc_macro_f1_mean"]
        results.append({"stage": stage, **params, **s})
        print(f"[{stage} {i}/{len(trials)}] {params} (stop ep ~{s['best_epochs_mean']}) -> "
              f"doc NLL {s['doc_nll_mean']:.4f} | val loss {s['val_loss_mean']:.4f} | "
              f"doc acc {s['doc_accuracy_mean']:.3f} | "
              f"doc macro-F1 {s['doc_macro_f1_mean']:.4f} (+/- {s['doc_macro_f1_std']:.4f})")


def run_search(cfg: Config, embeddings: dict, info, folds: list, device, out_dir: str):
    """Run coarse random search followed by fine grid search."""
    results = []
    coarse = make_coarse_trials(cfg.search_space, cfg.n_trials, cfg.seed)
    print(f"\n--- Stage 1: Coarse random search ({len(coarse)} trials) ---")
    _run_trials(coarse, "coarse", cfg, embeddings, info, folds, device, results)

    if cfg.enable_fine_search and cfg.n_trials is not None:
        ranked = sorted(results, key=lambda r: r["select_score"], reverse=True)
        top_k = [{k: r[k] for k in cfg.search_space} for r in ranked[:cfg.top_k_fine]]
        fine = build_fine_grid(top_k, cfg.search_space, coarse,
                               cfg.max_fine_trials, cfg.seed)
        if fine:
            print(f"\n--- Stage 2: Fine grid search ({len(fine)} new combinations) ---")
            _run_trials(fine, "fine", cfg, embeddings, info, folds, device, results)

    table = pd.DataFrame(results).sort_values("select_score", ascending=False)
    table.to_csv(os.path.join(out_dir, "search_results.csv"), index=False)

    best_row = table.iloc[0].to_dict()
    best = {k: (v.item() if hasattr(v, "item") else v)
            for k, v in ((k, best_row[k]) for k in cfg.search_space)}
    # Final retraining uses the mean epoch at which early stopping picked the weights
    best["epochs"] = max(1, int(best_row["best_epochs_mean"]))
    return best, table