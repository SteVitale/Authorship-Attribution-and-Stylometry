"""Random search (or full grid search) with k-fold cross-validation."""
import itertools
import os
import random

import pandas as pd

from common.config import Config
from training.cross_val import cross_validate

SELECTION_METRIC = "doc_macro_f1_mean"  # the winner has the highest value


def make_trials(space: dict, n_trials, seed: int) -> list:
    """All combinations of the space, shuffled. Keep n_trials (None = all)."""
    combos = [dict(zip(space, values))
              for values in itertools.product(*space.values())]
    random.Random(seed).shuffle(combos)
    return combos if n_trials is None else combos[:n_trials]


def run_search(cfg: Config, embeddings: dict, doc_labels, folds: list,
               num_classes: int, device, out_dir: str):
    """Cross-validate every trial. Returns (best params, results table)."""
    trials = make_trials(cfg.search_space, cfg.n_trials, cfg.seed)
    results = []
    for i, params in enumerate(trials, start=1):
        scores = cross_validate(params, cfg, embeddings[params["chunk_size"]],
                                doc_labels, folds, num_classes, device)
        results.append({**params, **scores})
        print(f"[{i}/{len(trials)}] {params} -> "
              f"doc macro-F1 {scores['doc_macro_f1_mean']:.4f} "
              f"(+/- {scores['doc_macro_f1_std']:.4f})")

    table = pd.DataFrame(results).sort_values(SELECTION_METRIC, ascending=False)
    table.to_csv(os.path.join(out_dir, "search_results.csv"), index=False)

    best_idx = max(range(len(results)), key=lambda i: results[i][SELECTION_METRIC])
    return trials[best_idx], table
