"""Evaluation reports shared by every model: confusion matrices, exact McNemar, per-condition CSVs.

The file names and columns are the same as those written by FrozenBert.evaluate, so the outputs of the
different models can be put side by side (see bert/analysis/compare_models.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix


def confusion_df(doc_true: np.ndarray, doc_pred: np.ndarray, authors: list) -> pd.DataFrame:
    cm = confusion_matrix(doc_true, doc_pred, labels=authors)
    return pd.DataFrame(cm, index=authors, columns=authors)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar: b = A right & B wrong, c = A wrong & B right, two-sided binomial p-value."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5).pvalue)


def condition_name(p: dict, axes) -> str:
    return "__".join(f"{k}-{int(p[k]) if isinstance(p[k], (bool, np.bool_)) else p[k]}" for k in axes)


def write_reports(out_dir, tag: str, split: str, per_condition: dict, authors: list, baseline_name: str | None) -> pd.DataFrame:
    """Write `{tag}_results.csv`, `{tag}_confusion_<cond>.csv`, `{tag}_predictions_<cond>.csv`, `{tag}_mcnemar.csv`.

    `per_condition[name]` = dict(params, metrics, doc_ids, doc_true, doc_pred).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, correct = [], {}
    for name, r in per_condition.items():
        m = r["metrics"]
        rows.append({"condition": name, **r["params"], **m})
        print(f"{name} | chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | doc macro-F1 {m['doc_macro_f1']:.3f}")
        confusion_df(r["doc_true"], r["doc_pred"], authors).to_csv(out_dir / f"{tag}_confusion_{name}.csv")
        pd.DataFrame({"doc_id": r["doc_ids"], "true_author": r["doc_true"], "pred_author": r["doc_pred"]}).to_csv(
            out_dir / f"{tag}_predictions_{name}.csv", index=False)
        correct[name] = pd.Series(np.asarray(r["doc_true"]) == np.asarray(r["doc_pred"]), index=np.asarray(r["doc_ids"]))

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / f"{tag}_results.csv", index=False)

    if baseline_name in correct:
        mc_rows = []
        for name, flags in correct.items():
            if name == baseline_name:
                continue
            both = pd.concat([correct[baseline_name], flags], axis=1, join="inner").to_numpy(dtype=bool)
            b, c, p_value = mcnemar_exact(both[:, 0], both[:, 1])
            mc_rows.append({"A": baseline_name, "B": name, "n_docs": len(both),
                            "A_right_B_wrong": b, "A_wrong_B_right": c, "p_value": p_value})
        mc_df = pd.DataFrame(mc_rows)
        mc_df.to_csv(out_dir / f"{tag}_mcnemar.csv", index=False)
        print(f"\nMcNemar (exact, document level, {split}), baseline vs other conditions:")
        print(mc_df.to_string(index=False))
    return summary
