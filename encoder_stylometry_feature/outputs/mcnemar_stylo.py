#!/usr/bin/env python3
"""
Compute exact two-sided McNemar tests (with Holm-Bonferroni correction)
comparing the best validation-selected stylometric model against the
remaining eight stylometric models on the 72 test books.

Place and run inside: encoder_stylometry_feature/outputs/
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

MODELS = [
    "basic_stats",
    "lexical_stats",
    "punctuation",
    "function_words",
    "word_bigram",
    "char_2gram",
    "char_3gram",
    "char_4gram",
    "char_5gram",
]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjustment for multiple hypothesis testing."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_idx] = val
        prev = val
    return adj


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    records: dict[str, dict] = {}
    ref_doc_ids: list[str] | None = None

    for model in MODELS:
        mdir = base_dir / model
        test_csv = mdir / f"{model}_test.csv"
        if not test_csv.exists():
            print(f"[SKIP] Missing file: {test_csv}")
            continue

        # 1. Read <model>_test.csv and select the row with highest validation doc accuracy
        test_summary = pd.read_csv(test_csv)
        test_summary = test_summary.sort_values(
            by=["val_doc_acc", "val_chunk_acc", "val_doc_macro_f1"],
            ascending=False,
        ).reset_index(drop=True)
        row = test_summary.iloc[0]

        mask_val = str(row["mask_mode"]).strip()
        norm_int = 1 if bool(row["normalize"]) else 0
        count_type = str(row["count_type"]).strip() if "count_type" in row else "N/A"
        c_val = float(row["C"])
        vl_acc = float(row["val_doc_acc"])
        vl_chunk = float(row["val_chunk_acc"])
        ts_acc_csv = float(row["test_doc_acc"])

        # 2. Load the matching document-level test predictions file
        pred_csv = mdir / f"test_predictions_{model}_{mask_val}_norm{norm_int}_seed42.csv"
        if not pred_csv.exists():
            raise FileNotFoundError(f"Missing predictions file: {pred_csv}")

        preds_df = pd.read_csv(pred_csv).sort_values("doc_id").reset_index(drop=True)

        # Verify exact document alignment across all models
        doc_ids = preds_df["doc_id"].astype(str).tolist()
        if ref_doc_ids is None:
            ref_doc_ids = doc_ids
        elif doc_ids != ref_doc_ids:
            raise ValueError(f"Document ID mismatch between {model} and reference model.")

        correct = (
            preds_df["true_author"].astype(str) == preds_df["pred_author"].astype(str)
        ).to_numpy()
        ts_acc_calc = float(correct.mean())

        if not np.isclose(ts_acc_csv, ts_acc_calc, atol=1e-4):
            print(
                f"[WARN] {model}: test_doc_acc in summary ({ts_acc_csv:.4f}) "
                f"differs from predictions ({ts_acc_calc:.4f})"
            )

        records[model] = {
            "mask": mask_val,
            "count_type": count_type,
            "norm": norm_int,
            "C": c_val,
            "vl_acc": vl_acc,
            "vl_chunk": vl_chunk,
            "ts_acc": ts_acc_calc,
            "n_correct": int(correct.sum()),
            "n_total": len(correct),
            "correct_vec": correct,
        }

    if len(records) < 2:
        raise RuntimeError("Need at least two models to run pairwise McNemar tests.")

    # Rank models by Validation Document Accuracy (tie-break: Validation Chunk Accuracy)
    ranked = sorted(
        records.items(),
        key=lambda kv: (kv[1]["vl_acc"], kv[1]["vl_chunk"]),
        reverse=True,
    )

    print("\n=== VALIDATION-SELECTED CONFIGURATIONS (RANKED BY VL DOC ACC) ===")
    for m, r in ranked:
        print(
            f"{m:16s} | mask={r['mask']:7s} | type={r['count_type']:7s} | "
            f"norm={r['norm']} | C={r['C']:<6g} | "
            f"VL_acc={r['vl_acc']:.3f} (chunk={r['vl_chunk']:.3f}) | "
            f"TS_acc={r['ts_acc']:.3f} ({r['n_correct']}/{r['n_total']})"
        )

    # Compare the top validation-selected model against the remaining 8 models
    best_name, best_rec = ranked[0]
    comparisons = []
    for other_name, other_rec in ranked[1:]:
        a = best_rec["correct_vec"]
        b = other_rec["correct_vec"]
        n10 = int(np.sum(a & ~b))  # best model correct, other wrong
        n01 = int(np.sum(~a & b))  # best model wrong, other correct
        n_disc = n10 + n01
        p_raw = (
            float(binomtest(min(n10, n01), n_disc, p=0.5, alternative="two-sided").pvalue)
            if n_disc > 0
            else 1.0
        )
        delta_pp = (best_rec["ts_acc"] - other_rec["ts_acc"]) * 100.0
        comparisons.append({
            "other": other_name,
            "delta_pp": delta_pp,
            "n10": n10,
            "n01": n01,
            "p_raw": p_raw,
        })

    p_adj = holm_bonferroni([c["p_raw"] for c in comparisons])
    for c, pa in zip(comparisons, p_adj):
        c["p_holm"] = pa

    print(f"\n=== EXACT MCNEMAR TEST: {best_name} (Best on VL) vs. Others ===")
    print(f"{'Comparison':34s} | {'ΔAcc':>7s} | {'n10/n01':>8s} | {'p_raw':>8s} | {'p_holm':>8s}")
    print("-" * 78)
    for c in comparisons:
        sig = "*" if c["p_holm"] < 0.05 else ""
        print(
            f"{best_name + ' vs ' + c['other']:34s} | "
            f"{c['delta_pp']:+6.1f}% | "
            f"{c['n10']:2d} / {c['n01']:<2d} | "
            f"{c['p_raw']:8.4f} | "
            f"{c['p_holm']:7.4f}{sig}"
        )


if __name__ == "__main__":
    main()