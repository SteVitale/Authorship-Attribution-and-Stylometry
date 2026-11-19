"""
Quick checks (CPU, few minutes) to verify that the BertAA pipeline functions correctly. Does not measure full performance.

Usage:  python smoke_test_bertaa.py
"""
from __future__ import annotations
import argparse
import sys
import tempfile
from pathlib import Path
import numpy as np
from bertaa_common import add_subsplit, check_no_leakage, get_cfg, load_dataset
from src.models.bertaa.features import build_features, iter_head_configs # [NEW]
from src.models.bertaa.pipeline import BertAAPipeline

results = []

def check(name, ok, detail=""):
    """
    Helper function to record test results and print the status.
    """
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main(data_dir: str | Path = "data/processed", checkpoint_dir: str | Path | None = None, exit_on_finish: bool = True):
    """
    Main function to execute the smoke test suite.
    """
    results.clear()
    cfg = get_cfg(smoke=True)
    df = load_dataset(smoke=True, data_dir=data_dir)
    print(df.groupby("genre").agg(chunk=("text", "size"), libri=("doc_id", "nunique"), autori=("target", "nunique")))

    train_df, val_df, test_df = (df[df["genre"] == g] for g in ("fiction", "nonfiction", "drama"))
    train_df, _ = add_subsplit(train_df, svm_ratio=0.3)
    k = train_df["target"].nunique()

    # 1. data and split integrity checks
    check("train/val/test without shared books", not check_no_leakage(train=train_df, val=val_df, test=test_df))
    enc, svm = train_df[train_df.subsplit == "encoder"], train_df[train_df.subsplit == "svm"]
    check("LoRA and SVM books are disjoint", not check_no_leakage(encoder=enc, svm=svm))
    check("LoRA and SVM subsets are non-empty", len(enc) > 0 and len(svm) > 0, f"({len(enc)} / {len(svm)})")
    check("all authors present in val and test", all(set(s["target"]) == set(train_df["target"]) for s in (val_df, test_df)))

    # 2. end-to-end training and prediction checks
    model = BertAAPipeline(cfg)
    model.fit(train_df, val_df) # fits LoRA encoder, then searches the head grid and tunes C on the validation set

    # verify SVMHead internal attributes post-fit
    check("SVMHead: best_C selected from C_grid", model.svm.best_C in cfg["svm"]["C_grid"], f"(best_C={model.svm.best_C})")
    check("SVMHead: val_score computed within [0, 1]", model.svm.val_score is not None and 0.0 <= model.svm.val_score <= 1.0, f"(val_score={model.svm.val_score:.4f})") # [CHANGED] val_f1 -> val_score (macro accuracy)

    # [NEW] research-space checks: layer averaging and head grid
    check("encoder averages the configured layers", model.encoder.layers == cfg["encoder"]["layers"], f"({model.encoder.layers})")
    valid_heads = list(iter_head_configs(cfg["head_space"]))
    n_rows = len(valid_heads) * len(cfg["svm"]["C_grid"])
    check("head grid: one row per (center, scale_by_genre, l2_normalize, C)", len(model.head_rows) == n_rows, f"({len(model.head_rows)} / {n_rows})")
    check("head grid: selected combination is valid", model.head_params in valid_heads, f"({model.head_params})")
    Z, _ = model._embed(val_df)
    genres = val_df["genre"].to_numpy()
    check("genre centering: zero-mean embeddings", np.allclose(build_features(Z, genres, center=True).mean(0), 0, atol=1e-4))
    check("l2_normalize: unit-norm embeddings", np.allclose(np.linalg.norm(build_features(Z, genres, l2_normalize=True), axis=1), 1, atol=1e-4))

    scores = model.predict_scores(val_df)
    check("scores shape matches [n_chunk, n_authors]", scores.shape == (len(val_df), k), str(scores.shape))
    check("scores are finite numbers", np.isfinite(scores).all())
    check("predictions are deterministic (eval mode)", np.allclose(scores, model.predict_scores(val_df), atol=1e-3))

    m = model.evaluate(test_df)
    check("metrics are within [0, 1]", 0 <= m["macro_accuracy"] <= 1 and 0 <= m["book_macro_accuracy"] <= 1)
    print(f"       (informative) test macro acc chunk={m['macro_accuracy']:.2f} book={m['book_macro_accuracy']:.2f}, random baseline={1 / k:.2f}")

    # 3. saving and reloading checks (including SVMHead parameters and scaler state)
    if checkpoint_dir is not None:
        save_path = Path(checkpoint_dir)
        model.save(save_path)
        loaded = BertAAPipeline.load(save_path)
        check("save/load: identical scores", np.allclose(scores, loaded.predict_scores(val_df), atol=1e-3))
        check("save/load: identical author mapping", loaded.author2id == model.author2id)
        check("save/load: SVMHead metadata preserved",
              loaded.svm.best_C == model.svm.best_C and loaded.svm.kernel == model.svm.kernel)
        check("save/load: head combination and grid preserved", # [NEW]
              loaded.head_params == model.head_params and len(loaded.head_rows) == len(model.head_rows))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            model.save(tmp)
            loaded = BertAAPipeline.load(tmp)
            check("save/load: identical scores", np.allclose(scores, loaded.predict_scores(val_df), atol=1e-3))
            check("save/load: identical author mapping", loaded.author2id == model.author2id)
            check("save/load: SVMHead metadata preserved",
                  loaded.svm.best_C == model.svm.best_C and loaded.svm.kernel == model.svm.kernel)
            check("save/load: head combination and grid preserved", # [NEW]
                  loaded.head_params == model.head_params and len(loaded.head_rows) == len(model.head_rows))

    # 4. learning capability check (overfitting on a tiny subset)
    tiny = train_df.groupby("target").head(8).drop(columns=["subsplit"]).reset_index(drop=True)
    ocfg = get_cfg(smoke=True)
    ocfg["train"].update(epochs=30, patience=100, lr_lora=5e-4, batch_size=8)
    om = BertAAPipeline(ocfg)
    om.fit(tiny, tiny)
    acc = om.evaluate(tiny)["macro_accuracy"]
    check("overfit on 8 chunks per author", acc >= 0.8, f"(macro acc {acc:.2f})")

    print(f"{sum(results)}/{len(results)} checks passed successfully")
    if exit_on_finish:
        sys.exit(0 if all(results) else 1)
    return all(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Smoke test for BertAA pipeline")
    p.add_argument("--data_dir", type=str, default="data/processed", help="Directory containing dataset_chunks_*.csv files.")
    p.add_argument("--checkpoint_dir", type=str, default=None, help="Optional persistent directory to save/load the smoke checkpoint instead of a temp dir.")
    args = p.parse_args()
    main(data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir, exit_on_finish=True)
