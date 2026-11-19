from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from bertaa_common import (GENRES, add_subsplit, check_no_leakage, format_eval_block, get_cfg, keep_known, load_dataset, models_dir, results_dir, run_name, split_in_genre_dataset)
from search_space import ENCODER_SPACE, LAYER_GROUPS, iter_encoder_configs # [NEW] research space
from src.models.bertaa.pipeline import BertAAPipeline


def fit_eval(train_df, val_df, test_df, cfg, svm_ratio, save_dir):
    """
    Function to train the BertAA pipeline (LoRA encoder + SVMHead) and evaluate it.
    """
    train_df, notes = add_subsplit(train_df, svm_ratio, seed=cfg["seed"])
    known = set(train_df["target"])
    val_df, test_df = keep_known(val_df, known, "val"), keep_known(test_df, known, "test")

    notes += check_no_leakage(train=train_df, val=val_df, test=test_df)
    if "subsplit" in train_df.columns:
        notes += check_no_leakage(encoder=train_df[train_df.subsplit == "encoder"], svm=train_df[train_df.subsplit == "svm"])

    model = BertAAPipeline(cfg)
    model.fit(train_df, val_df)  # val: LoRA early stopping + head grid search (center / scale_by_genre / l2_normalize / C)
    print("after bertAA pipeline training")
    model.save(save_dir)

    info = {
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "notes": notes,
        "n_encoder": int((train_df.get("subsplit") == "encoder").sum()) if "subsplit" in train_df else len(train_df),
        "n_svm": int((train_df.get("subsplit") == "svm").sum()) if "subsplit" in train_df else len(train_df),
    }
    return model, model.evaluate(val_df), model.evaluate(test_df), info


def write_header(f, model, info, cfg):
    """
    Function to write experiment metadata and configuration details into the results file header.
    """
    f.write(f"Research space (data/encoder level): {cfg['space']} -> layers averaged: {cfg['encoder']['layers']}") # [NEW]
    f.write(f"Config encoder: {cfg['encoder']}")
    f.write(f"Config SVMHead: kernel={model.svm.kernel} | class_weight={cfg['svm']['class_weight']} | standardize={cfg['svm']['standardize']} | C_grid={list(cfg['svm']['C_grid'])}") # [CHANGED] also prints 'standardize'
    f.write(f"Chunk -> Train: {info['n_train']} (LoRA: {info['n_encoder']}, SVM: {info['n_svm']}) | Val: {info['n_val']} | Test: {info['n_test']}")
    val_score_str = f"{model.svm.val_score:.4f}" if model.svm.val_score is not None else "N/A (no val)" # [CHANGED] val_f1 -> val_score (macro accuracy)
    f.write(f"Head selected on validation (head level): {model.head_params}") # [NEW]
    f.write(f"SVMHead Best: C={model.svm.best_C} (val macro-acc {val_score_str})") # [CHANGED] macro accuracy instead of macro-F1
    if info["notes"]:
        f.write("Notes:" + "".join(f"  - {n}" for n in info["notes"]) + "")
    f.write("")


def save_head_tables(model, cfg, name, val_m, test_m, out_dir):
    """
    [NEW] Writes (1) the whole head grid of this encoder run and (2) appends one row to the summary table,
    to compare BertAA with the frozen-BERT + SVM model on the same research space.
    The test numbers are those of the head selected on VALIDATION: never choose the encoder run by test results.
    """
    pd.DataFrame(model.head_rows).to_csv(out_dir / f"head_grid_{name}.csv", index=False)
    row = {**cfg["space"], "kernel": cfg["svm"]["kernel"], **model.head_params, "C": model.svm.best_C,
           "val_macro_acc": val_m["macro_accuracy"], "test_macro_acc": test_m["macro_accuracy"],
           "test_book_macro_acc": test_m.get("book_macro_accuracy")}
    summary = out_dir / "bertaa_summary_cross_genre.csv"
    pd.DataFrame([row]).to_csv(summary, mode="a", header=not summary.exists(), index=False)


def run_cross_genre(df, cfg, svm_ratio, out_dir, mdir):
    """
    Function to run the cross-genre training and evaluation experiment.
    """
    train_df, val_df, test_df = (df[df["genre"] == g] for g in ("fiction", "nonfiction", "drama"))
    name = run_name("cross_genre", cfg)
    model, val_m, test_m, info = fit_eval(train_df, val_df, test_df, cfg, svm_ratio, mdir / name)

    out_file = out_dir / f"results_bertaa_{name}.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== CROSS-GENRE EXPERIMENT [BERTAA] ===")
        write_header(f, model, info, cfg)
        f.write(format_eval_block("Validation (Nonfiction)", val_m))
        f.write("=" * 55 + "")
        f.write(format_eval_block("Test (Drama)", test_m))
    save_head_tables(model, cfg, name, val_m, test_m, out_dir) # [NEW]
    print(f"[bertaa | Cross-Genre | {name}] Val Macro Acc: {val_m['macro_accuracy']:.4f} | Test Macro Acc: {test_m['macro_accuracy']:.4f} -> {out_file}")


def run_in_genre(df, cfg, svm_ratio, out_dir, mdir):
    """
    Function to run the in-genre training and evaluation experiment for all genres.
    """
    out_file = out_dir / f"results_bertaa_{run_name('in_genre', cfg)}.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== IN-GENRE EXPERIMENT [BERTAA] (Train / Val / Test Split per Genre) ===")
        for genre in GENRES:
            train_df, val_df, test_df, warnings = split_in_genre_dataset(df[df["genre"] == genre])
            name = run_name(f"in_genre_{genre}", cfg)
            model, val_m, test_m, info = fit_eval(train_df, val_df, test_df, cfg, svm_ratio, mdir / name)
            info["notes"] += warnings

            f.write(f"==================== GENRE: {genre.upper()} ====================")
            write_header(f, model, info, cfg)
            f.write(format_eval_block(f"{genre.capitalize()} - Validation", val_m))
            f.write(format_eval_block(f"{genre.capitalize()} - Test", test_m))
            f.write("")
            print(f"[bertaa | In-Genre | {genre.upper()}] Val Macro Acc: {val_m['macro_accuracy']:.4f} | Test Macro Acc: {test_m['macro_accuracy']:.4f}")


def run_training(
    mode: str = "all",
    svm_ratio: float = 0.3,
    mask_mode: str = None,
    chunk_size: int = None,
    layer_group: str = None,
    grid: bool = False,
    kernel: str = None,
    smoke: bool = False,
    data_dir: str | Path = "data/processed",
    output_base_dir: str | Path = ".",
):
    """
    Programmatic training runner supporting both CLI execution and direct calls from Jupyter/Colab notebooks.
    """
    out_dir, mdir = results_dir(smoke, base_dir=output_base_dir), models_dir(smoke, base_dir=output_base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    # [CHANGED] one encoder-level configuration (from the CLI) or the whole grid; each one is a separate fine-tuning
    if grid:
        enc_configs = list(iter_encoder_configs())
    else:
        enc_configs = [{"mask_mode": mask_mode, "chunk_size": chunk_size, "layer_group": layer_group}]

    for enc in enc_configs:
        cfg = get_cfg(smoke, enc["mask_mode"], enc["chunk_size"], enc["layer_group"], kernel)
        df = load_dataset(smoke, cfg["space"]["mask_mode"], cfg["space"]["chunk_size"], data_dir=data_dir) # [CHANGED] dataset variant of this run
        print(f">>> BertAA run: {cfg['space']} | layers {cfg['encoder']['layers']} <<<")
        if mode in ("cross_genre", "all"):
            run_cross_genre(df, cfg, svm_ratio, out_dir, mdir)
        if mode in ("in_genre", "all"):
            run_in_genre(df, cfg, svm_ratio, out_dir, mdir)


def main():
    """
    Main entry point for parsing arguments and orchestrating BertAA training runs.
    """
    p = argparse.ArgumentParser(description="Training BertAA (LoRA encoder + SVMHead)")
    p.add_argument("--mode", choices=["in_genre", "cross_genre", "all"], default="all")
    p.add_argument("--svm_ratio", type=float, default=0.3, help="Proportion of training books reserved for SVMHead (0 = same books as LoRA, with leakage).")
    # [CHANGED] --output_layer removed: replaced by the research-space arguments below
    p.add_argument("--mask_mode", choices=ENCODER_SPACE["mask_mode"], default=None, help="none | ner | content (default: from config).")
    p.add_argument("--chunk_size", type=int, choices=ENCODER_SPACE["chunk_size"], default=None, help="Tokens per chunk (default: from config).")
    p.add_argument("--layer_group", choices=list(LAYER_GROUPS), default=None, help="Which layers are averaged (default: from config).")
    p.add_argument("--grid", action="store_true", help="[NEW] Run the WHOLE encoder-level space: one fine-tuning per (mask_mode, chunk_size, layer_group), 12 runs per mode.")
    p.add_argument("--kernel", choices=["linear", "rbf", "poly"], default=None, help="Kernel for SVMHead ('linear' uses LinearSVC, others use SVC).")
    p.add_argument("--smoke", action="store_true", help="Tiny dataset and model, for quick code testing.")
    p.add_argument("--data_dir", type=str, default="data/processed", help="Directory containing dataset_chunks_*.csv files.")
    p.add_argument("--output_dir", type=str, default=".", help="Base directory where 'models/' and 'results/' will be saved.")
    args = p.parse_args()

    run_training(
        mode=args.mode,
        svm_ratio=args.svm_ratio,
        mask_mode=args.mask_mode,
        chunk_size=args.chunk_size,
        layer_group=args.layer_group,
        grid=args.grid,
        kernel=args.kernel,
        smoke=args.smoke,
        data_dir=args.data_dir,
        output_base_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
