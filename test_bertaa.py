from __future__ import annotations
import argparse
from pathlib import Path #
import numpy as np
from bertaa_common import GENRES, format_eval_block, get_cfg, keep_known, load_dataset, models_dir, results_dir, run_name, split_in_genre_dataset
from search_space import ENCODER_SPACE, LAYER_GROUPS, iter_encoder_configs # [NEW] research space
from src.models.bertaa.pipeline import BertAAPipeline


def test_cross_genre(df, cfg, out_dir, mdir) -> None:
    """
    Function to test cross-genre performance (Train: Fiction, Val: Nonfiction, Test: Drama).
    """
    name = run_name("cross_genre", cfg)
    if not (mdir / name).exists(): # [NEW] skip runs that were not trained (useful with --grid)
        print(f"[CROSS-GENRE | {name}] model not found in {mdir / name}, skipped")
        return
    model = BertAAPipeline.load(mdir / name) # load the pretrained pipeline from disk
    test_df = keep_known(df[df["genre"] == "drama"], set(model.author2id), "test")
    m = model.evaluate(test_df)

    out_file = out_dir / f"results_bertaa_test_{name}.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== TEST PATH: CROSS-GENRE BERTAA (Train: Fiction -> Test: Drama) ===")
        f.write(f"Research space: {cfg['space']} -> layers averaged: {cfg['encoder']['layers']}") # [NEW]
        f.write(f"Loaded head: {model.head_params} (selected on validation)") # [NEW]
        f.write(f"Loaded SVMHead: kernel={model.svm.kernel}, best_C={model.svm.best_C}")
        f.write(format_eval_block("Test (Drama)", m))
    print(f"[CROSS-GENRE | {name}] Test Macro Accuracy: {m['macro_accuracy']:.4f} -> {out_file}")


def test_in_genre(df, cfg, out_dir, mdir) -> None:
    """
    Function to test in-genre performance across all available genres.
    """
    out_file = out_dir / f"results_bertaa_test_{run_name('in_genre', cfg)}.txt"
    accs = []
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== TEST PATH: IN-GENRE BERTAA ===")
        for genre in GENRES:
            model_dir = mdir / run_name(f"in_genre_{genre}", cfg)
            if not model_dir.exists():
                f.write(f"--- Genre: {genre.upper()} ---Model not found in {model_dir}.")
                continue
            model = BertAAPipeline.load(model_dir) # load model for the specific genre
            _, _, test_df, _ = split_in_genre_dataset(df[df["genre"] == genre]) # use the exact same training seed/split
            test_df = keep_known(test_df, set(model.author2id), "test")
            m = model.evaluate(test_df)
            accs.append(m["macro_accuracy"])
            f.write(f"--- Genre: {genre.upper()} (head: {model.head_params}, SVMHead: kernel={model.svm.kernel}, best_C={model.svm.best_C}) ---" + format_eval_block("Test", m) + "=" * 55 + "") # [CHANGED] also prints the head combination
            print(f"[IN-GENRE | {genre:10s}] Test Macro Accuracy: {m['macro_accuracy']:.4f}")
        if accs:
            f.write(f"AVERAGE IN-GENRE MACRO ACCURACY (across {len(accs)} genres): {np.mean(accs):.4f}")
            print(f"[IN-GENRE | AVERAGE   ] Test Macro Accuracy: {np.mean(accs):.4f} -> {out_file}")


def run_testing(
    mode: str = "all",
    mask_mode: str = None,
    chunk_size: int = None,
    layer_group: str = None,
    grid: bool = False,
    kernel: str = None,
    smoke: bool = False,
    data_dir: str | Path = "data/processed",
    output_base_dir: str | Path = ".",
) -> None:
    """
    Programmatic testing runner supporting both CLI execution and direct calls from Jupyter/Colab notebooks.
    """
    out_dir, mdir = results_dir(smoke, base_dir=output_base_dir), models_dir(smoke, base_dir=output_base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # [CHANGED] one encoder-level configuration or the whole grid (same logic as train_bertaa.py)
    if grid:
        enc_configs = list(iter_encoder_configs())
    else:
        enc_configs = [{"mask_mode": mask_mode, "chunk_size": chunk_size, "layer_group": layer_group}]

    for enc in enc_configs:
        cfg = get_cfg(smoke, enc["mask_mode"], enc["chunk_size"], enc["layer_group"], kernel)
        df = load_dataset(smoke, cfg["space"]["mask_mode"], cfg["space"]["chunk_size"], data_dir=data_dir) # [CHANGED] dataset variant of this run
        if mode in ("cross_genre", "all"):
            test_cross_genre(df, cfg, out_dir, mdir)
        if mode in ("in_genre", "all"):
            test_in_genre(df, cfg, out_dir, mdir)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Testing BertAA")
    p.add_argument("--mode", choices=["cross_genre", "in_genre", "all"], default="all")
    # [CHANGED] --output_layer removed: replaced by the research-space arguments (same names as train_bertaa.py)
    p.add_argument("--mask_mode", choices=ENCODER_SPACE["mask_mode"], default=None)
    p.add_argument("--chunk_size", type=int, choices=ENCODER_SPACE["chunk_size"], default=None)
    p.add_argument("--layer_group", choices=list(LAYER_GROUPS), default=None)
    p.add_argument("--grid", action="store_true", help="[NEW] Test every encoder-level configuration that was trained.")
    p.add_argument("--kernel", choices=["linear", "rbf", "poly"], default=None) # Kernel choice for SVMHead
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--data_dir", type=str, default="data/processed", help="Directory containing dataset_chunks_*.csv files.")
    p.add_argument("--output_dir", type=str, default=".", help="Base directory containing 'models/' and where 'results/' will be saved.")
    args = p.parse_args()

    run_testing(
        mode=args.mode,
        mask_mode=args.mask_mode,
        chunk_size=args.chunk_size,
        layer_group=args.layer_group,
        grid=args.grid,
        kernel=args.kernel,
        smoke=args.smoke,
        data_dir=args.data_dir,
        output_base_dir=args.output_dir,
    )
