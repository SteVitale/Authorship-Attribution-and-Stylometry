from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The repo root must be importable: the code uses `bert.src...` imports.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Everything needed by the frozen model is imported lazily inside main(): `--model lora` needs `peft`,
# `--model frozen` does not.


def _aggregate_seeds(base_out: Path, seeds: list, tag: str = "test") -> None:
    """Mean / std over seeds of `<tag>_results.csv` (one folder `seed_<s>` per seed)."""
    import pandas as pd

    frames = []
    for s in seeds:
        f = base_out / f"seed_{s}" / f"{tag}_results.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(seed=s))
    if len(frames) < 2:
        return
    allseeds = pd.concat(frames, ignore_index=True)
    allseeds.to_csv(base_out / f"{tag}_results_by_seed.csv", index=False)
    cols = [c for c in ("chunk_acc", "doc_acc", "doc_macro_f1") if c in allseeds.columns]
    agg = allseeds.groupby("condition")[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = allseeds.groupby("condition")["seed"].nunique()
    agg.reset_index().to_csv(base_out / f"{tag}_results_mean_std.csv", index=False)
    print(f"\n=== {tag.upper()} mean/std over seeds {seeds} ===")
    print(agg.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen / LoRA BERT authorship attribution pipeline.")
    parser.add_argument("--model", choices=["frozen", "lora"], default="frozen",
                        help="frozen = frozen BERT + SVM; lora = BertAA (LoRA + SVM).")
    parser.add_argument("--cache-only", action="store_true", help="[frozen] Generate the embedding .npz.")
    parser.add_argument("--selection", action="store_true", help="Model selection (TR -> VL) and save the checkpoint.")
    parser.add_argument("--assessment", action="store_true", help="Model assessment on the TS.")
    parser.add_argument("--refit-on-val", action="store_true", help="[frozen] Re-train final models on TR + VL.")
    parser.add_argument("--svm-ratio", type=float, default=0.3,
                        help="[lora] Fraction of the training BOOKS (per author) used for the SVM head; the rest trains LoRA.")
    parser.add_argument("--frozen-svm-ratio", type=float, default=None,
                        help="[frozen] CONTROL: fit the SVM only on the books that BertAA gives to its SVM head with "
                             "this ratio (same split, same seed). Results go to frozen_outputs_books<NN>.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Run the whole pipeline for every seed (outputs in <output_dir>/seed_<s>, then mean/std). "
                             "Seed changes LoRA init/shuffle and the book split; the frozen model is deterministic.")
    parser.add_argument("--no-resume", action="store_true", help="[lora] Ignore the encoder runs already saved on disk.")
    parser.add_argument("--smoke", action="store_true", help="[lora] Tiny run (3 authors, few short texts) to check that everything works.")
    args = parser.parse_args()

    if args.model == "lora" and (args.cache_only or args.refit_on_val or args.frozen_svm_ratio is not None):
        parser.error("--cache-only, --refit-on-val and --frozen-svm-ratio exist only for --model frozen")
    if args.model == "frozen" and args.smoke:
        parser.error("--smoke exists only for --model lora")
    if args.frozen_svm_ratio is not None and args.refit_on_val:
        parser.error("--frozen-svm-ratio and --refit-on-val cannot be combined")

    from encoder_bert_embedding.src.bert_frozen.frozen_bert import FrozenBert, load_config as load_frozen_config, load_data

    seeds = args.seeds or [None]
    base_cfg = load_frozen_config()
    data = None
    base_out = None

    for seed in seeds:
        overrides = {} if seed is None else {"seed": int(seed)}
        if args.model == "lora":
            from encoder_bert_embedding.src.bert_lora.bertAA import BertAA
            from encoder_bert_embedding.src.bert_lora.config import load_config as load_lora_config

            base_out = Path(base_cfg.output_dir).with_name("lora_outputs")
            out = base_out if seed is None else base_out / f"seed_{seed}"
            config = load_lora_config(masked_root=base_cfg.masked_root, output_dir=str(out),
                                      svm_ratio=args.svm_ratio, resume=not args.no_resume, **overrides)
            Model, extra = BertAA, dict(smoke=args.smoke)
        else:
            base_out = Path(base_cfg.output_dir)
            if args.frozen_svm_ratio is not None:
                base_out = base_out.with_name(f"{base_out.name}_books{int(round(args.frozen_svm_ratio * 100))}")
                overrides["fit_book_ratio"] = args.frozen_svm_ratio
            if args.refit_on_val:
                overrides["final_train_splits"] = ("train", "validation")
            out = base_out if seed is None else base_out / f"seed_{seed}"
            config = load_frozen_config(output_dir=str(out), **overrides)
            Model, extra = FrozenBert, {}

        if data is None:
            data = load_data(config)  # raises if the manifests are inconsistent (no silent fallback)
        print(f"\n########## model={args.model} seed={config.seed} output_dir={out} ##########", flush=True)
        checkpoint_dir = Path(config.output_dir) / ("smoke" if args.smoke else "") / "checkpoint"

        if args.cache_only:
            Model(data, config).build_cache()
            return

        run_selection = args.selection or not args.assessment
        run_assessment = args.assessment or not args.selection

        if run_selection:
            model = Model(data, config, **extra)
            model.fit()
            model.save(checkpoint_dir)
        else:
            if not checkpoint_dir.exists():
                raise FileNotFoundError(f"Checkpoint not found in '{checkpoint_dir}'. Run --selection.")
            model = Model.load(checkpoint_dir, data=data, config=config)

        if run_assessment:
            model.evaluate()

    if args.seeds and len(args.seeds) > 1 and base_out is not None:
        _aggregate_seeds(base_out, args.seeds)


if __name__ == "__main__":
    main()
