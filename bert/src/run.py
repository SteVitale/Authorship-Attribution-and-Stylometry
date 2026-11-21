import argparse
from pathlib import Path


def main() -> None:
    # Imported here, not at the top: the SVM worker processes re-import this file, and must not load torch/transformers
    from bert.src.bert_frozen.frozen_bert import FrozenBert, load_config, load_data
    
    parser = argparse.ArgumentParser(description="Frozen / LoRA BERT authorship attribution pipeline.")
    parser.add_argument("--model", choices=["frozen", "lora"], default="frozen", help="frozen = BERT congelato + SVM; lora = BertAA (LoRA + SVM).")
    parser.add_argument("--cache-only", action="store_true", help="[frozen] Generate the embedding .npz.")
    parser.add_argument("--selection", action="store_true", help="Model selection (TR -> VL) and save the checkpoint.")
    parser.add_argument("--assessment", action="store_true", help="Model assessment on the TS.")
    parser.add_argument("--refit-on-val", action="store_true", help="[frozen] Re-train final models on TR + VL.")
    parser.add_argument("--svm-ratio", type=float, default=0.3, help="[lora] Fraction of training books used for the SVM head (the rest trains LoRA).")
    parser.add_argument("--smoke", action="store_true", help="[lora] Tiny run (1 encoder run, 3 authors, few chunks) to check that everything works.")
    args = parser.parse_args()

    if args.model == "lora" and (args.cache_only or args.refit_on_val):
        parser.error("--cache-only and --refit-on-val exist only for --model frozen")

    # --refit-on-val: the final models are trained on TR + VL instead of TR only
    config = load_config(final_train_splits=("train", "validation")) if args.refit_on_val else load_config()

    if args.model == "lora":
        from bert.src.bert_lora.bertAA import BertAA
        config.output_dir = str(Path(config.output_dir).with_name("lora_outputs"))   # do not overwrite the frozen results
        Model = BertAA
        extra = dict(svm_ratio=args.svm_ratio, smoke=args.smoke)
    else:
        Model, extra = FrozenBert, {}

    data = load_data(config)
    checkpoint_dir = Path(config.output_dir) / ("smoke" if args.smoke else "") / "checkpoint"

    if args.cache_only:
        model = FrozenBert(data, config)
        model.build_cache()
        return

    # default : selection + assessment
    run_selection = args.selection or not args.assessment
    run_assessment = args.assessment or not args.selection

    if run_selection:
        model = Model(data, config, **extra)
        model.fit()
        model.save(checkpoint_dir)
    else:
        if not checkpoint_dir.exists():
            raise FileNotFoundError(
                f"Checkpoint not found in '{checkpoint_dir}'. Run --selection."
            )
        model = Model.load(checkpoint_dir, data=data, config=config)

    if run_assessment:
        model.evaluate()


if __name__ == "__main__":
    main()