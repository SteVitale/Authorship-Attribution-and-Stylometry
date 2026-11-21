import argparse
from pathlib import Path


def main() -> None:
    # Imported here, not at the top: the SVM worker processes re-import this file, and must not load torch/transformers
    from bert.src.bert_frozen.frozen_bert import FrozenBert, load_config, load_data

    parser = argparse.ArgumentParser(description="Frozen BERT authorship attribution pipeline.")
    parser.add_argument("--cache-only", action="store_true", help="Generate the embedding .npz.")
    parser.add_argument("--selection", action="store_true", help="Model selection (TR -> VL) and save the checkpoint.")
    parser.add_argument("--assessment", action="store_true", help="Model assessment on the TS.")
    parser.add_argument("--refit-on-val", action="store_true", help="Re-train final models on TR + VL.")
    args = parser.parse_args()

    # --refit-on-val: the final models are trained on TR + VL instead of TR only
    config = load_config(final_train_splits=("train", "validation")) if args.refit_on_val else load_config()
    data = load_data(config)
    checkpoint_dir = Path(config.output_dir) / "checkpoint"

    if args.cache_only:
        model = FrozenBert(data, config)
        model.build_cache()
        return

    # default : selection + assessment
    run_selection = args.selection or not args.assessment
    run_assessment = args.assessment or not args.selection

    if run_selection:
        model = FrozenBert(data, config)
        model.fit()
        model.save(checkpoint_dir)
    else:
        if not checkpoint_dir.exists():
            raise FileNotFoundError(
                f"Checkpoint not found in '{checkpoint_dir}'. Run --selection."
            )
        model = FrozenBert.load(checkpoint_dir, data=data, config=config)

    if run_assessment:
        model.evaluate()


if __name__ == "__main__":
    main()