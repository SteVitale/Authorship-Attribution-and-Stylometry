import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _get_data_loader():
    try:
        from bert.src.bert_frozen.frozen_bert import load_data
        return load_data
    except ImportError:
        from bert.src.common.data import read_documents

        def _default_load_data(config):
            return {mode: read_documents(config.masked_root, mode) for mode in config.grid["mask_mode"]}

        return _default_load_data


def main() -> None:
    load_data = _get_data_loader()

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

    if args.model == "lora":
        from bert.src.bert_frozen.frozen_bert import load_config as load_frozen_config
        from bert.src.bert_lora.bertAA import BertAA
        from bert.src.bert_lora.config import load_config as load_lora_config

        frozen_cfg = load_frozen_config()
        config = load_lora_config(
            masked_root=frozen_cfg.masked_root,
            output_dir=str(Path(frozen_cfg.output_dir).with_name("lora_outputs")),
        )
        Model = BertAA
        extra = dict(svm_ratio=args.svm_ratio, smoke=args.smoke)
    else:
        from bert.src.bert_frozen.frozen_bert import FrozenBert, load_config as load_frozen_config

        config = (
            load_frozen_config(final_train_splits=("train", "validation"))
            if args.refit_on_val
            else load_frozen_config()
        )
        Model, extra = FrozenBert, {}

    data = load_data(config)
    checkpoint_dir = Path(config.output_dir) / ("smoke" if args.smoke else "") / "checkpoint"

    if args.cache_only:
        model = Model(data, config)
        model.build_cache()
        return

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