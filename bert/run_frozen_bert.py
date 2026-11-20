"""[STEFANO] Entry point for the Frozen Transformer + SVM authorship attribution pipeline.

Examples:
    python run_frozen_bert.py cache
    python run_frozen_bert.py search
    python run_frozen_bert.py test
    python run_frozen_bert.py test --refit-on-val
    python run_frozen_bert.py test --compare-with outputs/lora/test_doc_predictions.csv
"""
import argparse
import os

from src.config.config import Config
from bert.src.models.runner import build_cache, merge, search, test


def main():
    parser = argparse.ArgumentParser(description="[Stefano] Frozen BERT/RoBERTa + SVM for authorship attribution")
    parser.add_argument("mode", choices=["cache", "search", "test", "merge"])
    parser.add_argument("--masked-root", help="masked_dataset folder (default: Config.masked_root)")
    parser.add_argument("--model-name", help="Hugging Face model name (default: bert-base-cased)")
    parser.add_argument("--mask-mode", choices=["none", "ner", "content"], help="restrict grid to one mask_mode")
    parser.add_argument("--chunk-size", type=int, choices=[256, 510], help="restrict grid to one chunk_size")
    parser.add_argument("--layer-group", help="restrict grid to one layer_group (e.g. last, middle)")
    parser.add_argument("--kernel", choices=["linear", "rbf", "poly"], help="SVM kernel (default: linear)")
    parser.add_argument("--no-standardize", action="store_true", help="disable StandardScaler (Matthew's variant)")
    parser.add_argument("--rank-by", choices=["stefano", "matthew"], default="stefano",
                        help="VL model selection metric: stefano=doc_macro_f1 | matthew=doc_macro_acc")
    parser.add_argument("--output-dir", help="results folder (default: outputs/frozen)")
    parser.add_argument("--from-dirs", nargs="+", help="merge mode: output folders to join")
    parser.add_argument("--refit-on-val", action="store_true",
                        help="test mode: train final SVM on TR + VL instead of TR only")
    parser.add_argument("--compare-with", help="test mode: path to another track's test_doc_predictions.csv for McNemar")
    args = parser.parse_args()

    cfg = Config(encoder_mode="frozen")
    cfg.output_dir = args.output_dir or os.path.join(cfg.output_dir, "frozen")

    if args.masked_root:
        cfg.masked_root = args.masked_root
    if args.model_name:
        cfg.model_name = args.model_name
    if args.kernel:
        cfg.svm_kernel = args.kernel
    if args.no_standardize:
        cfg.standardize = False
    if args.refit_on_val:
        cfg.final_train_splits = ("train", "validation")

    if args.mask_mode:
        cfg.grid["mask_mode"] = [args.mask_mode]
    if args.chunk_size:
        cfg.grid["chunk_size"] = [args.chunk_size]
    if args.layer_group:
        if args.layer_group not in cfg.layer_groups:
            parser.error(f"--layer-group must be one of {list(cfg.layer_groups)}")
        cfg.grid["layer_group"] = [args.layer_group]

    if args.mode == "merge":
        if not args.from_dirs:
            parser.error("merge needs --from-dirs <dir> <dir> ...")
        merge(cfg, args.from_dirs, rank_by=args.rank_by)
    elif args.mode == "cache":
        build_cache(cfg)
    elif args.mode == "search":
        search(cfg, rank_by=args.rank_by)
    elif args.mode == "test":
        test(cfg, rank_by=args.rank_by, compare_predictions_csv=args.compare_with)


if __name__ == "__main__":
    main()