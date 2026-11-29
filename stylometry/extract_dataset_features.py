#!/usr/bin/env python3
"""Aggregate the unmasked dataset and extract stylometric features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def load_extract_features_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import extract_features

    return extract_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concatenate the none-mode dataset and extract features."
    )
    parser.add_argument(
        "--masked-root",
        type=Path,
        default=REPO_ROOT / "dataset/stylometry_dataset_full_train",
        help="Root containing the none dataset",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=SCRIPT_DIR / "dataset_full_train_none_features.json",
        help="JSON output for the training-only none-mode feature pool",
    )
    parser.add_argument("--char-ngram", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--word-ngram", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--max-features", type=int, default=4000)
    parser.add_argument("--no-feature-limit", action="store_true")
    return parser.parse_args()


def aggregate_documents(
    masked_root: Path,
    mode: str,
    splits: tuple[str, ...] = ("train",),
) -> tuple[str, int]:
    manifest_path = masked_root / mode / "dataset_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(
        manifest_path,
        dtype={"gutenberg_id": str},
        encoding="utf-8-sig",
    )
    if "status" in manifest.columns:
        manifest = manifest[manifest["status"] != "failed"]
    manifest = manifest[manifest["split"].isin(splits)]

    texts = []
    for row in manifest.itertuples(index=False):
        split = row.split
        author = str(row.author)
        author_dir = (
            author.replace("<", "_")
            .replace(">", "_")
            .replace(":", "_")
            .replace('"', "_")
            .replace("/", "_")
            .replace("\\", "_")
            .replace("|", "_")
            .replace("?", "_")
            .replace("*", "_")
            .strip()
            .rstrip(".")
            or "unknown_author"
        )
        path = masked_root / mode / split / author_dir / f"{row.gutenberg_id}.txt"
        if not path.is_file():
            continue
        texts.append(path.read_text(encoding="utf-8", errors="replace"))

    if not texts:
        raise FileNotFoundError(f"No text files found for mode '{mode}'")
    return "\n".join(texts), len(texts)


def count_numeric_features(value: object) -> int:
    if isinstance(value, dict):
        return sum(count_numeric_features(item) for item in value.values())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return 1
    return 0


def feature_counts_for_document(document: dict) -> dict:
    mode = document["mode"]
    features = document["features"]
    by_type = {}

    if mode == "none":
        surface = features["none.surface"]
        punctuation = surface.get("punctuation_counts", {})
        surface_statistics = {
            key: value
            for key, value in surface.items()
            if key != "punctuation_counts"
        }
        by_type["surface_statistics"] = count_numeric_features(surface_statistics)
        by_type["punctuation_counts"] = len(punctuation)

        lexical = features["none.lexical"]
        function_words = lexical.get("function_word_counts", {})
        lexical_statistics = {
            key: value
            for key, value in lexical.items()
            if key != "function_word_counts"
        }
        by_type["lexical_statistics"] = count_numeric_features(lexical_statistics)
        by_type["function_word_counts"] = len(function_words)

        char_ngrams = features["none.character_ngrams"]
        char_counts = {
            n: len(ngrams) for n, ngrams in char_ngrams.items()
        }
        by_type["character_ngrams"] = {
            **char_counts,
            "total": sum(char_counts.values()),
        }
        word_counts = {
            n: len(ngrams)
            for n, ngrams in features["none.word_ngrams"].items()
        }
        by_type["word_ngrams"] = {
            **word_counts,
            "total": sum(word_counts.values()),
        }
    elif mode == "ner":
        mask_counts = features["ner.lexical"]["mask_placeholder_counts"]
        by_type["mask_placeholder_counts"] = len(mask_counts)
    elif mode == "content":
        pos_counts = features["content.lexical"]["mask_placeholder_counts"]
        by_type["pos_placeholder_counts"] = len(pos_counts)
        word_counts = {
            n: len(ngrams)
            for n, ngrams in features["content.word_ngrams"].items()
        }
        by_type["word_ngrams"] = {
            **word_counts,
            "total": sum(word_counts.values()),
        }

    total = sum(
        value if isinstance(value, int) else value["total"]
        for value in by_type.values()
    )
    return {"mode": mode, "by_type": by_type, "total": total}


def main() -> int:
    args = parse_args()
    if args.min_count < 1:
        raise SystemExit("--min-count must be at least 1")
    if args.max_features < 1:
        raise SystemExit("--max-features must be at least 1")

    extractor = load_extract_features_module()
    max_features = None if args.no_feature_limit else args.max_features
    mode = "none"
    feature_splits = ("train",)
    text, document_count = aggregate_documents(
        args.masked_root,
        mode,
        splits=feature_splits,
    )
    extracted = extractor.extract_features(
        text,
        char_orders=args.char_ngram,
        word_orders=args.word_ngram,
        min_count=args.min_count,
        max_features=max_features,
        mode=mode,
    )
    features = extractor.apply_feature_policy(
        extracted,
        mode,
        min_count=args.min_count,
        max_features=max_features,
    )
    documents = [{
        "mode": mode,
        "aggregated_document_count": document_count,
        "source_splits": list(feature_splits),
        "features": extractor.prefix_feature_names(features, mode),
    }]

    feature_counts = [
        feature_counts_for_document(document)
        for document in documents
    ]
    result = {
        "dataset": str(args.masked_root),
        "aggregation": (
            "Training texts in dataset/stylometry_dataset_full_train/none "
            "are concatenated into one document."
        ),
        "extraction_limits": {
            "min_count": args.min_count,
            "max_features": max_features,
            "cap_applies_per": "each feature dictionary; n-gram orders are capped separately",
            "minimum_count_rationale": "Features appearing once are excluded as singleton noise.",
            "ranking": "frequency descending, then feature name ascending",
        },
        "feature_policies": {
            "none": {
                "description": "Original cleaned text; no entity or POS masking.",
                "extracted_features": [
                    "Surface and lexical statistics",
                    "Function-word counts",
                    "Word 2-grams",
                    "Character 3-, 4- and 5-grams",
                ],
            }
        },
        "feature_counts": {
            "documents": feature_counts,
            "total": sum(
                counts["total"] for counts in feature_counts
            ),
        },
        "documents": documents,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
