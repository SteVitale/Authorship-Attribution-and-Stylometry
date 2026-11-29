#!/usr/bin/env python3
"""Train LinearSVC baselines on stylometric features from 510-token chunks."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import pstdev

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import svm_config as config
from bert.src.common.chunking import chunk_ids
from bert.src.common.data import list_documents
from bert.src.bert_frozen.frozen_svm import evaluate_svm
from extract_features import PUNCTUATION, SENTENCE_RE, WORD_RE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select and train configured stylometric LinearSVC baselines."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the pool and list experiment sizes without tokenizing or fitting",
    )
    parser.add_argument("--feature-pool", type=Path, default=config.FEATURE_POOL)
    parser.add_argument("--masked-root", type=Path, default=config.MASKED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    return parser.parse_args()


def check_split_design(docs: pd.DataFrame) -> None:
    """Validate the author-by-genre split used by this dataset."""
    required = {"author", "genre", "split"}
    missing = required - set(docs.columns)
    if missing:
        raise ValueError(f"Dataset is missing split columns: {sorted(missing)}")

    expected_genres = {"drama", "fiction", "letters", "nonfiction", "poetry"}
    genres_by_split = docs.groupby("split")["genre"].apply(set)
    for split in ("train", "validation", "test"):
        observed = genres_by_split.get(split, set())
        if observed != expected_genres:
            raise ValueError(
                f"{split} must contain all five genres; found {sorted(observed)}"
            )

    split_count_by_pair = docs.groupby(["author", "genre"])["split"].nunique()
    leaked_pairs = split_count_by_pair[split_count_by_pair > 1]
    if not leaked_pairs.empty:
        raise ValueError(
            "Author-genre pairs occur in multiple splits: "
            f"{list(leaked_pairs.index[:5])}"
        )

    authors_by_split = {
        split: set(docs.loc[docs["split"] == split, "author"])
        for split in ("train", "validation", "test")
    }
    if not (
        authors_by_split["train"]
        == authors_by_split["validation"]
        == authors_by_split["test"]
    ):
        raise ValueError("Train, validation, and test must contain the same authors")

    print(f"\n{len(docs)} documents, {docs.author.nunique()} authors")
    print(pd.crosstab(docs.split, docs.genre))
    print("Author-genre split validation passed; all five genres occur in every split.")


def available_pool_groups(pool_features: dict) -> dict[str, dict[str, int | float]]:
    surface = pool_features["none.surface"]
    lexical = pool_features["none.lexical"]
    groups = {
        "function_word_counts": lexical["function_word_counts"],
        "punctuation_counts": surface["punctuation_counts"],
        "surface_statistics": {
            key: value for key, value in surface.items()
            if key != "punctuation_counts"
        },
        "lexical_statistics": {
            key: value for key, value in lexical.items()
            if key != "function_word_counts"
        },
    }
    for order, counts in pool_features["none.character_ngrams"].items():
        groups[f"character_ngrams.{order}"] = counts
    for order, counts in pool_features["none.word_ngrams"].items():
        groups[f"word_ngrams.{order}"] = counts
    return groups


def select_feature_specs(pool_features: dict) -> tuple[list[tuple[str, str]], dict]:
    groups = available_pool_groups(pool_features)
    limits: dict[str, int | None] = {}
    for experiment in config.FEATURE_CONFIGS:
        if not experiment.get("name") or not experiment.get("groups"):
            raise ValueError(f"Invalid feature configuration: {experiment}")
        for group, limit in experiment["groups"].items():
            if group not in groups:
                raise ValueError(f"Unknown feature group '{group}' in {experiment['name']}")
            if limit is not None and int(limit) < 1:
                raise ValueError(f"Feature limit for '{group}' must be positive or None")
            previous = limits.get(group, 0)
            limits[group] = (
                None if previous is None or limit is None
                else max(int(previous), int(limit))
            )

    specs = []
    selected_by_group = {}
    for group, limit in limits.items():
        entries = list(groups[group].items())
        if limit is not None:
            entries = entries[:limit]
        selected = {str(name): value for name, value in entries}
        selected_by_group[group] = selected
        specs.extend((group, name) for name in selected)
    return specs, selected_by_group


def selected_specs_for_experiment(experiment: dict, selected_by_group: dict) -> list[tuple[str, str]]:
    selected = []
    for group, limit in experiment["groups"].items():
        names = list(selected_by_group[group])
        if limit is not None:
            names = names[:int(limit)]
        selected.extend((group, name) for name in names)
    return selected


def feature_pool_features(pool_path: Path) -> dict:
    with pool_path.open(encoding="utf-8") as file:
        pool = json.load(file)
    for document in pool.get("documents", []):
        if document.get("mode") == "none":
            return document["features"]
    raise ValueError(f"No 'none' feature pool found in {pool_path}")


def extract_chunk_features(
    text: str,
    feature_columns: dict[str, dict[str, int]],
    need_surface: bool,
) -> dict[int, float]:
    row: dict[int, float] = {}
    wanted_char_orders = {
        int(group.rsplit(".", 1)[1])
        for group in feature_columns
        if group.startswith("character_ngrams.")
    }
    if wanted_char_orders:
        normalized = re.sub(r"\s+", " ", text.lower())
        for order in wanted_char_orders:
            vocab = feature_columns[f"character_ngrams.{order}"]
            counts = Counter(
                normalized[index:index + order]
                for index in range(len(normalized) - order + 1)
            )
            for ngram, count in counts.items():
                column = vocab.get(ngram)
                if column is not None:
                    row[column] = float(count)

    need_words = need_surface or any(
        group in feature_columns
        for group in ("function_word_counts", "word_ngrams.2")
    )
    words = [match.group(0).lower() for match in WORD_RE.finditer(text)] if need_words else []

    if "function_word_counts" in feature_columns:
        counts = Counter(words)
        for word, count in counts.items():
            column = feature_columns["function_word_counts"].get(word)
            if column is not None:
                row[column] = float(count)

    if "word_ngrams.2" in feature_columns:
        vocab = feature_columns["word_ngrams.2"]
        counts = Counter(
            f"{words[index]} {words[index + 1]}"
            for index in range(len(words) - 1)
        )
        for ngram, count in counts.items():
            column = vocab.get(ngram)
            if column is not None:
                row[column] = float(count)

    if "punctuation_counts" in feature_columns:
        counts = Counter(text)
        vocab = feature_columns["punctuation_counts"]
        for mark, column in vocab.items():
            count = counts[mark]
            if count:
                row[column] = float(count)

    if need_surface:
        counts = Counter(words)
        word_lengths = [len(word) for word in words]
        sentence_lengths = [
            len(WORD_RE.findall(match.group(0)))
            for match in SENTENCE_RE.finditer(text)
            if match.group(0).strip()
        ]
        punctuation_total = sum(Counter(text)[mark] for mark in PUNCTUATION.split())
        word_count = len(words)
        sentence_count = len(sentence_lengths)
        surface = {
            "characters": len(text),
            "words": word_count,
            "sentences": sentence_count,
            "average_word_length": (
                sum(word_lengths) / word_count if word_count else 0.0
            ),
            "average_sentence_length_words": (
                sum(sentence_lengths) / sentence_count if sentence_count else 0.0
            ),
            "sentence_length_std": (
                pstdev(sentence_lengths) if sentence_count > 1 else 0.0
            ),
            "punctuation_per_word": (
                punctuation_total / word_count if word_count else 0.0
            ),
        }
        lexical = {
            "vocabulary_size": len(counts),
            "type_token_ratio": len(counts) / word_count if word_count else 0.0,
            "hapax_legomena": sum(count == 1 for count in counts.values()),
            "hapax_legomena_ratio": (
                sum(count == 1 for count in counts.values()) / word_count
                if word_count else 0.0
            ),
            "word_length_std": pstdev(word_lengths) if word_count > 1 else 0.0,
        }
        for group, values in (
            ("surface_statistics", surface),
            ("lexical_statistics", lexical),
        ):
            vocab = feature_columns.get(group, {})
            for name, value in values.items():
                column = vocab.get(name)
                if column is not None:
                    row[column] = float(value)

    return row


def tokenize_and_chunk_documents(docs: pd.DataFrame) -> pd.DataFrame:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError(f"{config.MODEL_NAME} must provide a fast tokenizer for offsets")

    rows = []
    for document in docs.itertuples(index=False):
        encoded = tokenizer(
            document.text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        chunks = chunk_ids(input_ids, config.CHUNK_SIZE)
        token_start = 0
        for chunk_idx, token_ids in enumerate(chunks):
            token_end = token_start + len(token_ids)
            char_start = offsets[token_start][0]
            char_end = offsets[token_end - 1][1]
            chunk_text = document.text[char_start:char_end]
            rows.append({
                "doc_id": document.doc_id,
                "split": document.split,
                "author": document.author,
                "genre": document.genre,
                "chunk_idx": chunk_idx,
                "text": chunk_text,
            })
            token_start = token_end

    if not rows:
        raise ValueError("No chunks produced from the dataset")
    return pd.DataFrame(rows)


def build_feature_matrix(chunks: pd.DataFrame, specs: list[tuple[str, str]]):
    feature_index = {spec: index for index, spec in enumerate(specs)}
    by_group: dict[str, dict[str, int]] = {}
    for (group, name), index in feature_index.items():
        by_group.setdefault(group, {})[name] = index
    need_surface = any(
        group in by_group for group in ("surface_statistics", "lexical_statistics")
    )

    row_indices, column_indices, values = [], [], []
    for row_index, text in enumerate(chunks["text"]):
        for column, value in extract_chunk_features(text, by_group, need_surface).items():
            row_indices.append(row_index)
            column_indices.append(column)
            values.append(value)
    matrix = csr_matrix(
        (np.asarray(values, dtype=np.float32), (row_indices, column_indices)),
        shape=(len(chunks), len(specs)),
        dtype=np.float32,
    )
    return matrix, feature_index


def make_classifier(c: float):
    return make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(
            C=float(c),
            class_weight="balanced",
            dual="auto",
            tol=config.SVM_TOL,
            max_iter=config.SVM_MAX_ITER,
            random_state=config.SEED,
        ),
    )


def run_experiments(
    chunks: pd.DataFrame,
    docs: pd.DataFrame,
    matrix,
    feature_index: dict[tuple[str, str], int],
    selected_by_group: dict,
    output_dir: Path,
) -> None:
    from joblib import dump

    chunk_doc = pd.Categorical(
        chunks["doc_id"],
        categories=docs["doc_id"],
        ordered=True,
    ).codes
    if (chunk_doc < 0).any():
        raise ValueError("A chunk references a document absent from the source data")
    authors = docs["author"].to_numpy()
    split_by_doc = docs["split"].to_numpy()
    chunk_splits = split_by_doc[chunk_doc]
    train_mask = chunk_splits == "train"
    validation_mask = chunk_splits == "validation"
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("Train and validation must both contain chunks")

    output_dir.mkdir(parents=True, exist_ok=True)
    all_search_rows = []
    timing_rows = []
    for experiment in config.FEATURE_CONFIGS:
        experiment_started = time.perf_counter()
        specs = selected_specs_for_experiment(experiment, selected_by_group)
        columns = [feature_index[spec] for spec in specs]
        x = matrix[:, columns]
        if x.shape[1] == 0:
            raise ValueError(f"Feature configuration '{experiment['name']}' is empty")
        print(
            f"[{experiment['name']}] {x.shape[1]} features, "
            f"{train_mask.sum()} train / {validation_mask.sum()} validation chunks",
            flush=True,
        )
        search_rows = []
        search_started = time.perf_counter()
        candidate_fit_seconds = 0.0
        for c in config.C_VALUES:
            classifier = make_classifier(c)
            candidate_fit_started = time.perf_counter()
            classifier.fit(x[train_mask], authors[chunk_doc[train_mask]])
            fit_seconds = time.perf_counter() - candidate_fit_started
            candidate_fit_seconds += fit_seconds
            metrics, *_ = evaluate_svm(
                classifier,
                x[validation_mask],
                chunk_doc[validation_mask],
                authors,
            )
            row = {
                "configuration": experiment["name"],
                "n_features": x.shape[1],
                "C": float(c),
                "fit_seconds": fit_seconds,
                **metrics,
            }
            search_rows.append(row)
            all_search_rows.append(row)
            print(
                f"  C={c:g}: validation doc macro-F1={metrics['doc_macro_f1']:.3f}, "
                f"doc acc={metrics['doc_acc']:.3f}, chunk acc={metrics['chunk_acc']:.3f}",
                flush=True,
            )
        search_seconds = time.perf_counter() - search_started

        best = max(
            search_rows,
            key=lambda row: (
                row["doc_macro_f1"],
                row["doc_acc"],
                row["chunk_acc"],
            ),
        )
        final_classifier = make_classifier(best["C"])
        final_mask = np.isin(chunk_splits, config.FINAL_TRAIN_SPLITS)
        final_fit_started = time.perf_counter()
        final_classifier.fit(x[final_mask], authors[chunk_doc[final_mask]])
        final_fit_seconds = time.perf_counter() - final_fit_started
        name = experiment["name"]
        dump(
            {
                "classifier": final_classifier,
                "feature_specs": specs,
                "configuration": experiment,
                "best_validation": best,
                "final_train_splits": config.FINAL_TRAIN_SPLITS,
            },
            output_dir / f"{name}.joblib",
        )
        pd.DataFrame([{
            "configuration": name,
            "n_features": x.shape[1],
            "selected_C": best["C"],
            "final_train_splits": "+".join(config.FINAL_TRAIN_SPLITS),
            "validation_search_seconds": search_seconds,
            "candidate_fit_seconds": candidate_fit_seconds,
            "final_fit_seconds": final_fit_seconds,
            "training_total_seconds": candidate_fit_seconds + final_fit_seconds,
            "validation_doc_macro_f1": best["doc_macro_f1"],
            "validation_doc_acc": best["doc_acc"],
            "validation_chunk_acc": best["chunk_acc"],
        }]).to_csv(output_dir / f"{name}_results.csv", index=False)
        elapsed_seconds = time.perf_counter() - experiment_started
        timing_rows.append({
            "configuration": name,
            "n_features": x.shape[1],
            "validation_search_seconds": search_seconds,
            "candidate_fit_seconds": candidate_fit_seconds,
            "final_fit_seconds": final_fit_seconds,
            "training_total_seconds": candidate_fit_seconds + final_fit_seconds,
            "total_seconds_including_validation_and_saving": elapsed_seconds,
        })
        print(
            f"[{name}] selected C={best['C']:g}, validation doc macro-F1="
            f"{best['doc_macro_f1']:.3f} | "
            f"validation search {search_seconds:.1f}s "
            f"({candidate_fit_seconds:.1f}s fitting candidates), "
            f"final fit {final_fit_seconds:.1f}s, "
            f"total {elapsed_seconds:.1f}s",
            flush=True,
        )

    pd.DataFrame(all_search_rows).to_csv(output_dir / "validation_search.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(output_dir / "training_times.csv", index=False)


def main() -> int:
    args = parse_args()
    pool_features = feature_pool_features(args.feature_pool)
    specs, selected_by_group = select_feature_specs(pool_features)
    print(f"Feature pool: {args.feature_pool}")
    print(f"Chunk size: {config.CHUNK_SIZE} BERT tokens")
    for experiment in config.FEATURE_CONFIGS:
        selected = selected_specs_for_experiment(experiment, selected_by_group)
        print(f"  {experiment['name']}: {len(selected)} feature(s)")
    if args.dry_run:
        print("Dry run: no chunking, model fitting, or test evaluation performed.")
        return 0

    doc_files = list_documents(args.masked_root, "none")
    check_split_design(doc_files)
    docs = doc_files[doc_files["split"].isin(("train", "validation"))].copy()
    paths = docs.pop("path")
    docs["text"] = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in paths
    ]
    chunks = tokenize_and_chunk_documents(docs)
    print(f"Prepared {len(chunks)} chunks from {len(docs)} documents.")
    matrix, feature_index = build_feature_matrix(chunks, specs)
    run_experiments(
        chunks,
        docs,
        matrix,
        feature_index,
        selected_by_group,
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
