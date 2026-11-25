#!/usr/bin/env python3
"""Evaluate saved stylometric LinearSVC models on the standard test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import svm_config as config
from bert.src.bert_frozen.frozen_svm import evaluate_svm
from bert.src.common.data import list_documents
from train_stylometric_svm import build_feature_matrix, tokenize_and_chunk_documents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved stylometric SVM models on the standard test split."
    )
    parser.add_argument("--masked-root", type=Path, default=config.MASKED_ROOT)
    parser.add_argument("--models-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_paths = sorted(args.models_dir.glob("*.joblib"))
    if not model_paths:
        raise FileNotFoundError(f"No .joblib models found in {args.models_dir}")

    documents = list_documents(args.masked_root, "none")
    documents = documents[documents["split"] == "test"].copy().reset_index(drop=True)
    if documents.empty:
        raise ValueError(f"No test documents found in {args.masked_root / 'none'}")

    paths = documents.pop("path")
    documents["text"] = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in paths
    ]
    chunks = tokenize_and_chunk_documents(documents)
    print(
        f"Evaluating {len(model_paths)} model(s) on {len(documents)} test documents "
        f"({len(chunks)} chunks), mask mode 'none' without genre filtering."
    )

    loaded_models = []
    all_specs = []
    for model_path in model_paths:
        artifact = load(model_path)
        if (
            not isinstance(artifact, dict)
            or "classifier" not in artifact
            or "feature_specs" not in artifact
        ):
            raise ValueError(f"{model_path} is missing classifier or feature_specs")
        feature_specs = [tuple(spec) for spec in artifact["feature_specs"]]
        if not feature_specs:
            raise ValueError(f"{model_path} contains no feature specifications")
        loaded_models.append((model_path, artifact, feature_specs))
        for spec in feature_specs:
            if spec not in all_specs:
                all_specs.append(spec)

    matrix, feature_index = build_feature_matrix(chunks, all_specs)
    chunk_doc = pd.Categorical(
        chunks["doc_id"],
        categories=documents["doc_id"],
        ordered=True,
    ).codes
    if (chunk_doc < 0).any():
        raise ValueError("A test chunk references a document absent from the source data")

    authors = documents["author"].to_numpy()
    scored_chunks = np.unique(chunk_doc)
    scored_doc_ids = documents.iloc[scored_chunks]["doc_id"].to_numpy()
    missing_docs = documents.loc[
        ~documents["doc_id"].isin(scored_doc_ids), "doc_id"
    ].tolist()
    output_rows = []
    prediction_rows = []
    for model_path, artifact, feature_specs in loaded_models:
        missing_specs = [spec for spec in feature_specs if spec not in feature_index]
        if missing_specs:
            raise ValueError(f"{model_path} requires unavailable features: {missing_specs[:3]}")

        model_name = artifact.get("configuration", {}).get(
            "name", model_path.stem
        )
        columns = [feature_index[spec] for spec in feature_specs]
        x = matrix[:, columns]
        if missing_docs:
            print(
                f"WARNING: {len(missing_docs)} test document(s) produced no chunks "
                f"and are excluded from {model_name} metrics."
            )

        metrics, evaluated_docs, true_authors, predicted_authors = evaluate_svm(
            artifact["classifier"],
            x,
            chunk_doc,
            authors,
        )
        chunk_counts = pd.Series(chunk_doc).value_counts().to_dict()
        for doc_idx, true_author, predicted_author in zip(
            evaluated_docs, true_authors, predicted_authors
        ):
            document = documents.iloc[int(doc_idx)]
            prediction_rows.append({
                "configuration": model_name,
                "doc_id": document["doc_id"],
                "true_author": true_author,
                "predicted_author": predicted_author,
                "correct": bool(true_author == predicted_author),
                "n_chunks": int(chunk_counts[int(doc_idx)]),
            })

        output_rows.append({
            "configuration": model_name,
            "model_file": model_path.name,
            "n_features": len(feature_specs),
            "C": float(artifact["classifier"].named_steps["linearsvc"].C),
            "test_documents": len(documents),
            "evaluated_documents": len(evaluated_docs),
            "documents_without_chunks": len(missing_docs),
            **{f"test_{name}": value for name, value in metrics.items()},
        })
        print(
            f"[{model_name}] doc macro-F1={metrics['doc_macro_f1']:.3f}, "
            f"doc acc={metrics['doc_acc']:.3f}, "
            f"chunk acc={metrics['chunk_acc']:.3f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(args.output_dir / "test_results.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        args.output_dir / "test_predictions.csv", index=False
    )
    print(f"Results saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
