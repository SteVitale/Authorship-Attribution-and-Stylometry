"""
HLT Group 12
Raw vs. Cleaned Text Experiment

Compares normalized text with conservatively cleaned text
using lowercase character n-grams.

Training and poetry validation only.
Nonfiction test data is excluded.
"""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "traditional_stylometry_final" / "outputs"

sys.path.insert(0, str(PROJECT_ROOT / "feature_extraction"))

import extract_features as pipeline


NGRAM_SIZES = [3, 4, 5]
MAX_FEATURES = 5000
MIN_DF = 5

SVM_C = 1.0
MAX_ITER = 50000
RANDOM_SEED = 42


def clean_text(text):
    """
    Conservatively remove clearly identifiable formatting
    artifacts while preserving literary content.

    This is an experimental cleaning heuristic, not a
    claim that every removed pattern is non-authorial.
    """

    # Remove standalone Gutenberg-style decorative separators.
    text = re.sub(
        r"(?m)^\s*[*=_\-]{4,}\s*$",
        " ",
        text,
    )

    # Remove standalone page-number lines.
    text = re.sub(
        r"(?m)^\s*(?:page\s+)?\d{1,4}\s*$",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def prepare_data():

    feature_module = pipeline.load_feature_module()

    manifest = pipeline.load_manifest()

    pipeline.validate_experimental_design(manifest)

    chunks = pipeline.generate_book_chunks(
        manifest,
        feature_module,
    )

    selected = pipeline.balanced_sample(chunks)

    # Only training and validation enter this experiment.
    selected = selected[
        selected["split"].isin(["train", "validation"])
    ]

    train = selected[selected["split"] == "train"].copy()
    validation = selected[
        selected["split"] == "validation"
    ].copy()

    return feature_module, train, validation


def run_experiment(
    train_texts,
    validation_texts,
    y_train,
    y_validation,
    ngram_size,
    text_setting,
):

    if text_setting == "raw_normalized":
        processed_train = train_texts
        processed_validation = validation_texts

    elif text_setting == "cleaned":
        processed_train = [
            clean_text(text) for text in train_texts
        ]
        processed_validation = [
            clean_text(text) for text in validation_texts
        ]

    else:
        raise ValueError(f"Unknown text setting: {text_setting}")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(ngram_size, ngram_size),
        lowercase=True,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train = vectorizer.fit_transform(processed_train)
    X_validation = vectorizer.transform(processed_validation)

    model = LinearSVC(
        C=SVM_C,
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    return {
        "text_setting": text_setting,
        "ngram_size": ngram_size,
        "feature_budget": MAX_FEATURES,
        "actual_features": len(
            vectorizer.get_feature_names_out()
        ),
        "accuracy": accuracy_score(
            y_validation,
            predictions,
        ),
        "macro_f1": f1_score(
            y_validation,
            predictions,
            average="macro",
        ),
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _, train, validation = prepare_data()

    train_texts = train["text"].tolist()
    validation_texts = validation["text"].tolist()

    y_train = train["author"].tolist()
    y_validation = validation["author"].tolist()

    results = []

    for text_setting in ["raw_normalized", "cleaned"]:

        for ngram_size in NGRAM_SIZES:

            print(
                f"\nRunning {text_setting}, "
                f"{ngram_size}-gram..."
            )

            result = run_experiment(
                train_texts,
                validation_texts,
                y_train,
                y_validation,
                ngram_size,
                text_setting,
            )

            results.append(result)

            print(f"Accuracy: {result['accuracy']:.4f}")
            print(f"Macro F1: {result['macro_f1']:.4f}")

    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "text_cleaning_comparison.csv"

    results_df.to_csv(output_path, index=False)

    print("\nFINAL RAW VS CLEANED COMPARISON")
    print("=" * 70)

    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")
    print("NONFICTION TEST SET WAS NOT USED.")


if __name__ == "__main__":
    main()
