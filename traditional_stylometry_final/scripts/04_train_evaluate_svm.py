"""
HLT Group 12
Traditional Stylometry: Final SVM Training and Evaluation

Trains a LinearSVC classifier using the selected character
4-gram TF-IDF representation.

Training and validation matrices are loaded from the exported
feature package. The nonfiction test samples are reconstructed
using the established deterministic sampling pipeline.

The fitted vectorizer is never refitted on validation or test data.
"""

from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT
    / "traditional_stylometry_final"
    / "outputs"
    / "final_features"
    / "char_4gram"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "traditional_stylometry_final"
    / "outputs"
    / "svm_baseline"
)

FEATURE_EXTRACTION_DIR = (
    PROJECT_ROOT / "feature_extraction"
)

sys.path.insert(0, str(FEATURE_EXTRACTION_DIR))

import extract_features as pipeline


RANDOM_SEED = 42
SVM_C = 1.0
MAX_ITER = 50000

EXPECTED_TRAIN = 2430
EXPECTED_VALIDATION = 570
EXPECTED_TEST = 1410

MODEL_NAME = "LinearSVC_char_4gram_12000"


# ============================================================
# 2. LOAD TRAINING AND VALIDATION FEATURES
# ============================================================

def load_training_features():

    print("\nLOADING EXPORTED FEATURES")
    print("=" * 65)

    X_train = load_npz(FEATURE_DIR / "X_train.npz")
    X_validation = load_npz(
        FEATURE_DIR / "X_validation.npz"
    )

    y_train = pd.read_csv(
        FEATURE_DIR / "y_train.csv"
    )["author"]

    y_validation = pd.read_csv(
        FEATURE_DIR / "y_validation.csv"
    )["author"]

    vectorizer = joblib.load(
        FEATURE_DIR / "vectorizer.joblib"
    )

    if X_train.shape[0] != EXPECTED_TRAIN:
        raise ValueError("Unexpected training matrix size.")

    if X_validation.shape[0] != EXPECTED_VALIDATION:
        raise ValueError("Unexpected validation matrix size.")

    if X_train.shape[1] != 12000:
        raise ValueError("Unexpected feature dimension.")

    if X_train.shape[0] != len(y_train):
        raise ValueError("Training labels do not match matrix.")

    if X_validation.shape[0] != len(y_validation):
        raise ValueError("Validation labels do not match matrix.")

    print("Training matrix:", X_train.shape)
    print("Validation matrix:", X_validation.shape)
    print("Number of authors:", y_train.nunique())

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        vectorizer,
    )


# ============================================================
# 3. RECONSTRUCT NONFICTION TEST FEATURES
# ============================================================

def load_test_features(vectorizer):

    print("\nRECONSTRUCTING NONFICTION TEST DATA")
    print("=" * 65)

    feature_module = pipeline.load_feature_module()

    manifest = pipeline.load_manifest()

    pipeline.validate_experimental_design(manifest)

    chunks = pipeline.generate_book_chunks(
        manifest,
        feature_module,
    )

    selected = pipeline.balanced_sample(chunks)

    test = (
        selected[selected["split"] == "test"]
        .copy()
        .reset_index(drop=True)
    )

    if len(test) != EXPECTED_TEST:
        raise ValueError(
            f"Expected {EXPECTED_TEST} test samples, "
            f"found {len(test)}."
        )

    X_test = vectorizer.transform(
        test["text"].tolist()
    )

    y_test = test["author"].reset_index(drop=True)

    if X_test.shape[1] != 12000:
        raise ValueError("Test feature dimension mismatch.")

    print("Test matrix:", X_test.shape)
    print("Test authors:", y_test.nunique())

    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    return X_test, y_test, test


# ============================================================
# 4. EVALUATION AND REPORT EXPORT
# ============================================================

def evaluate_model(model, X, y, split_name, metadata=None):

    predictions = model.predict(X)

    labels = sorted(y.unique())

    metrics = {
        "split": split_name,
        "samples": len(y),
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro"
        ),
        "weighted_f1": f1_score(
            y, predictions, average="weighted"
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),
    }

    print(f"\n{split_name.upper()} RESULTS")
    print("=" * 65)

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    report = classification_report(
        y,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        OUTPUT_DIR / f"{split_name}_classification_report.csv"
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=labels,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    confusion_df.to_csv(
        OUTPUT_DIR / f"{split_name}_confusion_matrix.csv"
    )

    predictions_df = pd.DataFrame({
        "true_author": y.to_numpy(),
        "predicted_author": predictions,
        "correct": y.to_numpy() == predictions,
    })

    if metadata is not None:
        for column in ["book_id", "chunk_id", "genre"]:
            if column in metadata.columns:
                predictions_df[column] = (
                    metadata[column].to_numpy()
                )

    predictions_df.to_csv(
        OUTPUT_DIR / f"{split_name}_predictions.csv",
        index=False,
    )

    return metrics


# ============================================================
# 5. MAIN TRAINING PIPELINE
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        vectorizer,
    ) = load_training_features()

    # --------------------------------------------------------
    # Train the selected classifier
    # --------------------------------------------------------

    print("\nTRAINING LINEAR SVM")
    print("=" * 65)

    model = LinearSVC(
        C=SVM_C,
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
    )

    model.fit(X_train, y_train)

    print("Training completed.")

    # --------------------------------------------------------
    # Validation evaluation
    # --------------------------------------------------------

    validation_metrics = evaluate_model(
        model,
        X_validation,
        y_validation,
        "validation",
    )

    # --------------------------------------------------------
    # Save the trained classifier
    # --------------------------------------------------------

    model_path = OUTPUT_DIR / "trained_model.joblib"

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)

    # --------------------------------------------------------
    # Reconstruct and evaluate the untouched test set
    # --------------------------------------------------------

    X_test, y_test, test_metadata = load_test_features(
        vectorizer
    )

    test_metrics = evaluate_model(
        model,
        X_test,
        y_test,
        "test",
        test_metadata,
    )

    # --------------------------------------------------------
    # Save final metrics and configuration
    # --------------------------------------------------------

    all_metrics = {
        "model": MODEL_NAME,
        "classifier": "LinearSVC",
        "ngram_size": 4,
        "feature_budget": 12000,
        "svm_C": SVM_C,
        "max_iter": MAX_ITER,
        "random_seed": RANDOM_SEED,
        "validation": validation_metrics,
        "test": test_metrics,
        "test_used_for_selection": False,
    }

    with open(
        OUTPUT_DIR / "final_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_metrics,
            file,
            indent=4,
        )

    pd.DataFrame([
        validation_metrics,
        test_metrics,
    ]).to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL SVM PIPELINE COMPLETED")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Validation accuracy:",
          f"{validation_metrics['accuracy']:.4f}")
    print("Validation macro F1:",
          f"{validation_metrics['macro_f1']:.4f}")
    print("Test accuracy:",
          f"{test_metrics['accuracy']:.4f}")
    print("Test macro F1:",
          f"{test_metrics['macro_f1']:.4f}")

    print("\nOutputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
