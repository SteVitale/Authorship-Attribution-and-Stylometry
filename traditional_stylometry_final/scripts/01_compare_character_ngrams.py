"""
HLT Group 12
Traditional Stylometry: Character N-gram Comparison

Compares lowercase character 3-grams, 4-grams and 5-grams
using identical training and validation samples.

Feature budgets: 3000, 5000, 8000 and 12000.

The vocabulary and IDF are fitted exclusively on training data.
The nonfiction test set is not loaded or evaluated.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "traditional_stylometry_final"
    / "outputs"
)

CONFIG_DIR = (
    PROJECT_ROOT
    / "traditional_stylometry_final"
    / "configs"
)

FEATURE_EXTRACTION_DIR = PROJECT_ROOT / "feature_extraction"

sys.path.insert(0, str(FEATURE_EXTRACTION_DIR))

import extract_features as data_pipeline


NGRAM_SIZES = [3, 4, 5]

FEATURE_BUDGETS = [
    3000,
    5000,
    8000,
    12000,
]

MIN_DF = 5

SVM_C = 1.0
MAX_ITER = 50000
RANDOM_SEED = 42


# ============================================================
# 2. LOAD EXPERIMENTAL DATA
# ============================================================

def prepare_data():

    feature_module = data_pipeline.load_feature_module()

    manifest = data_pipeline.load_manifest()

    data_pipeline.validate_experimental_design(manifest)

    chunks = data_pipeline.generate_book_chunks(
        manifest,
        feature_module,
    )

    selected = data_pipeline.balanced_sample(chunks)

    train = (
        selected[selected["split"] == "train"]
        .reset_index(drop=True)
    )

    validation = (
        selected[selected["split"] == "validation"]
        .reset_index(drop=True)
    )

    print("\nEXPERIMENTAL DATA")
    print("=" * 65)

    print(f"Training chunks: {len(train)}")
    print(f"Validation chunks: {len(validation)}")

    print("\nTraining distribution:")
    print(train["author"].value_counts().sort_index())

    print("\nValidation distribution:")
    print(validation["author"].value_counts().sort_index())

    return train, validation


# ============================================================
# 3. CHARACTER N-GRAM EXPERIMENT
# ============================================================

def run_experiment(
    train_texts,
    validation_texts,
    y_train,
    y_validation,
    ngram_size,
    feature_budget,
):

    print("\n" + "=" * 65)

    print(
        f"EXPERIMENT: {ngram_size}-GRAM | "
        f"FEATURE BUDGET: {feature_budget}"
    )

    print("=" * 65)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(ngram_size, ngram_size),
        lowercase=True,
        max_features=feature_budget,
        min_df=MIN_DF,
        sublinear_tf=True,
        dtype=np.float32,
    )

    # Fit vocabulary and IDF using training data only.
    X_train = vectorizer.fit_transform(train_texts)

    # Transform validation using the fitted vocabulary.
    X_validation = vectorizer.transform(validation_texts)

    actual_features = len(
        vectorizer.get_feature_names_out()
    )

    print(f"Requested features: {feature_budget}")
    print(f"Actual features: {actual_features}")

    model = LinearSVC(
        C=SVM_C,
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(
        y_validation,
        predictions,
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
    )

    weighted_f1 = f1_score(
        y_validation,
        predictions,
        average="weighted",
    )

    balanced_acc = balanced_accuracy_score(
        y_validation,
        predictions,
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    return {
        "ngram_size": ngram_size,
        "feature_budget": feature_budget,
        "actual_features": actual_features,
        "min_df": MIN_DF,
        "lowercase": True,
        "classifier": "LinearSVC",
        "svm_C": SVM_C,
        "max_iter": MAX_ITER,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
    }


# ============================================================
# 4. RUN ALL EXPERIMENTS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    train, validation = prepare_data()

    train_texts = train["text"].tolist()
    validation_texts = validation["text"].tolist()

    y_train = train["author"].tolist()
    y_validation = validation["author"].tolist()

    results = []

    total_experiments = (
        len(NGRAM_SIZES) * len(FEATURE_BUDGETS)
    )

    experiment_number = 0

    for ngram_size in NGRAM_SIZES:

        for feature_budget in FEATURE_BUDGETS:

            experiment_number += 1

            print(
                f"\nEXPERIMENT {experiment_number}"
                f"/{total_experiments}"
            )

            result = run_experiment(
                train_texts,
                validation_texts,
                y_train,
                y_validation,
                ngram_size,
                feature_budget,
            )

            results.append(result)

    # ========================================================
    # 5. SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["macro_f1", "accuracy"],
        ascending=False,
    )

    output_path = (
        OUTPUT_DIR / "character_ngram_comparison.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    # Save experimental configuration.
    config = {
        "ngram_sizes": NGRAM_SIZES,
        "feature_budgets": FEATURE_BUDGETS,
        "min_df": MIN_DF,
        "lowercase": True,
        "classifier": "LinearSVC",
        "svm_C": SVM_C,
        "max_iter": MAX_ITER,
        "random_seed": RANDOM_SEED,
        "training_genres": [
            "fiction",
            "drama",
            "letters",
        ],
        "validation_genre": "poetry",
        "test_genre": "nonfiction",
        "test_set_used": False,
        "vocabulary_fitted_on": "training_only",
    }

    config_path = (
        CONFIG_DIR / "ngram_comparison_config.json"
    )

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    # ========================================================
    # 6. DISPLAY FINAL RANKING
    # ========================================================

    print("\n" + "=" * 80)
    print("FINAL CHARACTER N-GRAM COMPARISON")
    print("=" * 80)

    print(
        results_df[
            [
                "ngram_size",
                "feature_budget",
                "actual_features",
                "accuracy",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(index=False)
    )

    print("\nBEST CONFIGURATION")
    print("-" * 65)

    print(results_df.iloc[0].to_string())

    print(f"\nResults saved: {output_path}")
    print(f"Configuration saved: {config_path}")

    print("\nNONFICTION TEST SET WAS NOT USED.")


if __name__ == "__main__":
    main()
