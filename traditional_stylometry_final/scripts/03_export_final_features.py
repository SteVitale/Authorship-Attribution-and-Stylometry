"""
HLT Group 12
Traditional Stylometry: Final Feature Export

Exports lowercase character 3-, 4- and 5-gram TF-IDF
representations using the established balanced samples.

Vocabulary and IDF are fitted on training data only.
Validation is transformed using the training vocabulary.
The nonfiction test set is not loaded or exported.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_EXTRACTION_DIR = PROJECT_ROOT / "feature_extraction"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "traditional_stylometry_final"
    / "outputs"
    / "final_features"
)

sys.path.insert(0, str(FEATURE_EXTRACTION_DIR))

import extract_features as data_pipeline


NGRAM_SIZES = [3, 4, 5]
FEATURE_BUDGET = 12000

MIN_DF = 5
RANDOM_SEED = 42


# ============================================================
# 2. PREPARE TRAINING AND VALIDATION DATA
# ============================================================

def prepare_data():

    feature_module = data_pipeline.load_feature_module()

    manifest = data_pipeline.load_manifest()

    data_pipeline.validate_experimental_design(manifest)

    # Generate chunks using the established pipeline.
    chunks = data_pipeline.generate_book_chunks(
        manifest,
        feature_module,
    )

    # Preserve the established deterministic balancing method.
    selected = data_pipeline.balanced_sample(chunks)

    # Only training and validation are retained.
    train = (
        selected[selected["split"] == "train"]
        .copy()
        .reset_index(drop=True)
    )

    validation = (
        selected[selected["split"] == "validation"]
        .copy()
        .reset_index(drop=True)
    )

    expected_train = 2430
    expected_validation = 570

    if len(train) != expected_train:
        raise ValueError(
            f"Expected {expected_train} training chunks, "
            f"found {len(train)}."
        )

    if len(validation) != expected_validation:
        raise ValueError(
            f"Expected {expected_validation} validation chunks, "
            f"found {len(validation)}."
        )

    print("\nFINAL DATASET")
    print("=" * 65)
    print(f"Training samples:   {len(train)}")
    print(f"Validation samples: {len(validation)}")
    print("Test samples:       0 (not exported)")

    return train, validation


# ============================================================
# 3. SAVE SAMPLE METADATA
# ============================================================

def save_metadata(train, validation, output_dir):

    metadata_columns = [
        "author",
        "genre",
        "split",
        "book_id",
        "chunk_id",
    ]

    train[metadata_columns].to_csv(
        output_dir / "train_metadata.csv",
        index=False,
    )

    validation[metadata_columns].to_csv(
        output_dir / "validation_metadata.csv",
        index=False,
    )

    pd.DataFrame({
        "label": sorted(train["author"].unique())
    }).to_csv(
        output_dir / "class_labels.csv",
        index=False,
    )


# ============================================================
# 4. EXPORT ONE CHARACTER N-GRAM REPRESENTATION
# ============================================================

def export_representation(
    train,
    validation,
    ngram_size,
):

    representation_name = f"char_{ngram_size}gram"

    output_dir = OUTPUT_DIR / representation_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"EXPORTING {representation_name.upper()}")
    print("=" * 70)

    train_texts = train["text"].tolist()
    validation_texts = validation["text"].tolist()

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(ngram_size, ngram_size),
        lowercase=True,
        max_features=FEATURE_BUDGET,
        min_df=MIN_DF,
        sublinear_tf=True,
        dtype=np.float32,
    )

    # Fit exclusively on training texts.
    X_train = vectorizer.fit_transform(train_texts)

    # Validation uses the fitted training vocabulary.
    X_validation = vectorizer.transform(validation_texts)

    feature_names = vectorizer.get_feature_names_out()

    print(f"Training matrix:   {X_train.shape}")
    print(f"Validation matrix: {X_validation.shape}")
    print(f"Actual features:   {len(feature_names)}")

    # Save sparse matrices.
    save_npz(
        output_dir / "X_train.npz",
        X_train,
        compressed=True,
    )

    save_npz(
        output_dir / "X_validation.npz",
        X_validation,
        compressed=True,
    )

    # Save labels in the same row order as the matrices.
    pd.DataFrame({
        "author": train["author"]
    }).to_csv(
        output_dir / "y_train.csv",
        index=False,
    )

    pd.DataFrame({
        "author": validation["author"]
    }).to_csv(
        output_dir / "y_validation.csv",
        index=False,
    )

    # Save feature names in exact matrix column order.
    pd.DataFrame({
        "feature_index": np.arange(len(feature_names)),
        "feature_name": feature_names,
    }).to_csv(
        output_dir / "feature_names.csv",
        index=False,
    )

    # Save the fitted vectorizer for reproducibility.
    joblib.dump(
        vectorizer,
        output_dir / "vectorizer.joblib",
    )

    # Save configuration.
    config = {
        "representation": representation_name,
        "analyzer": "char",
        "ngram_range": [ngram_size, ngram_size],
        "lowercase": True,
        "max_features": FEATURE_BUDGET,
        "actual_features": len(feature_names),
        "min_df": MIN_DF,
        "sublinear_tf": True,
        "dtype": "float32",
        "classifier": "not included",
        "training_samples": len(train),
        "validation_samples": len(validation),
        "vocabulary_fitted_on": "training_only",
        "test_set_used": False,
        "random_seed": RANDOM_SEED,
    }

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, indent=4)

    print(f"Saved to: {output_dir}")


# ============================================================
# 5. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation = prepare_data()

    save_metadata(
        train,
        validation,
        OUTPUT_DIR,
    )

    for ngram_size in NGRAM_SIZES:

        export_representation(
            train,
            validation,
            ngram_size,
        )

    print("\n" + "=" * 70)
    print("FINAL FEATURE EXPORT COMPLETED")
    print("=" * 70)

    print(f"Output directory: {OUTPUT_DIR}")
    print("Representations: 3-gram, 4-gram, 5-gram")
    print("Training vocabulary: training only")
    print("Test set: not used")


if __name__ == "__main__":
    main()
