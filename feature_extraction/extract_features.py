"""
Stylometric Feature Extraction Pipeline
HLT Group 12 — Authorship Attribution

Loads the prepared SPGC dataset and extracts stylometric
features for authorship attribution experiments.
"""

from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
import joblib


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Locate the project directories independently of the
# directory from which this script is executed.

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT / "dataset" / "final_dataset" / "dataset"
)

OUTPUT_DIR = PROJECT_ROOT / "feature_extraction" / "outputs"

# Existing implementation containing the feature extraction
# algorithms that our pipeline will reuse.

FEATURE_MODULE_PATH = (
    PROJECT_ROOT / "feature_extraction" / "stylometry_features-2.py"
)

# Target number of chunks for each author in each split.

TARGET_CHUNKS = {
    "train": 243,
    "validation": 57,
    "test": 141,
}

# Fixed random seed ensures reproducible sampling.

RANDOM_SEED = 42

# Character 3-gram configuration.

CHAR_TOP_K = 3000
CHAR_MIN_DF = 5

# Expected number of authors in the experiment.

EXPECTED_AUTHORS = 10


# ============================================================
# 2. LOAD FEATURE EXTRACTION MODULE
# ============================================================

def load_feature_module():
    """
    Dynamically load the existing stylometric feature
    extraction implementation.
    """

    spec = importlib.util.spec_from_file_location(
        "stylometry_features",
        FEATURE_MODULE_PATH
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Could not load the feature extraction module."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


# ============================================================
# 3. LOAD AND VALIDATE DATASET MANIFEST
# ============================================================

def load_manifest():
    """
    Load dataset metadata and verify that all required
    columns are available.
    """

    manifest_path = DATASET_ROOT / "dataset_manifest.csv"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}"
        )

    manifest = pd.read_csv(manifest_path)

    required_columns = {
        "split",
        "author",
        "genre",
        "gutenberg_id",
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Missing required manifest columns: {missing}"
        )

    print("\nDATASET SUMMARY")
    print("----------------------------")
    print(f"Total books: {len(manifest)}")
    print(f"Number of authors: {manifest['author'].nunique()}")

    return manifest
# ============================================================
# 4. GENERATE CHUNKS FROM BOOKS
# ============================================================

def generate_book_chunks(manifest, feature_module):
    """
    Read each book and divide it into approximately 1,000-word
    chunks using sentence boundaries.

    Each chunk retains its author, genre, split and book ID.
    """

    records = []

    print("\nGENERATING TEXT CHUNKS")
    print("----------------------------")

    for _, book in manifest.iterrows():

        split = book["split"]
        author = book["author"]
        genre = book["genre"]
        book_id = str(int(book["gutenberg_id"]))

        book_path = (
            DATASET_ROOT
            / split
            / author
            / f"{book_id}.txt"
        )

        if not book_path.exists():
            raise FileNotFoundError(
                f"Book file not found: {book_path}"
            )

        # Read the original text and remove Gutenberg headers.
        text = book_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        text = feature_module.strip_gutenberg(text)

        # Generate chunks using the existing implementation.
        chunks = feature_module.chunk_text(
            text,
            n_words=1000,
            max_chunks=None
        )

        for chunk_index, chunk in enumerate(chunks):

            records.append({
                "author": author,
                "genre": genre,
                "split": split,
                "book_id": book_id,
                "chunk_id": chunk_index,
                "text": chunk,
            })

    chunks_df = pd.DataFrame(records)

    print(f"Books processed: {len(manifest)}")
    print(f"Chunks generated: {len(chunks_df)}")

    print("\nAvailable chunks by split:")
    print(chunks_df.groupby("split").size())

    return chunks_df


# ============================================================
# 5. BALANCED CHUNK SAMPLING
# ============================================================

def select_evenly_spaced(items, count):
    """
    Select approximately evenly spaced items from a sequence.

    This avoids selecting only the beginning of a book.
    """

    if count > len(items):
        raise ValueError(
            "Requested sample exceeds available items."
        )

    if count == len(items):
        return list(items)

    indices = np.linspace(
        0,
        len(items) - 1,
        count
    ).round().astype(int)

    return [items[i] for i in indices]


def balanced_sample(chunks_df):
    """
    Select a fixed number of chunks per author and split.

    Allocate samples proportionally across books and select
    evenly spaced chunks within each book.
    """

    selected_groups = []

    print("\nBALANCED CHUNK SELECTION")
    print("----------------------------")

    authors = sorted(chunks_df["author"].unique())

    if len(authors) != EXPECTED_AUTHORS:
        raise ValueError(
            f"Expected {EXPECTED_AUTHORS} authors, "
            f"found {len(authors)}."
        )

    for split, target in TARGET_CHUNKS.items():

        for author in authors:

            group = chunks_df[
                (chunks_df["split"] == split)
                & (chunks_df["author"] == author)
            ]

            book_groups = {
                book_id: book_df.sort_values("chunk_id").to_dict("records")
                for book_id, book_df in group.groupby("book_id")
            }

            capacities = {
                book_id: len(items)
                for book_id, items in book_groups.items()
            }

            total_available = sum(capacities.values())

            if total_available < target:
                raise ValueError(
                    f"Insufficient chunks for {author} in {split}."
                )

            # Calculate proportional allocations across books.
            quotas = {
                book_id: int(target * capacity / total_available)
                for book_id, capacity in capacities.items()
            }

            # Distribute remaining chunks using largest remainders.
            remaining = target - sum(quotas.values())

            ranking = sorted(
                capacities,
                key=lambda book_id: (
                    target * capacities[book_id] / total_available
                    - quotas[book_id]
                ),
                reverse=True,
            )

            for book_id in ranking[:remaining]:
                quotas[book_id] += 1

            # Select evenly spaced chunks from each book.
            selected = []

            for book_id, quota in quotas.items():

                if quota == 0:
                    continue

                book_chunks = book_groups[book_id]

                selected.extend(
                    select_evenly_spaced(book_chunks, quota)
                )

            selected_groups.extend(selected)

            print(
                f"{split:10} | {author:40} | "
                f"{total_available:5} available | "
                f"{len(selected):3} selected"
            )

    selected_df = pd.DataFrame(selected_groups)

    return selected_df
# ============================================================
# 6. INITIALIZE THE STYLOMETRIC FEATURE EXTRACTOR
# ============================================================

def initialize_extractor(feature_module, train_texts):
    """
    Initialize and fit the feature extractor using training
    texts only.

    Character 3-gram vocabulary and IDF weights are learned
    exclusively from the training split.
    """

    extractor = feature_module.StylometricExtractor(
        char_ngram_range=(3, 3),
        char_top_k=CHAR_TOP_K,
        char_min_df=CHAR_MIN_DF,
        char_lowercase=False,
        use_char=True,
        richness_window=1000,
        use_syntax=False,
    )

    print("\nFITTING FEATURE EXTRACTOR")
    print("----------------------------")
    print(f"Training chunks: {len(train_texts)}")
    print("Character n-gram range: 3")
    print(f"Maximum character features: {CHAR_TOP_K}")
    print("POS and syntax features: Disabled")

    extractor.fit(train_texts)

    print(f"Total extracted feature dimensions: "
          f"{len(extractor.feature_names_)}")

    return extractor


# ============================================================
# 7. EXTRACT FEATURES FOR EACH DATA SPLIT
# ============================================================

def extract_split_features(selected_df, extractor):
    """
    Transform training, validation and test chunks into
    numerical feature matrices.

    The fitted extractor is reused for every split.
    """

    feature_matrices = {}
    metadata_matrices = {}

    for split in ["train", "validation", "test"]:

        split_df = (
            selected_df[selected_df["split"] == split]
            .reset_index(drop=True)
        )

        texts = split_df["text"].tolist()

        print(f"\nEXTRACTING {split.upper()} FEATURES")
        print("----------------------------")
        print(f"Number of chunks: {len(texts)}")

        # Apply the already-fitted feature extractor.
        features = extractor.transform(texts)

        feature_matrices[split] = features

        # Keep labels and book information separate from features.
        metadata_matrices[split] = split_df[
            [
                "author",
                "genre",
                "split",
                "book_id",
                "chunk_id",
            ]
        ].copy()

        print(f"Feature matrix shape: {features.shape}")

    return feature_matrices, metadata_matrices


# ============================================================
# 8. CREATE FEATURE METADATA
# ============================================================

def create_feature_metadata(extractor):
    """
    Record the feature family associated with each feature.
    """

    feature_records = []

    for feature_name in extractor.feature_names_:

        if feature_name.startswith("lex_"):
            family = "lexical"

        elif feature_name.startswith("fw_"):
            family = "function_words"

        elif feature_name.startswith("char_"):
            family = "character_3grams"

        elif feature_name.startswith("rich_"):
            family = "vocabulary_richness"

        elif feature_name.startswith("punct_"):
            family = "punctuation"

        else:
            family = "other"

        feature_records.append({
            "feature_name": feature_name,
            "feature_family": family,
        })

    return pd.DataFrame(feature_records)


# ============================================================
# 9. SAVE FEATURE MATRICES AND METADATA
# ============================================================

def save_outputs(
    feature_matrices,
    metadata_matrices,
    extractor,
):
    """
    Save the extracted feature matrices, corresponding
    metadata, feature descriptions and fitted extractor.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "validation", "test"]:

        features = feature_matrices[split]
        metadata = metadata_matrices[split]

        # Add author and book information to each feature row.
        output = pd.concat(
            [metadata.reset_index(drop=True),
             features.reset_index(drop=True)],
            axis=1,
        )

        output_path = OUTPUT_DIR / f"{split}_features.csv"

        output.to_csv(output_path, index=False)

        print(f"Saved: {output_path}")

    # Save the feature-family mapping.
    feature_metadata = create_feature_metadata(extractor)

    feature_metadata.to_csv(
        OUTPUT_DIR / "feature_metadata.csv",
        index=False,
    )

    # Save the fitted extractor so the same vocabulary and
    # IDF weights can be reused later.
    joblib.dump(
        extractor,
        OUTPUT_DIR / "extractor.joblib",
    )

    print("\nFEATURE METADATA AND EXTRACTOR SAVED")
# ============================================================
# 10. VALIDATE EXPERIMENTAL DESIGN
# ============================================================

def validate_experimental_design(manifest):
    """
    Verify that the dataset follows the intended
    cross-genre experimental design.
    """

    expected_genres = {
        "train": {"fiction", "drama", "letters"},
        "validation": {"poetry"},
        "test": {"nonfiction"},
    }

    for split, allowed_genres in expected_genres.items():

        actual_genres = set(
            manifest.loc[
                manifest["split"] == split, "genre"
            ].dropna().str.lower()
        )

        if actual_genres != allowed_genres:
            raise ValueError(
                f"Unexpected genres in {split}: {actual_genres}"
            )

    print("\nEXPERIMENTAL DESIGN VERIFIED")
    print("----------------------------")
    print("Training: fiction, drama, letters")
    print("Validation: poetry")
    print("Testing: nonfiction")


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():
    """
    Execute the complete stylometric feature extraction
    pipeline.
    """

    print("=" * 60)
    print("HLT GROUP 12")
    print("STYLOMETRIC FEATURE EXTRACTION")
    print("=" * 60)

    # Load the existing feature extraction implementation.
    feature_module = load_feature_module()

    # Load and validate dataset metadata.
    manifest = load_manifest()

    validate_experimental_design(manifest)

    # Generate approximately 1,000-word chunks from books.
    chunks_df = generate_book_chunks(
        manifest,
        feature_module,
    )

    # Select the required balanced number of chunks.
    selected_df = balanced_sample(chunks_df)

    # Separate training texts for fitting the extractor.
    train_texts = selected_df.loc[
        selected_df["split"] == "train",
        "text",
    ].tolist()

    # Learn the feature representation using training data only.
    extractor = initialize_extractor(
        feature_module,
        train_texts,
    )

    # Transform training, validation and test data.
    feature_matrices, metadata_matrices = (
        extract_split_features(
            selected_df,
            extractor,
        )
    )

    # Export feature matrices and fitted extractor.
    save_outputs(
        feature_matrices,
        metadata_matrices,
        extractor,
    )

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()