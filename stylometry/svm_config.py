"""Configuration for stylometric LinearSVC experiments.

Each feature group is selected from dataset_none_train_features.json. Integer
limits keep the most frequent pool entries; None keeps the entire group.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MASKED_ROOT = REPO_ROOT / "dataset/stylometry_dataset_full_train"
FEATURE_POOL = Path(__file__).resolve().parent / "dataset_full_train_none_features.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "svm_outputs"

MODEL_NAME = "bert-base-cased"
CHUNK_SIZE = 510
FINAL_TRAIN_SPLITS = ("train", "validation")

# Grid search is run on train -> validation. The selected C is then refit on
# FINAL_TRAIN_SPLITS. The test split is reserved for a later, deliberate evaluation.
C_VALUES = (
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2,
    0.1, 0.3, 1.0, 3.0, 10.0,
)
SVM_TOL = 1e-4
SVM_MAX_ITER = 5000
SEED = 42

# Available pool groups:
#   character_ngrams.3 / .4 / .5
#   word_ngrams.2
#   function_word_counts
#   punctuation_counts
#   surface_statistics
#   lexical_statistics
# Limits select the top-N features in the pool's saved frequency order.
FEATURE_CONFIGS = (
    {
        "name": "char_3gram_4000",
        "groups": {"character_ngrams.3": 4000},
    },
    # {
    #     "name": "char_4gram_4000",
    #     "groups": {"character_ngrams.4": 4000},
    # },
    # {
    #     "name": "char_5gram_4000",
    #     "groups": {"character_ngrams.5": 4000},
    # },
    # {
    #     "name": "function_words",
    #     "groups": {"function_word_counts": None},
    # },
    # {
    #     "name": "word_2gram_4000",
    #     "groups": {"word_ngrams.2": 4000},
    # },
    # {
    #     "name": "classic_combo",
    #     "groups": {
    #         "character_ngrams.3": 4000-210,
    #         "function_word_counts": None,
    #         "punctuation_counts": None,
    #         "surface_statistics": None,
    #         "lexical_statistics": None,
    #     },
    # },
)
