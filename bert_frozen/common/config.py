"""All settings of the pipeline in one place."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Data: ONE ROW PER DOCUMENT (chunking is done by the pipeline) ---
    data_path: str = "../data/processed/documents.csv"
    text_col: str = "text"             # full text of the document
    label_col: str = "author"          # author name
    doc_col: str = "doc_id"            # unique id of the document
    genre_col: str = "genre"           # genre of the document (cross_genre mode)

    # --- Splits (always done on documents, before chunking) ---
    split_mode: str = "random"         # "random" or "cross_genre"
    test_size: float = 0.2             # random mode: hold-out test documents
    n_folds: int = 5                   # random mode: k-fold cross-validation
    test_genre: str = None             # cross_genre mode: genre kept as test
                                       # (None = leave each genre out, one run each)

    # --- Frozen encoder (fixed, not tuned) ---
    model_name: str = "bert-base-cased"  # cased: capitalization is part of style
    max_length: int = 512                # BERT limit, chunk_size <= max_length - 2
    pooling: str = "mean"                # "mean" or "cls"
    embed_batch_size: int = 32
    chunk_overlap: int = 0               # overlapping tokens between chunks

    # --- Fixed training settings ---
    batch_size: int = 64
    use_class_weights: bool = False      # set True if authors are imbalanced
    seed: int = 42

    # --- Hyperparameter search ---
    # Each trial = one random combination of these values.
    search_space: dict = field(default_factory=lambda: {
        "chunk_size": [128, 256, 510],   # in BERT tokens
        "hidden_dim": [128, 256, 512],
        "n_hidden_layers": [1, 2],
        "dropout": [0.1, 0.3, 0.5],
        "lr": [1e-4, 3e-4, 1e-3],
        "weight_decay": [0.0, 1e-4, 1e-2],
        "epochs": [20, 40, 60],
    })
    n_trials: int = 30                   # None = full grid search

    # --- Final model ---
    n_ensemble: int = 5                  # MLPs with different seeds, averaged

    # --- Output folders ---
    cache_dir: str = "cache"             # saved embeddings
    output_dir: str = "outputs"          # results
