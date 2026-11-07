"""All settings of the pipeline in one place."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # --- Data ---
    data_dir: str = "../data/texts_late_victorian"  # <data_dir>/<author>/<genre>_<id>.txt
    text_col: str = "text"
    label_col: str = "author"
    doc_col: str = "doc_id"
    genre_col: str = "genre"

    # --- Cleaning ---
    clean_text: bool = True            # remove the Project Gutenberg header/footer
    remove_author_name: bool = True    # remove the author's name from his/her own documents

    # --- Splits & validation strategy ---
    split_mode: str = "cross_genre"    # "random" or "cross_genre"
    test_genre: Optional[str] = None   # None = all genres one by one, or e.g. "drama"
    cv_mode: str = "stratified"              # "logo" (leave-one-genre-out) or "stratified" (k-fold)
    n_folds: int = 4                   # used when split_mode="random" or cv_mode="stratified"
    test_size: float = 0.2             # used only in "random" split_mode
    run_test: bool = False             # GOLDEN RULE: False while tuning, True only for the final evaluation

    # --- Frozen encoder (fixed, not tuned) ---
    model_name: str = "bert-base-cased"
    max_length: int = 512
    pooling: str = "mean"              # "mean" or "cls"
    layers: tuple = (6, 7, 8, 9)       # hidden layers averaged (0 = embeddings, 12 = last). Try (12,) to compare
    embed_batch_size: int = 16         # lower if you run out of GPU memory
    chunk_overlap: int = 0

    # --- Features ---
    center_by_genre: bool = True       # subtract the mean embedding of each genre (no labels used)

    # --- Training & early stopping ---
    batch_size: int = 128
    max_epochs: int = 100              # ceiling: early stopping stops much earlier
    use_sample_weights: bool = True    # every author has equal weight, and inside an author every genre too
    early_stopping_patience: int = 6
    seed: int = 42

    # --- Coarse-to-fine hyperparameter search ---
    search_space: dict = field(default_factory=lambda: {
        "chunk_size": [128, 256, 510],
        "hidden_dim": [128, 256, 512],
        "n_hidden_layers": [1, 2],
        "dropout": [0.1, 0.3, 0.5],
        "lr": [1e-4, 3e-4, 1e-3],
        "weight_decay": [0.0, 1e-4, 1e-2],
    })
    n_trials: int = 20                 # Stage 1: random trials
    enable_fine_search: bool = True    # Stage 2: grid around the best coarse trials
    top_k_fine: int = 3
    max_fine_trials: int = 30          # cap on the size of Stage 2
    selection_metric: str = "val_loss" # "val_loss" (stable, lower is better) or "doc_macro_f1" (noisy)

    # --- Final model & reporting ---
    n_ensemble: int = 5
    n_bootstrap: int = 1000            # bootstrap resamples for the test confidence intervals

    # --- Output folders ---
    cache_dir: str = "cache"
    output_dir: str = "outputs"
