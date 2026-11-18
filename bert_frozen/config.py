"""All settings of the pipeline in one place."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Data ---------------------------------------------------------------
    # Folder produced by `10_optimize_genre_split.py --download`:
    #   <split_dir>/dataset_manifest.csv
    #   <split_dir>/{train,validation,test}/<author>/<gutenberg_id>.txt
    split_dir: str = "../dataset/data/dataset_splits"
    mask_token: str = "[MASK]"

    # Splits used to train the FINAL model evaluated on the test set.
    #   ("train",)              -> TR only (simple, the model never sees VL)
    #   ("train", "validation") -> refit on TR + VL (more data); switch with --refit-on-val
    final_train_splits: tuple = ("train",)

    # --- Frozen encoder (never tuned) ----------------------------------------
    model_name: str = "bert-base-cased"
    embed_batch_size: int = 16          # lower it if the GPU runs out of memory

    # --- Hyperparameters explored by `python run.py search` (TR -> VL) --------
    grid: dict = field(default_factory=lambda: {
        "C": [0.01, 0.1, 1, 10],            # SVM soft-margin parameter
        "chunk_size": [128, 256, 510],      # tokens per chunk (max 510 for BERT)
        "mask": [False, True],              # spaCy masking of proper nouns / numbers
        "center": [False, True],            # subtract the mean embedding of each genre
    })

    seed: int = 42
    cache_dir: str = "cache"            # embeddings and masked texts are cached here
    output_dir: str = "outputs"         # results are written here
