"""All settings of the pipeline in one place (Lab = Early Victorian, Exam = Late Victorian)."""
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Config:
    # --- Protocol Phase: "lab" (Early Victorian VL) or "exam" (Late Victorian TS) ---
    phase: str = "lab"                                      # "lab" or "exam"
    early_data_dir: str = "../dataset/data/texts_early_victorian"   # Laboratorio (14 authors)
    late_data_dir: str = "../dataset/data/texts_late_victorian"     # Esame (10 authors)
    max_docs_per_genre: Optional[int] = 12                  # Cap per (author, genre): ~153/115 early, 90/81 late

    text_col: str = "text"
    label_col: str = "author"
    doc_col: str = "doc_id"
    genre_col: str = "genre"

    # --- Cleaning & Content Masking (2x2 Matrix) ---
    clean_text: bool = True            # remove the Project Gutenberg header/footer
    remove_author_name: bool = True    # remove the author's name from his/her own documents
    mask_content: bool = False         # True = mask proper nouns (characters/places) and numbers with [MASK]
    mask_token: str = "[MASK]"

    # --- Exam In-Genre Reference (Late Victorian Fiction 70% TR / 30% TS) ---
    include_ingenre_ref: bool = False   # add in-genre reference split on 'late' fiction
    ingenre_genre: str = "fiction"
    ingenre_test_size: float = 0.30

    # --- Frozen encoder (fixed, not tuned) ---
    model_name: str = "bert-base-cased"
    max_length: int = 512
    pooling: str = "mean"              # "mean" or "cls"
    layers: tuple = (12,)                 # hidden layers averaged (0 = embeddings, 12 = last)
    embed_batch_size: int = 16         # lower if you run out of GPU memory
    chunk_overlap: int = 0

    # --- Features ---
    center_by_genre: bool = True       # subtract the mean embedding of each genre (no labels used)

    # --- Training & early stopping (used in Lab; Exam uses fixed epochs from Lab) ---
    batch_size: int = 128
    max_epochs: int = 100              # ceiling in Lab: early stopping stops much earlier
    use_sample_weights: bool = True    # every author has equal weight, and inside an author every genre too
    early_stopping_patience: int = 6
    seed: int = 42

    # --- Coarse-to-fine hyperparameter search (Lab only) ---
    search_space: dict = field(default_factory=lambda: {
        "chunk_size": [256, 510],
        "hidden_dim": [64, 128, 256, 512],
        "n_hidden_layers": [1, 2],
        "dropout": [0.3, 0.5, 0.7],
        "lr": [3e-5, 1e-4, 3e-4],
        "weight_decay": [1e-4, 1e-2, 1e-1],
    })
    n_trials: int = 20                 # Stage 1: random trials
    enable_fine_search: bool = True    # Stage 2: grid around the best coarse trials
    top_k_fine: int = 3
    max_fine_trials: int = 30          # cap on the size of Stage 2
    selection_metric: str = "val_loss" # "val_loss" (lower is better) or "doc_macro_f1"

    # --- Final model & reporting ---
    n_ensemble: int = 5
    n_bootstrap: int = 1000            # bootstrap resamples for the confidence intervals

    # --- Output folders ---
    cache_dir: str = "cache"
    output_dir: str = "outputs"

    @property
    def data_dir(self) -> str:
        """Active corpus directory based on the current phase ('lab' -> early, 'exam' -> late)."""
        return self.early_data_dir if self.phase == "lab" else self.late_data_dir

    @property
    def condition_tag(self) -> str:
        """Subfolder tag separating the 2x2 masking conditions ('baseline' vs 'masked')."""
        return "masked" if self.mask_content else "baseline"

    @property
    def run_tag(self) -> str:
        """Output subfolder: encoder + masking condition + layers, so ablations never overwrite each other."""
        layers = "-".join(str(l) for l in self.layers)
        return f"{self.model_name.split('/')[-1]}_{self.condition_tag}_L{layers}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["run_tag"] = self.run_tag
        d["data_dir"] = self.data_dir
        d["condition_tag"] = self.condition_tag
        return d