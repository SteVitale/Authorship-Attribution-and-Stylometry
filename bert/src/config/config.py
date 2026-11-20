"""Unified settings for the Authorship Attribution dual-track pipeline (Stefano + Matthew).

Tracks:
  - encoder_mode = "frozen"  -> [STEFANO] Pre-trained transformer frozen + SVM grid search
  - encoder_mode = "lora"    -> [MATTHEW] LoRA fine-tuning (temporary linear head) -> head discarded -> SVM grid search

All differences between Stefano's and Matthew's original codebases are explicitly documented inline.
"""
import itertools
from dataclasses import dataclass, field

ENCODER_MODES = ("frozen", "lora")
MASK_MODES = ("none", "ner", "content")
POOLINGS = ("mean", "cls")
SPLITS = ("train", "validation", "test")
SVM_KERNELS = ("linear", "rbf", "poly")

# Placeholders written by make_masked_dataset.py: [MASK] in the `ner` version, the others in `content`
PLACEHOLDER_TAGS = ("MASK", "NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")

# Every hyperparameter of the search. The order matters: the first six define the FEATURES
# (they change the chunk matrix X), the last two only change the classifier.
FEATURE_KEYS = ("mask_mode", "chunk_size", "pooling", "layer_group", "center", "scale_by_genre")
PARAM_KEYS = FEATURE_KEYS + ("l2_normalize", "C")


@dataclass
class Config:
    # --- Track selection ----------------------------------------------------
    # [STEFANO] "frozen": never fine-tunes the transformer; extracts static representations directly.
    # [MATTHEW] "lora":   fine-tunes LoRA adapters + temporary linear head on train chunks (early stopping on val),
    #                     discards the linear head, then trains the identical downstream SVM.
    encoder_mode: str = "frozen"

    # --- Data ---------------------------------------------------------------
    # [STEFANO] Root of the PRE-MASKED datasets (308 books, already cleaned and masked):
    #   <masked_root>/<mask_mode>/dataset_manifest.csv      mask_mode in {none, ner, content}
    #   <masked_root>/<mask_mode>/{train,validation,test}/<author>/<gutenberg_id>.txt
    # [MATTHEW] Originally loaded genre CSVs (fiction/nonfiction/drama) via prepare_data.py; unified on Stefano's manifest.
    masked_root: str = "../dataset/masked_dataset"

    # Splits used to train the FINAL SVM model evaluated on the test set.
    #   ("train",)              -> TR only (simple, the model never sees VL)
    #   ("train", "validation") -> refit on TR + VL (more data); switch with --refit-on-val
    final_train_splits: tuple = ("train",)

    # [MATTHEW] Book-level subsplit ratio inside `train` for the "lora" track (`svm_ratio` in train_bertaa.py):
    #   0.3 -> 70% of train books fine-tune LoRA ("encoder"), 30% train the SVM ("svm") to avoid memorization leakage.
    #   0.0 -> 100% of train books are used for both LoRA and SVM (matches Stefano's full-train usage).
    lora_svm_ratio: float = 0.3

    # --- Backbone & Tokenization --------------------------------------------
    # [STEFANO] Default: "bert-base-cased"
    # [MATTHEW] Default in berta.yaml / berta_readme.md: "roberta-base" (also tested with "bert-base-cased")
    model_name: str = "bert-base-cased"
    embed_batch_size: int = 16          # lower it if the GPU runs out of memory

    # Layer groups (inclusive, 1 = first transformer layer, 12 = last).
    # [STEFANO] Extracted in the SAME forward pass for "frozen" and cached together.
    # [MATTHEW] Originally used single `output_layer: 9` in berta.yaml, later aligned to these exact groups in encoder.py
    #           (truncating base.encoder.layer[:last] during LoRA training so unused top layers are not computed).
    layer_groups: dict = field(default_factory=lambda: {"middle": (6, 9), "last": (10, 12)})

    # [STEFANO] True:  maps all 7 placeholders ([MASK], [NOUN], ...) to single vocabulary words below so `ner` and
    #                  `content` consume the chunk token budget identically.
    # [MATTHEW] False: passed raw text directly to AutoTokenizer (splitting [NOUN] etc. into multiple subwords).
    use_placeholder_words: bool = True
    placeholder_words: dict = field(default_factory=lambda: {
        "MASK": "mask", "NOUN": "noun", "PROPN": "name", "VERB": "verb",
        "ADJ": "quality", "ADV": "manner", "NUM": "number"
    })

    # [STEFANO] True:  mean pooling averages ONLY real text tokens (excludes padding, [CLS]/<s>, and [SEP]/</s>).
    # [MATTHEW] False: original Encoder._pool averaged over all non-padding tokens (including [CLS]/<s> and [SEP]/</s>).
    exclude_special_tokens_in_mean: bool = True

    # --- Stage 1: LoRA Fine-Tuning Settings (used only when encoder_mode == "lora") ---
    # All parameters below come from Matthew's encoder.py, pipeline.py, and berta.yaml:
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: tuple = ("query", "value")   # attention projections adapted by LoRA (works for BERT & RoBERTa)
    lora_head_dropout: float = 0.1                    # dropout before the temporary linear classification head
    lora_batch_size: int = 16
    lora_epochs: int = 5
    lora_patience: int = 2                            # early stopping patience on validation macro-F1
    lr_lora: float = 2e-4                             # learning rate for LoRA adapter weights
    lr_head: float = 1e-3                             # learning rate for the temporary classification head
    lora_weight_decay: float = 0.01
    lora_warmup_ratio: float = 0.1                    # linear warmup over first 10% of training steps
    lora_grad_clip: float = 1.0                       # max gradient norm clipping
    # [MATTHEW] In Matthew's pipeline, each (mask_mode, chunk_size, layer_group) is fine-tuned separately.
    # Pooling used by the temporary classifier head during LoRA training ("mean" | "cls"):
    lora_train_pooling: str = "mean"

    # --- Hyperparameters explored by `python run.py search` (TR -> VL) --------
    grid: dict = field(default_factory=lambda: {
        # Encoder-level:
        "mask_mode": ["none", "ner", "content"],  # which pre-masked dataset is read
        # [STEFANO] [256, 510] token chunks (max 510 + [CLS]/[SEP] = 512).
        # [MATTHEW] Originally `max_length: 256` (510 in prepare_data.py), later aligned to [256, 510].
        "chunk_size": [256, 510],
        "pooling": ["mean", "cls"],               # mean of text tokens | embedding of [CLS]/<s> token
        "layer_group": ["last", "middle"],        # which transformer layers are averaged (see layer_groups)
        # NumPy-level (shared identically by Stefano & Matthew):
        "center": [False, True],                  # subtract the mean embedding of each genre
        "scale_by_genre": [False, True],          # also divide by the per-genre std (needs center=True)
        # Classifier-level:
        "l2_normalize": [False, True],            # unit-norm vectors before the SVM (angle only)
        # [STEFANO] [0.01, 0.1, 1]
        # [MATTHEW] Originally [0.01, 0.1, 1, 10, 100] in berta.yaml, later aligned to [0.01, 0.1, 1] in svm_head.py
        "C": [0.01, 0.1, 1],
    })

    # --- Classifier Preprocessing & Solver Differences ----------------------
    # [STEFANO] standardize=True:  fits StandardScaler on training chunks BEFORE optional L2 normalization.
    # [MATTHEW] standardize=False: disabled StandardScaler in svm_head.py and applied L2 norm directly to embeddings.
    standardize: bool = True

    # [STEFANO] "linear" only (LinearSVC).
    # [MATTHEW] Added support for "linear" (LinearSVC) as well as non-linear "rbf" and "poly" (SVC).
    svm_kernel: str = "linear"

    # Solver settings:
    # [STEFANO] svm_tol = 1e-3, svm_max_iter = 2000
    # [MATTHEW] svm_tol = 1e-4 (sklearn default), svm_max_iter = 10000
    svm_tol: float = 1e-3
    svm_max_iter: int = 2000

    # --- Ablation & Selection -----------------------------------------------
    # [STEFANO] Selects best hyperparameters on VL by document-level `doc_macro_f1` (ties: `doc_acc`, `chunk_acc`).
    # [MATTHEW] Selected C and head params on VL by chunk-level `balanced_accuracy_score` (`val_macro_acc`).
    # Unified on Stefano's document-level ranking (`metrics.py` / `run.py`).
    condition_axes: tuple = ("mask_mode", "center", "layer_group")
    baseline: dict = field(default_factory=lambda: {
        "mask_mode": "none", "pooling": "mean", "layer_group": "last",
        "center": False, "scale_by_genre": False, "l2_normalize": False,
    })

    seed: int = 42
    # Separate subfolders per encoder_mode so frozen and lora caches/checkpoints/outputs never collide
    checkpoints_dir: str = "checkpoints"
    cache_dir: str = "cache"
    output_dir: str = "outputs"

    def __post_init__(self):
        if self.encoder_mode not in ENCODER_MODES:
            raise ValueError(f"encoder_mode must be one of {ENCODER_MODES}, got '{self.encoder_mode}'")
        if not 0.0 <= float(self.lora_svm_ratio) < 1.0:
            raise ValueError(f"lora_svm_ratio must be in [0.0, 1.0), got {self.lora_svm_ratio}")
        if self.lora_train_pooling not in POOLINGS:
            raise ValueError(f"lora_train_pooling must be one of {POOLINGS}, got '{self.lora_train_pooling}'")
        if self.svm_kernel not in SVM_KERNELS:
            raise ValueError(f"svm_kernel must be one of {SVM_KERNELS}, got '{self.svm_kernel}'")
        if set(self.grid) != set(PARAM_KEYS):
            raise ValueError(f"grid keys must be exactly {PARAM_KEYS}, got {tuple(self.grid)}")
        for key, values in self.grid.items():
            if not values:
                raise ValueError(f"grid['{key}'] is empty")
        bad = set(self.grid["mask_mode"]) - set(MASK_MODES)
        if bad:
            raise ValueError(f"unknown mask_mode {bad}; allowed: {MASK_MODES}")
        bad = set(self.grid["pooling"]) - set(POOLINGS)
        if bad:
            raise ValueError(f"unknown pooling {bad}; allowed: {POOLINGS}")
        bad = set(self.grid["layer_group"]) - set(self.layer_groups)
        if bad:
            raise ValueError(f"layer_group {bad} not defined in layer_groups")
        if set(self.placeholder_words) != set(PLACEHOLDER_TAGS):
            raise ValueError(f"placeholder_words keys must be exactly {PLACEHOLDER_TAGS}")
        words = [w for w in self.placeholder_words.values() if w is not None]
        if len(set(words)) != len(words):
            raise ValueError("placeholder_words must map every placeholder to a DIFFERENT word")
        if any(w is None for t, w in self.placeholder_words.items() if t != "MASK"):
            raise ValueError("only \"MASK\" can be None (= the encoder's special mask token)")
        if any(not 1 <= int(c) <= 510 for c in self.grid["chunk_size"]):
            raise ValueError("chunk_size must be between 1 and 510 (BERT/RoBERTa limit of 512 minus [CLS]/[SEP])")
        if any(float(c) <= 0 for c in self.grid["C"]):
            raise ValueError("C must be > 0")
        for axis in self.condition_axes:
            if axis not in PARAM_KEYS:
                raise ValueError(f"condition axis '{axis}' is not a hyperparameter")
            if self.baseline.get(axis) not in self.grid[axis]:
                raise ValueError(f"baseline value of '{axis}' must be one of grid['{axis}']")

    def grid_points(self):
        """All valid hyperparameter combinations, as dicts.

        Order: the FEATURE_KEYS vary slowest, so consecutive points share the same X matrix.
        `scale_by_genre` without `center` is not a valid transformation and is skipped.
        """
        for values in itertools.product(*(self.grid[k] for k in PARAM_KEYS)):
            point = dict(zip(PARAM_KEYS, values))
            if point["scale_by_genre"] and not point["center"]:
                continue
            yield point