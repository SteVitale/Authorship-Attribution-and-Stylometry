"""All settings of the pipeline in one place."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from pathlib import Path

_BERT_DIR = Path(__file__).resolve().parents[2]   # .../bert
_REPO_ROOT = _BERT_DIR.parent                      # .../Authorship-Attribution-and-Stylometry

MASK_MODES = ("none", "ner", "content")
POOLINGS = ("mean", "cls")
SPLITS = ("train", "validation", "test")
# Placeholders written by make_masked_dataset.py: [MASK] in the `ner` version, the others in `content`
PLACEHOLDER_TAGS = ("MASK", "NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")

# Every hyperparameter of the search. The order matters: the first six define the FEATURES
# (they change the chunk matrix X), the last two only change the classifier.
FEATURE_KEYS = ("mask_mode", "chunk_size", "pooling", "layer_group", "center", "scale_by_genre")
PARAM_KEYS = FEATURE_KEYS + ("l2_normalize", "C")


@dataclass
class Config:
    # --- Data ---------------------------------------------------------------
    # Root of the PRE-MASKED datasets (already cleaned and masked, nothing is done to the text here):
    #   <masked_root>/<mask_mode>/dataset_manifest.csv      mask_mode in {none, ner, content}
    #   <masked_root>/<mask_mode>/{train,validation,test}/<author>/<gutenberg_id>.txt
    masked_root: str = str(_REPO_ROOT / "dataset/masked_dataset")

    # Splits used to train the FINAL model evaluated on the test set.
    #   ("train",)              -> TR only (simple, the model never sees VL)
    #   ("train", "validation") -> refit on TR + VL (more data); switch with --refit-on-val
    final_train_splits: tuple = ("train",)

    # CONTROL for the comparison with BertAA. None = the SVM is fitted on 100% of the training books (default).
    # A number r in (0, 1) = fit the SVM ONLY on the training books that BertAA would give to its SVM head with
    # svm_ratio=r (same function `common.splits.split_books`, same `seed`). Use it with --frozen-svm-ratio.
    fit_book_ratio: float | None = None

    # --- Frozen encoder (never tuned) ----------------------------------------
    model_name: str = "bert-base-cased"
    embed_batch_size: int = 64          # lower it if the GPU runs out of memory
    # Layer groups (inclusive, 1 = first transformer layer, 12 = last). Every group is
    # extracted in the SAME forward pass and cached together, so `layer_group` costs nothing.
    layer_groups: dict = field(default_factory=lambda: {"middle": (6, 9), "last": (10, 12)})

    # Placeholders are tokenized as EXACTLY ONE token each, in every mask_mode, so that `ner` and `content`
    # use the chunk budget in the same way. ALL of them (also [MASK]) become plain words, so `ner` and
    # `content` are treated identically; each word must be a single token of the encoder's vocabulary
    # (checked at start-up). "MASK": None would use the encoder's special mask token instead.
    placeholder_words: dict = field(default_factory=lambda: {
        "MASK": "mask", "NOUN": "noun", "PROPN": "name", 
        "VERB": "verb", "ADJ": "quality", "ADV": "manner", "NUM": "number"})

    # --- Hyperparameters explored by `python run.py search` (TR -> VL) --------
    # grid: dict = field(default_factory=lambda: {
    #     # BERT-level: each (mask_mode, chunk_size) is one encoder run (cached);
    #     # one run produces every pooling and every layer group
    #     "mask_mode": ["none", "ner", "content"],  # which pre-masked dataset is read
    #     "chunk_size": [256, 510],           # tokens per chunk (max 510 for BERT)
    #     "pooling": ["mean", "cls"],         # mean of the text tokens | embedding of the [CLS] token
    #     "layer_group": ["last", "middle"],  # which BERT layers are averaged (see layer_groups)
    #     # NumPy-level (no encoder cost)
    #     "center": [False, True],            # subtract the mean embedding of each genre
    #     "scale_by_genre": [False, True],    # also divide by the per-genre std (needs center=True)
    #     # Classifier-level
    #     "l2_normalize": [False],      # unit-norm vectors before the SVM (angle only)
    #     "C": [0.01, 0.1, 1],                # SVM soft-margin parameter
    # })


    grid: dict = field(default_factory=lambda: {

        # DATASET
        "mask_mode": ["none", "ner", "content"], 

        # Encoder BERT (6 combinazioni totali invece di 24)
        "chunk_size": [510],
        "pooling": ["mean"],
        "layer_group": ["middle", "last"],

        # Testa SVM (198 fit totali invece di 2.304)
        "center": [False, True],
        "scale_by_genre": [False, True],
        "l2_normalize": [False],
        "C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0],
    })

    # Ablation axes: `search` keeps the best setting of every combination of these
    # hyperparameters (all the others are tuned inside), then confusion matrices and
    # McNemar tests compare the resulting conditions with the baseline.
    condition_axes: tuple = ("mask_mode", "center", "layer_group")
    baseline: dict = field(default_factory=lambda: {
        "mask_mode": "none", "pooling": "mean", "layer_group": "last",
        "center": False, "scale_by_genre": False, "l2_normalize": False,
    })

    # Solver settings: used IDENTICALLY by `search` and `test`, so the test is never tuned differently
    svm_tol: float = 1e-4               # LinearSVC stopping tolerance (sklearn default: 1e-4)
    svm_max_iter: int = 5000

    # Worker processes for the SVM search and the final fits. 0 = automatic (limited by CPUs and free RAM)
    n_jobs: int = 0

    seed: int = 42
    cache_dir: str = str(_BERT_DIR / "frozen_cache")
    output_dir: str = str(_BERT_DIR / "frozen_outputs")

    def __post_init__(self):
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
            raise ValueError("chunk_size must be between 1 and 510 (BERT limit of 512 minus [CLS]/[SEP])")
        if self.fit_book_ratio is not None and not 0.0 < float(self.fit_book_ratio) < 1.0:
            raise ValueError("fit_book_ratio must be None or strictly between 0 and 1")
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
