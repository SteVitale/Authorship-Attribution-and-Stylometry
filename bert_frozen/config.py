"""All settings of the pipeline in one place."""
from dataclasses import dataclass, field

MASK_MODES = ("none", "ner", "content")
POOLINGS = ("mean", "cls")

# Every hyperparameter of the search. The order matters: the first seven define the FEATURES
# (they change the chunk matrix X), the last two only change the classifier.
FEATURE_KEYS = ("mask_mode", "strip_punct", "chunk_size", "pooling", "layer_group", "center", "scale_by_genre")
PARAM_KEYS = FEATURE_KEYS + ("l2_normalize", "C")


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
    # Layer groups (inclusive, 1 = first transformer layer, 12 = last). Every group is
    # extracted in the SAME forward pass and cached together, so `layer_group` costs nothing.
    layer_groups: dict = field(default_factory=lambda: {"middle": (6, 9), "last": (10, 12)})

    # --- Hyperparameters explored by `python run.py search` (TR -> VL) --------
    grid: dict = field(default_factory=lambda: {
        # BERT-level: each (mask_mode, strip_punct, chunk_size) is one encoder run (cached);
        # one run produces every pooling of the grid
        "mask_mode": ["none", "ner", "content"],  # none | ner: entities/proper nouns/numbers -> [MASK]
                                                  # | content: ner + open-class words -> [NOUN] [VERB] ...
        "strip_punct": [False],             # [False, True] to also test: remove punctuation before tokenizing
        "chunk_size": [256, 510],           # tokens per chunk (max 510 for BERT)
        "pooling": ["mean", "cls"],         # mean of the text tokens | embedding of the [CLS] token
        "layer_group": ["last", "middle"],  # which BERT layers are averaged (see layer_groups)
        # NumPy-level (no encoder cost)
        "center": [False, True],            # subtract the mean embedding of each genre
        "scale_by_genre": [False, True],    # also divide by the per-genre std (needs center=True)
        # Classifier-level
        "l2_normalize": [False, True],      # unit-norm vectors before the SVM (angle only)
        "C": [0.01, 0.1, 1],                # SVM soft-margin parameter
    })

    # Ablation axes: `search` keeps the best setting of every combination of these
    # hyperparameters (all the others are tuned inside), then confusion matrices and
    # McNemar tests compare the resulting conditions with the baseline.
    condition_axes: tuple = ("mask_mode", "center", "layer_group")
    baseline: dict = field(default_factory=lambda: {
        "mask_mode": "none", "strip_punct": False, "pooling": "mean", "layer_group": "last",
        "center": False, "scale_by_genre": False, "l2_normalize": False,
    })

    # Solver settings: used IDENTICALLY by `search` and `test`, so the test is never tuned differently
    svm_tol: float = 1e-3               # LinearSVC stopping tolerance (sklearn default: 1e-4)
    svm_max_iter: int = 2000

    seed: int = 42
    cache_dir: str = "cache"            # embeddings and masked texts are cached here
    output_dir: str = "outputs"         # results are written here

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
        import itertools
        for values in itertools.product(*(self.grid[k] for k in PARAM_KEYS)):
            point = dict(zip(PARAM_KEYS, values))
            if point["scale_by_genre"] and not point["center"]:
                continue
            yield point