"""
[NEW FILE] Configurazione del modello BertAA allineata a config.py.
I parametri in comune mantengono nomi e valori di default uguali; sono aggiunti i campi specifici di BertAA/LoRA.
"""
import itertools
from dataclasses import dataclass, field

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
class BertAAConfig:
    # --- Data (comune con Config) ---
    masked_root: str = "../dataset/data/masked_dataset"
    final_train_splits: tuple = ("train",)

    # --- Encoder & layer groups (comune con Config) ---
    model_name: str = "bert-base-cased"
    embed_batch_size: int = 16          # lower it if the GPU runs out of memory
    # Layer groups (inclusive, 1 = first transformer layer, 12 = last).
    layer_groups: dict = field(default_factory=lambda: {"middle": (6, 9), "last": (10, 12)})

    # Placeholders are tokenized as EXACTLY ONE token each, in every mask_mode, so that `ner` and `content`
    # use the chunk budget in the same way.
    placeholder_words: dict = field(default_factory=lambda: {
        "MASK": "mask", "NOUN": "noun", "PROPN": "name", "VERB": "verb", "ADJ": "quality", "ADV": "manner", "NUM": "number"})

    # --- Hyperparameters grid (comune con Config) ---
    grid: dict = field(default_factory=lambda: {
        "mask_mode": ["none", "ner", "content"],  # which pre-masked dataset is read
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

    condition_axes: tuple = ("mask_mode", "center", "layer_group")
    baseline: dict = field(default_factory=lambda: {
        "mask_mode": "none", "pooling": "mean", "layer_group": "last",
        "center": False, "scale_by_genre": False, "l2_normalize": False,
    })

    # Solver settings (comune con Config)
    svm_tol: float = 1e-3               # LinearSVC stopping tolerance (sklearn default: 1e-4)
    svm_max_iter: int = 2000

    seed: int = 42
    cache_dir: str = "cache"            # embeddings are cached here
    output_dir: str = "outputs"         # results are written here

    # --- Campi extra specifici di BertAA / LoRA ---
    label_col: str = "target"
    doc_col: str = "doc_id"
    genre_col: str = "genre"
    subsplit_col: str = "subsplit"
    mask_mode: str = "none"
    chunk_size: int = 256
    pooling: str = "mean"
    layer_group: str = "last"
    # LoRA & fine-tuning encoder
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: tuple = ("query", "value")
    classifier_dropout: float = 0.1
    train_batch_size: int = 8
    epochs: int = 2
    patience: int = 2
    lr_lora: float = 2e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    # SVMHead extra
    svm_kernel: str = "linear"
    svm_class_weight: str = "balanced"
    svm_standardize: bool = False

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
        if self.layer_group not in self.layer_groups:
            raise ValueError(f"layer_group '{self.layer_group}' not defined in layer_groups")
        if self.mask_mode not in MASK_MODES:
            raise ValueError(f"unknown mask_mode '{self.mask_mode}'; allowed: {MASK_MODES}")
        if self.pooling not in POOLINGS:
            raise ValueError(f"unknown pooling '{self.pooling}'; allowed: {POOLINGS}")
        if not 1 <= int(self.chunk_size) <= 510:
            raise ValueError("chunk_size must be between 1 and 510 (BERT limit of 512 minus [CLS]/[SEP])")
        if set(self.placeholder_words) != set(PLACEHOLDER_TAGS):
            raise ValueError(f"placeholder_words keys must be exactly {PLACEHOLDER_TAGS}")
        words = [w for w in self.placeholder_words.values() if w is not None]
        if len(set(words)) != len(words):
            raise ValueError("placeholder_words must map every placeholder to a DIFFERENT word")
        if any(w is None for t, w in self.placeholder_words.items() if t != "MASK"):
            raise ValueError('only "MASK" can be None (= the encoder\'s special mask token)')
        if any(not 1 <= int(c) <= 510 for c in self.grid["chunk_size"]):
            raise ValueError("chunk_size must be between 1 and 510 (BERT limit of 512 minus [CLS]/[SEP])")
        if any(float(c) <= 0 for c in self.grid["C"]):
            raise ValueError("C must be > 0")
        for axis in self.condition_axes:
            if axis not in PARAM_KEYS:
                raise ValueError(f"condition axis '{axis}' is not a hyperparameter")
            if self.baseline.get(axis) not in self.grid[axis]:
                raise ValueError(f"baseline value of '{axis}' must be one of grid['{axis}']")

    @property
    def max_length(self) -> int:
        return int(self.chunk_size) + 2

    @property
    def active_layers(self) -> list:
        start, end = self.layer_groups[self.layer_group]
        return list(range(int(start), int(end) + 1))

    def head_grid_configs(self):
        for c, s, n in itertools.product(self.grid["center"], self.grid["scale_by_genre"], self.grid["l2_normalize"]):
            if s and not c:
                continue
            yield {"center": bool(c), "scale_by_genre": bool(s), "l2_normalize": bool(n)}

    def grid_points(self):
        for values in itertools.product(*(self.grid[k] for k in PARAM_KEYS)):
            point = dict(zip(PARAM_KEYS, values))
            if point["scale_by_genre"] and not point["center"]:
                continue
            yield point