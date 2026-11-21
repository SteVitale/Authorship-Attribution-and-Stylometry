"""Configuration for BertAA (LoRA + SVM) aligned with common.DataConfig."""
import itertools
from dataclasses import dataclass, field

from ..common.data import MASK_MODES, SPLITS
from ..common.settings import DataConfig

POOLINGS = ("mean", "cls")


@dataclass
class LoraConfig(DataConfig):
    # --- Layer groups & grid ---
    layer_groups: dict = field(default_factory=lambda: {"middle": (6, 9), "last": (10, 12)})
    grid: dict = field(default_factory=lambda: {
        "mask_mode": ["none", "ner", "content"],
        "chunk_size": [256, 510],
        "pooling": ["mean", "cls"],
        "layer_group": ["last", "middle"],
        "center": [False, True],
        "scale_by_genre": [False, True],
        "l2_normalize": [False, True],
        "C": [0.01, 0.1, 1.0],
    })
    condition_axes: tuple = ("mask_mode", "center", "layer_group")
    baseline: dict = field(default_factory=lambda: {
        "mask_mode": "none",
        "pooling": "mean",
        "layer_group": "last",
        "center": False,
        "scale_by_genre": False,
        "l2_normalize": False,
    })

    # --- LoRA encoder training ---
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: tuple = ("query", "value")
    classifier_dropout: float = 0.1
    train_batch_size: int = 8
    embed_batch_size: int = 16
    epochs: int = 2
    patience: int = 2
    lr_lora: float = 2e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    svm_ratio: float = 0.3

    # --- SVM head ---
    svm_kernel: str = "linear"
    svm_class_weight: str = "balanced"
    svm_standardize: bool = False
    svm_tol: float = 1e-3
    svm_max_iter: int = 2000

    # --- Runtime / Paths ---
    cache_dir: str = "cache"
    output_dir: str = "outputs"
    final_train_splits: tuple = ("train",)

    def __post_init__(self):
        if not self.grid.get("mask_mode"):
            raise ValueError("grid['mask_mode'] cannot be empty")
        bad_modes = set(self.grid["mask_mode"]) - set(MASK_MODES)
        if bad_modes:
            raise ValueError(f"Unknown mask_mode(s) {bad_modes}; allowed: {MASK_MODES}")
        bad_pool = set(self.grid.get("pooling", [])) - set(POOLINGS)
        if bad_pool:
            raise ValueError(f"Unknown pooling(s) {bad_pool}; allowed: {POOLINGS}")
        for lg in self.grid.get("layer_group", []):
            if lg not in self.layer_groups:
                raise ValueError(f"layer_group '{lg}' not defined in layer_groups")
        if not 0.0 < float(self.svm_ratio) < 1.0:
            raise ValueError("svm_ratio must be strictly between 0 and 1")

    def head_grid_configs(self):
        for c, s, n in itertools.product(
            self.grid["center"],
            self.grid["scale_by_genre"],
            self.grid["l2_normalize"],
        ):
            if s and not c:
                continue
            yield {
                "center": bool(c),
                "scale_by_genre": bool(s),
                "l2_normalize": bool(n),
            }

    def active_layers(self, layer_group: str) -> list[int]:
        if layer_group not in self.layer_groups:
            raise ValueError(f"Unknown layer_group '{layer_group}'")
        start, end = self.layer_groups[layer_group]
        return list(range(int(start), int(end) + 1))


def load_config(**overrides) -> LoraConfig:
    """Build a LoraConfig with optional keyword overrides."""
    valid_fields = set(LoraConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in overrides.items() if k in valid_fields}
    return LoraConfig(**filtered)
