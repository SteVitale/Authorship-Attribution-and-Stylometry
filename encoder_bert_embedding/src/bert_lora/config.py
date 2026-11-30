"""Configuration of BertAA (LoRA + SVM).

Grid, layer groups, condition axes, baseline and SVM solver settings are TAKEN FROM the frozen Config
(`bert_frozen/frozen_config.py`), so the two models cannot drift apart: edit the grid there, once.
Only what exists in BertAA alone (LoRA, training loop, book split) is defined here.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field

from ..bert_frozen.frozen_config import PARAM_KEYS, Config as FrozenConfig
from ..common.settings import DataConfig

HEAD_KEYS = ("center", "scale_by_genre", "l2_normalize", "C")           # SVM-head level (no encoder cost)
ENCODER_KEYS = ("mask_mode", "chunk_size", "pooling", "layer_group")    # one LoRA fine-tuning each


@dataclass
class LoraConfig(DataConfig):
    # --- Shared with the frozen model (defaults read from FrozenConfig) ---
    layer_groups: dict = field(default_factory=lambda: copy.deepcopy(FrozenConfig().layer_groups))
    grid: dict = field(default_factory=lambda: copy.deepcopy(FrozenConfig().grid))
    condition_axes: tuple = field(default_factory=lambda: tuple(FrozenConfig().condition_axes))
    baseline: dict = field(default_factory=lambda: copy.deepcopy(FrozenConfig().baseline))
    svm_tol: float = field(default_factory=lambda: FrozenConfig().svm_tol)
    svm_max_iter: int = field(default_factory=lambda: FrozenConfig().svm_max_iter)
    final_train_splits: tuple = ("train",)

    # --- LoRA encoder training ---
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.2
    lora_target_modules: tuple = ("query", "value")
    classifier_dropout: float = 0.1
    train_batch_size: int = 8
    embed_batch_size: int = 16
    epochs: int = 2
    patience: int = 2
    lr_lora: float = 5e-5
    lr_head: float = 1e-3
    weight_decay: float = 0.05
    warmup_ratio: float = 0.1

    # lora_r: int = 8
    # lora_alpha: int = 16
    # lora_dropout: float = 0.1
    # lora_target_modules: tuple = ("query", "value")
    # classifier_dropout: float = 0.1
    # train_batch_size: int = 8
    # embed_batch_size: int = 16
    # epochs: int = 3
    # patience: int = 2
    # lr_lora: float = 2e-4
    # lr_head: float = 1e-3
    # weight_decay: float = 0.01
    # warmup_ratio: float = 0.1

    # --- Books split: this share of the training books (per author) fits the SVM head, the rest trains LoRA ---
    svm_ratio: float = 0.3

    # --- Runtime ---
    output_dir: str = "outputs"
    resume: bool = True      # reuse finished encoder runs found in <output_dir>/runs (same fingerprint)

    def __post_init__(self):
        if set(self.grid) != set(PARAM_KEYS):
            raise ValueError(f"grid keys must be exactly {PARAM_KEYS}, got {tuple(self.grid)}")
        for key, values in self.grid.items():
            if not values:
                raise ValueError(f"grid['{key}'] is empty")
        bad = set(self.grid["layer_group"]) - set(self.layer_groups)
        if bad:
            raise ValueError(f"layer_group {bad} not defined in layer_groups")
        for axis in self.condition_axes:
            if axis not in PARAM_KEYS:
                raise ValueError(f"condition axis '{axis}' is not a hyperparameter")
            if self.baseline.get(axis) not in self.grid[axis]:
                raise ValueError(f"baseline value of '{axis}' must be one of grid['{axis}']")
        if not 0.0 < float(self.svm_ratio) < 1.0:
            raise ValueError("svm_ratio must be strictly between 0 and 1")

    def encoder_points(self):
        """One LoRA fine-tuning per (mask_mode, chunk_size, pooling, layer_group); mask_mode slowest."""
        for values in itertools.product(*(self.grid[k] for k in ENCODER_KEYS)):
            yield dict(zip(ENCODER_KEYS, values))

    def head_points(self):
        """SVM-head settings tried on every fine-tuned encoder. `scale_by_genre` needs `center`."""
        for values in itertools.product(*(self.grid[k] for k in HEAD_KEYS)):
            point = dict(zip(HEAD_KEYS, values))
            if point["scale_by_genre"] and not point["center"]:
                continue
            yield point

    def active_layers(self, layer_group: str) -> list:
        if layer_group not in self.layer_groups:
            raise ValueError(f"Unknown layer_group '{layer_group}'")
        start, end = self.layer_groups[layer_group]
        return list(range(int(start), int(end) + 1))


def load_config(**overrides) -> LoraConfig:
    """Build a LoraConfig with optional keyword overrides (unknown keys are ignored)."""
    valid_fields = set(LoraConfig.__dataclass_fields__.keys())
    return LoraConfig(**{k: v for k, v in overrides.items() if k in valid_fields})
