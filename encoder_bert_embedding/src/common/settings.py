"""SHARED settings between frozen and tuned: only what is needed to read the data and build the chunks.

Grids and hyperparameters of each model live in its own config (FrozenConfig, LoraConfig...).
"""
from dataclasses import dataclass, field

from .tokenization import DEFAULT_PLACEHOLDER_WORDS


@dataclass
class DataConfig:
    masked_root: str = "../dataset/masked_dataset"
    model_name: str = "bert-base-cased"          # only needed for the tokenizer
    
    # every placeholder -> ONE word that the tokenizer sees as ONE token (MASK included, see tokenization.py)
    placeholder_words: dict = field(default_factory=lambda: dict(DEFAULT_PLACEHOLDER_WORDS))
    seed: int = 42
