from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class BertModel(ABC):
    def __init__(self, data, config):
        self.data = data
        self.config = config

    @abstractmethod
    def fit(self) -> "BertModel":
        """Model selection (TR -> VL) and final training of the selected condition models."""

    @abstractmethod
    def predict(self, split: str = "test") -> dict[str, pd.DataFrame]:
        """Return {condition_name: DataFrame(doc_id, true_author, pred_author)} for `split`."""

    @abstractmethod
    def evaluate(self, split: str = "test") -> pd.DataFrame:
        """Evaluate the fitted models on `split`, write CSV reports, and return summary DataFrame."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Serialize fitted condition models and selected hyperparameters to `path`."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, data=None, config=None) -> "BertModel":
        """Load a previously fitted model from `path`."""
