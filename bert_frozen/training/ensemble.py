"""Final model: several MLPs with different seeds, probabilities averaged."""
import torch

from common.config import Config
from training.fit import train_model


def train_ensemble(params: dict, cfg: Config, x, y,
                   num_classes: int, device) -> list:
    return [train_model(params, cfg, x, y, num_classes, device,
                        seed=cfg.seed + i)
            for i in range(cfg.n_ensemble)]


def predict_ensemble(trainers: list, x) -> torch.Tensor:
    """Mean of the probabilities of all models: [N, num_classes]."""
    return torch.stack([t.predict_proba(x) for t in trainers]).mean(dim=0)
