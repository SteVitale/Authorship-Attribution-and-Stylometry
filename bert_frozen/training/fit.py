"""Build and train one MLP from a set of hyperparameters."""
import torch

from common.config import Config
from common.utils import set_seed
from preprocessing.loading import make_loader
from models.classifier import MLPClassifier
from training.trainer import Trainer


def train_model(params: dict, cfg: Config, x, y, num_classes: int,
                device, seed: int) -> Trainer:
    set_seed(seed)
    model = MLPClassifier(x.shape[1], params["hidden_dim"],
                          params["n_hidden_layers"], num_classes,
                          params["dropout"])

    weights = None
    if cfg.use_class_weights:  # rare authors count more
        counts = torch.bincount(y, minlength=num_classes).float().clamp(min=1)
        weights = counts.sum() / (num_classes * counts)

    trainer = Trainer(model, params["lr"], params["weight_decay"],
                      device, weights)
    trainer.fit(make_loader(x, y, cfg.batch_size, shuffle=True),
                params["epochs"])
    return trainer
