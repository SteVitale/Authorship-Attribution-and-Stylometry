"""Build and train one MLP from a set of hyperparameters."""
import torch

from common.config import Config
from common.utils import set_seed
from models.classifier import MLPClassifier
from preprocessing.loading import DocInfo
from training.trainer import Trainer


def sample_weights(y, g, info: DocInfo, cfg: Config) -> torch.Tensor:
    """One weight per chunk (mean = 1).

    Every author gets the same total weight, and inside an author every genre
    present gets the same share. Novels (many chunks) therefore do not
    dominate plays (few chunks), and rare authors count as much as frequent ones.
    """
    if not cfg.use_sample_weights:
        return torch.ones(len(y))
    cell = y * info.n_genres + g
    counts = torch.bincount(cell, minlength=info.num_classes * info.n_genres).float()
    n_cells = (counts.view(info.num_classes, info.n_genres) > 0).sum(dim=1).float()
    w = 1.0 / (counts[cell] * n_cells[y])
    return w / w.mean()


def train_model(params: dict, cfg: Config, x, y, g, info: DocInfo, device,
                seed: int, val_data: tuple = None) -> Trainer:
    """val_data = (x_val, y_val, g_val) enables early stopping."""
    set_seed(seed)
    model = MLPClassifier(x.shape[1], params["hidden_dim"], params["n_hidden_layers"],
                          info.num_classes, params["dropout"],
                          mean=x.mean(dim=0), std=x.std(dim=0).clamp(min=1e-6))

    w = sample_weights(y, g, info, cfg)
    if val_data is not None:
        x_va, y_va, g_va = val_data
        val_data = (x_va, y_va, sample_weights(y_va, g_va, info, cfg))

    trainer = Trainer(model, params["lr"], params["weight_decay"], device)
    trainer.fit(x, y, w, params.get("epochs", cfg.max_epochs), cfg.batch_size,
                val_data=val_data, patience=cfg.early_stopping_patience)
    return trainer
