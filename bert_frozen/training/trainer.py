"""Training and prediction for the MLP head."""
import torch
import torch.nn as nn


class Trainer:
    def __init__(self, model, lr, weight_decay, device, class_weights=None):
        self.model = model.to(device)
        self.device = device
        weights = class_weights.to(device) if class_weights is not None else None
        self.loss_fn = nn.CrossEntropyLoss(weight=weights)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                           weight_decay=weight_decay)

    def fit(self, loader, epochs: int) -> None:
        """Train for a fixed number of epochs (no early stopping)."""
        self.model.train()
        for _ in range(epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                self.loss_fn(self.model(x), y).backward()
                self.optimizer.step()

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, batch_size: int = 256):
        """Softmax probabilities of each chunk: [N, num_classes]."""
        self.model.eval()
        out = [torch.softmax(self.model(x[i:i + batch_size].to(self.device)), dim=1).cpu()
               for i in range(0, len(x), batch_size)]
        return torch.cat(out)
