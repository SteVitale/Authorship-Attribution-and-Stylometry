"""Training and prediction for the MLP head, on GPU, with early stopping."""
import copy

import torch
import torch.nn.functional as F


class Trainer:
    def __init__(self, model, lr, weight_decay, device):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                           weight_decay=weight_decay)
        self.best_epoch = 0
        self.best_loss = None   # best validation loss (None without validation)

    @staticmethod
    def _loss(logits, y, w):
        """Cross-entropy where every sample counts with its weight."""
        return (F.cross_entropy(logits, y, reduction="none") * w).sum() / w.sum()

    def fit(self, x, y, w, epochs: int, batch_size: int,
            val_data: tuple = None, patience: int = None) -> int:
        """Train the model. val_data=(x_val, y_val, w_val) enables early stopping.

        All data is moved to the device once; batches are cut by hand,
        which is much faster than a DataLoader for in-memory tensors.
        Returns the best epoch.
        """
        x, y, w = x.to(self.device), y.to(self.device), w.to(self.device)
        if val_data is not None:
            val_data = tuple(t.to(self.device) for t in val_data)

        best_state, wait = None, 0
        self.best_epoch, self.best_loss = epochs, None

        for epoch in range(1, epochs + 1):
            self.model.train()
            perm = torch.randperm(len(x), device=self.device)
            for i in range(0, len(x), batch_size):
                idx = perm[i:i + batch_size]
                self.optimizer.zero_grad()
                self._loss(self.model(x[idx]), y[idx], w[idx]).backward()
                self.optimizer.step()

            if val_data is not None and patience is not None:
                val_loss = self._eval_loss(*val_data)
                if self.best_loss is None or val_loss < self.best_loss - 1e-4:
                    self.best_loss, self.best_epoch, wait = val_loss, epoch, 0
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    wait += 1
                    if wait >= patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self.best_epoch

    @torch.no_grad()
    def _eval_loss(self, x, y, w, batch_size: int = 4096) -> float:
        """Exact weighted mean cross-entropy on the whole validation set."""
        self.model.eval()
        total = 0.0
        for i in range(0, len(x), batch_size):
            logits = self.model(x[i:i + batch_size])
            ce = F.cross_entropy(logits, y[i:i + batch_size], reduction="none")
            total += (ce * w[i:i + batch_size]).sum().item()
        return total / w.sum().item()

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, batch_size: int = 4096) -> torch.Tensor:
        """Softmax probabilities of each chunk: [N, num_classes] (on CPU)."""
        self.model.eval()
        out = [torch.softmax(self.model(x[i:i + batch_size].to(self.device)), dim=1).cpu()
               for i in range(0, len(x), batch_size)]
        return torch.cat(out)
