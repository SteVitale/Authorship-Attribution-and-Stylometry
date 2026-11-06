"""MLP head trained on top of the frozen embeddings."""
import torch.nn as nn


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_hidden_layers: int,
                 num_classes: int, dropout: float):
        super().__init__()
        layers, dim = [], input_dim
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            dim = hidden_dim
        layers.append(nn.Linear(dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # Returns logits. Softmax is inside CrossEntropyLoss (training)
        # and applied in Trainer.predict_proba (prediction).
        return self.net(x)
