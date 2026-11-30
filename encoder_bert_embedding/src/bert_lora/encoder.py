"""LoRA-adapted BERT encoder that consumes token IDs from common.PlaceholderTokenizer."""
from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel


class Encoder(nn.Module):
    def __init__(
        self,
        num_authors: int,
        model_name: str = "bert-base-cased",
        pooling: str = "mean",
        layers=(10, 11, 12),
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules=("query", "value"),
        classifier_dropout: float = 0.1,
    ):
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Unsupported pooling '{pooling}'")

        base = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        n_total = base.config.num_hidden_layers
        self.layers = sorted(set(int(layer_idx) for layer_idx in layers))
        if not self.layers or self.layers[0] < 1 or self.layers[-1] > n_total:
            raise ValueError(f"layers must be within [1, {n_total}], got {self.layers}")

        last_layer = self.layers[-1]
        base.encoder.layer = base.encoder.layer[:last_layer]
        base.config.num_hidden_layers = last_layer
        self.embedding_dim = base.config.hidden_size

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
        )
        self.encoder = get_peft_model(base, lora_cfg)
        self.pooling = pooling
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(self.embedding_dim, num_authors),
        )

    def _pool(self, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = h.float()  # pool in FP32 (also under fp16 autocast), like the frozen extractor
        if self.pooling == "cls":
            return h[:, 0]
        # Mean over the TEXT tokens only: [CLS] (position 0) and [SEP] (last real token) are excluded,
        # exactly as in the frozen model's embedding extraction.
        text_mask = attention_mask.clone()
        text_mask[:, 0] = 0
        last = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        text_mask[torch.arange(text_mask.size(0), device=text_mask.device), last] = 0
        mask = text_mask.unsqueeze(-1).to(h.dtype)
        return (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = out.hidden_states
        stacked = torch.stack([hidden_states[idx].float() for idx in self.layers], dim=0).mean(dim=0)
        return self._pool(stacked, attention_mask)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(input_ids, attention_mask))

    def trainable_state(self) -> dict:
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if "lora_" in k or k.startswith("classifier.")
        }

    def load_trainable_state(self, state: dict) -> None:
        _, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected state keys while loading encoder weights: {unexpected}")
