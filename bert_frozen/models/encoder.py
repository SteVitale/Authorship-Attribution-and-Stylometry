"""Frozen BERT: turns chunks of token ids into fixed-size vectors."""
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class FrozenBertEncoder:
    def __init__(self, model_name: str, pooling: str, device):
        assert pooling in ("mean", "cls"), "pooling must be 'mean' or 'cls'"
        self.pooling = pooling
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)

        # Freeze: eval mode (no dropout) and no gradients
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def tokenize(self, text: str) -> list:
        """Token ids of a whole document, without [CLS]/[SEP]."""
        return self.tokenizer(text, add_special_tokens=False,
                              verbose=False)["input_ids"]

    def _pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """hidden: [B, T, d], mask: [B, T] -> [B, d]"""
        if self.pooling == "cls":
            return hidden[:, 0]
        # Mean over real tokens only (ignore padding)
        mask = mask.unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1)

    @torch.no_grad()
    def encode_ids(self, chunks: list, batch_size: int) -> torch.Tensor:
        """chunks: list of token-id lists. Returns a [N, d] tensor on CPU."""
        out = []
        for i in tqdm(range(0, len(chunks), batch_size), desc="Encoding"):
            batch = [self.tokenizer.build_inputs_with_special_tokens(c)
                     for c in chunks[i:i + batch_size]]
            tokens = self.tokenizer.pad({"input_ids": batch},
                                        return_tensors="pt").to(self.device)
            hidden = self.model(**tokens).last_hidden_state
            out.append(self._pool(hidden, tokens["attention_mask"]).cpu())
        return torch.cat(out)
