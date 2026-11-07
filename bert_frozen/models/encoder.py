"""Frozen BERT: turns chunks of token ids into fixed-size vectors."""
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class FrozenBertEncoder:
    def __init__(self, model_name: str, pooling: str, layers: tuple, device):
        assert pooling in ("mean", "cls"), "pooling must be 'mean' or 'cls'"
        self.pooling = pooling
        self.layers = list(layers)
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

    def _pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """hidden: [B, T, d], attention_mask: [B, T] -> [B, d]"""
        if self.pooling == "cls":
            return hidden[:, 0]
        # Mean over the real text tokens only: no padding, no [CLS], no [SEP]
        mask = attention_mask.clone()
        last = mask.sum(dim=1) - 1                         # position of [SEP]
        mask[torch.arange(len(mask)), last] = 0
        mask[:, 0] = 0
        mask = mask.unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1)

    @torch.no_grad()
    def encode_ids(self, chunks: list, batch_size: int) -> torch.Tensor:
        """chunks: list of token-id lists. Returns a [N, d] tensor on CPU."""
        use_amp = self.device.type == "cuda"               # fp16: faster, half the memory
        out = []
        for i in tqdm(range(0, len(chunks), batch_size), desc="Encoding"):
            batch = [[self.tokenizer.cls_token_id] + c + [self.tokenizer.sep_token_id]
                     for c in chunks[i:i + batch_size]]
            tokens = self.tokenizer.pad({"input_ids": batch},
                                        return_tensors="pt").to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                enabled=use_amp):
                states = self.model(**tokens, output_hidden_states=True).hidden_states
            hidden = torch.stack([states[l] for l in self.layers]).float().mean(dim=0)
            out.append(self._pool(hidden, tokens["attention_mask"]).cpu())
        return torch.cat(out)
