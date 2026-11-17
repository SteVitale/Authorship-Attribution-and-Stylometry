import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model # to add lora to an existing model

class Encoder(nn.Module):
    def __init__(self, num_authors, model_name="roberta-base", pooling="mean", output_layer=9, # output layer is 1-indexed (start from 1 up to 12)
                 lora_r=8, lora_alpha=16, lora_dropout=0.1):
        """
        Initialization function for the BertAA encoder using LoRA.
        """
        # lora_r defines the rank (bigger rank = more capacity and parameters), lora_alpha scale factor of updates (generally 2*lora_r), target_modules defines to which layers in the attention add the adaptators
        super().__init__()
        assert pooling in ("mean", "cls")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) # from words to ids
        base = AutoModel.from_pretrained(model_name, add_pooling_layer=False) # from ids to vectors

        n_total = base.config.num_hidden_layers
        if output_layer < 1 or output_layer > n_total:
            raise ValueError(f"[ERR] output layer must be in range [1, {n_total}]")
        self.output_layer = output_layer
        base.encoder.layer = base.encoder.layer[:output_layer]
        base.config.num_hidden_layers = self.output_layer
        self.embedding_dim = base.config.hidden_size # only 1 output: the output layer

        lora_config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=["query", "value"])
        self.encoder = get_peft_model(base, lora_config) # returns the partially-frozen model
        self.pooling = pooling
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.embedding_dim, num_authors)) # dropout followed by linear classifier layer with num_authors outputs

    def _pool(self, h, mask):
        if self.pooling == "cls":
            return h[:, 0] # in case cls token is present (classification on that token)
        # for mean pooling...
        m = mask.unsqueeze(-1).to(h.dtype) # shape: [batch, length, 1]
        return (h*m).sum(1) / m.sum(1).clamp(min=1) # avoids division by zero using clamping in case a row is all padding. also remove padding elements from row according to mask m
        # result vector has shape [batch, 768] (an embedding for each chunk)


    def embed(self, input_ids, attention_mask):
        """
        Function to get the embedding from the input ids to vectors.
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state # shape: [batch, length, 768]. attention_mask says which tokens are real and which padding
        return self._pool(out.last_hidden_state, attention_mask)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass (encode + classify).
        """
        return self.classifier(self.embed(input_ids, attention_mask)) # returns cross entropy

    def trainable_state(self):
        """
        Function to save the weights trained with LoRA.
        """
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if "lora_" in k or k.startswith("classifier.")}

    def load_trainable_state(self, state):
        """
        Function to load the weights trained with LoRA using the names.
        """
        _, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected, unexpected