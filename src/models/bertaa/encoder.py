import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model # to add lora to an existing model

class Encoder(nn.Module):
    # [CHANGED] 'output_layer' (one layer) replaced by 'layers': the 1-indexed layers whose hidden states are AVERAGED. This implements the research-space parameter 'layer_group' ("last" / "middle", see LAYER_GROUPS in search_space.py).
    # [CHANGED] default model_name aligned with BERTAA_CFG (bert-base-cased); the value actually used always comes from the config.
    def __init__(self, num_authors, model_name="bert-base-cased", pooling="mean", layers=(10, 11, 12), # layers are 1-indexed (start from 1 up to 12)
                 lora_r=8, lora_alpha=16, lora_dropout=0.1,
                 target_modules=("query", "value"), classifier_dropout=0.1): # [GEMINI] Added configurable target_modules and classifier_dropout
        """
        Initialization function for the BertAA encoder using LoRA.
        """
        # lora_r defines the rank (bigger rank = more capacity and parameters), lora_alpha scale factor of updates (generally 2*lora_r), target_modules defines to which layers in the attention add the adaptators
        super().__init__()
        assert pooling in ("mean", "cls")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) # from words to ids
        base = AutoModel.from_pretrained(model_name, add_pooling_layer=False) # from ids to vectors (avoid pooling done from the model, we do it manually)

        n_total = base.config.num_hidden_layers
        # [CHANGED] validate the whole list of layers instead of a single output_layer
        self.layers = sorted(set(int(l) for l in layers))
        if self.layers[0] < 1 or self.layers[-1] > n_total:
            raise ValueError(f"[ERR] layers must be in range [1, {n_total}]")
        last = self.layers[-1]
        # [CHANGED] truncate the model after the LAST layer of the group (e.g. group [5,6,7,8] -> 8-layer model): layers above are never used, so they are not computed
        base.encoder.layer = base.encoder.layer[:last]
        base.config.num_hidden_layers = last
        self.embedding_dim = base.config.hidden_size # [CHANGED] still 768: the layers of the group are averaged, not concatenated

        lora_config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=list(target_modules)) # only change query and value matrices, not keys
        self.encoder = get_peft_model(base, lora_config) # returns the partially-frozen model
        self.pooling = pooling
        self.classifier = nn.Sequential(nn.Dropout(classifier_dropout), nn.Linear(self.embedding_dim, num_authors)) # dropout followed by linear classifier layer with num_authors outputs

    def _pool(self, h, mask):
        if self.pooling == "cls":
            return h[:, 0] # in case cls token is present (classification on that token)
        # for mean pooling...
        m = mask.unsqueeze(-1).to(h.dtype) # shape: [batch, length, 1]
        return (h*m).sum(1) / m.sum(1).clamp(min=1) # avoids division by zero using clamping in case a row is all padding. also remove padding elements from row according to mask m
        # result vector has shape [batch, 768] (an embedding for each chunk)


    def embed(self, input_ids, attention_mask):
        """
        Function to get the embedding from the input ids to vectors.
        """
        # [CHANGED] ask the model for the output of every layer (output_hidden_states=True) and average the selected ones
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hs = out.hidden_states # tuple: hs[0] = embedding layer output, hs[k] = output of transformer layer k (1-indexed)
        h = torch.stack([hs[l] for l in self.layers]).mean(0) # [CHANGED] shape: [batch, length, 768], mean over the layers of the group
        return self._pool(h, attention_mask)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass (encode + classify).
        """
        return self.classifier(self.embed(input_ids, attention_mask)) # returns logits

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