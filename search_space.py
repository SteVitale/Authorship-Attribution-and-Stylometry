"""[NEW FILE] Research space shared with the frozen-BERT + SVM model. Keep it aligned with the colleague's.

Levels (cost for BertAA):
  - data + encoder level (mask_mode, strip_punct, chunk_size, layer_group): ONE LoRA fine-tuning per combination
  - head level (center, scale_by_genre, l2_normalize, C): grid over embeddings computed once (cheap)
"""
from src.models.bertaa.features import iter_head_configs # re-exported: valid (center, scale_by_genre, l2_normalize) combinations
from itertools import product

# Layer groups (1-indexed layers, averaged). TODO: replace with EXACTLY the colleague's layer_groups.
LAYER_GROUPS = {
    "last": [10, 11, 12],      # <-- PLACEHOLDER
    "middle": [5, 6, 7, 8],    # <-- PLACEHOLDER
}

ENCODER_SPACE = {
    "mask_mode": ["none", "ner", "content"], # none | ner: entities/proper nouns/numbers masked | content: ner + open-class words replaced by POS tags
    "strip_punct": [False],                  # only False in the research space: nothing to implement
    "chunk_size": [256, 510],                # tokens per chunk (max 510 for BERT: +2 for [CLS] and [SEP])
    "layer_group": ["last", "middle"],       # which layers are averaged
}

HEAD_SPACE = {
    "center": [False, True],          # subtract the mean embedding of each genre
    "scale_by_genre": [False, True],  # also divide by the per-genre std (needs center=True)
    "l2_normalize": [False, True],    # unit-norm vectors before the SVM
}
C_GRID = [0.01, 0.1, 1]               # SVM soft-margin parameter, chosen on validation inside SVMHead.fit


def iter_encoder_configs(space=ENCODER_SPACE):
    """Every combination of the encoder-level space (3 x 1 x 2 x 2 = 12 fine-tunings)."""
    keys = list(space)
    for values in product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))