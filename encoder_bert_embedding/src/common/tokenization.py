"""Tokenization with placeholders: every placeholder becomes EXACTLY ONE token, in every mask_mode.

Without this, "[MASK]" would be 1 token but "[NOUN]" would become "[", "NO", "##UN", "]" (4 tokens), and `ner`
and `content` would use the chunk budget differently: the comparison would not be fair.
ALL placeholders (also [MASK]) become plain words, so `ner` and `content` are treated in the same way.
Depends only on the tokenizer: no encoder, no Config.
"""
import re
from collections import Counter

PLACEHOLDER_TAGS = ("MASK", "NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")

# Which placeholders may appear in each mask_mode (used to detect a wrong dataset folder)
MODE_TAGS = {
    "none": (),
    "ner": ("MASK",),
    "content": ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"),
}

DEFAULT_PLACEHOLDER_WORDS = {
    "MASK": "mask", "NOUN": "noun", "PROPN": "name", "VERB": "verb",
    "ADJ": "quality", "ADV": "manner", "NUM": "number",
}

PLACEHOLDER_RE = re.compile(r"\[(" + "|".join(PLACEHOLDER_TAGS) + r")\]")


class PlaceholderTokenizer:
    """The model's tokenizer + the rule "one placeholder = one token".

    `tokenizer` can be injected (e.g. a stub in tests); normally it is loaded from `model_name`.
    """

    def __init__(self, model_name: str, placeholder_words: dict = None, tokenizer=None):
        words = dict(DEFAULT_PLACEHOLDER_WORDS if placeholder_words is None else placeholder_words)
        if set(words) != set(PLACEHOLDER_TAGS):
            raise ValueError(f"placeholder_words keys must be exactly {PLACEHOLDER_TAGS}")
        used = [w for w in words.values() if w is not None]
        if len(set(used)) != len(used):
            raise ValueError("placeholder_words must map every placeholder to a DIFFERENT word")
        if any(w is None for t, w in words.items() if t != "MASK"):
            raise ValueError('only "MASK" can be None (= the encoder\'s special mask token)')

        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tok = tokenizer
        self.model_name = model_name
        self.placeholder_words = words

        self.placeholder_ids = {}
        for tag, word in words.items():
            if word is None:
                self.placeholder_ids[tag] = tokenizer.mask_token_id
                continue
            ids = tokenizer(word, add_special_tokens=False, verbose=False)["input_ids"]
            if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
                raise ValueError(f"placeholder word '{word}' (for [{tag}]) is split by the tokenizer into "
                                 f"{tokenizer.convert_ids_to_tokens(ids)}: choose another word in placeholder_words")
            self.placeholder_ids[tag] = ids[0]
        if len(set(self.placeholder_ids.values())) != len(self.placeholder_ids):
            raise ValueError(f"two placeholders share the same token id: {self.placeholder_ids}")

    @property
    def cls_id(self) -> int:
        return self.tok.cls_token_id

    @property
    def sep_id(self) -> int:
        return self.tok.sep_token_id

    def encode(self, text: str):
        """Whole document -> (token ids without [CLS]/[SEP], Counter of the placeholders found).

        The text is cut at every placeholder; the placeholder becomes its single id and the text
        between two placeholders is tokenized normally.
        """
        parts = PLACEHOLDER_RE.split(text)               # [text, tag, text, tag, ..., text]
        texts, tags = parts[0::2], parts[1::2]
        pieces = self.tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
        ids = []
        for i, piece in enumerate(pieces):
            ids += piece
            if i < len(tags):
                ids.append(self.placeholder_ids[tags[i]])
        return ids, Counter(tags)
