"""Function-words model: frequency of each function word in the chunk.

The list of function words is the English stop-word list of spaCy (`spacy.lang.en.stop_words.STOP_WORDS`),
a FIXED vocabulary (not learned from the training set). Contractions are split like spaCy does
("don't" -> "do" + "n't", "it's" -> "it" + "'s"), so that entries like "n't" or "'s" can match.
Placeholders are not function words and are ignored (the words are never looked inside them).

Needs:  pip install spacy   (the language model is NOT needed, only the stop-word list)
Run:    python stylometry/src/function_words.py [--mask-modes none ner content] [--seeds 42 43 ...]
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import CountVectorizer

from stylo_common import PLACEHOLDER_RE, TOKEN_RE, ModelSpec, StyloConfig, main

_CONTRACTION = re.compile(r"^(.+?)(n't|'s|'ll|'re|'ve|'d|'m)$", re.IGNORECASE)


def load_function_words() -> list[str]:
    try:
        from spacy.lang.en.stop_words import STOP_WORDS
    except ImportError as e:
        raise SystemExit("spaCy is required for the function-word list: pip install spacy") from e
    return sorted({w.lower().replace("’", "'") for w in STOP_WORDS})


def fw_tokens(text: str) -> list[str]:
    """Lower-cased words, contractions split like spaCy; placeholders, numbers and punctuation are dropped."""
    out = []
    for m in TOKEN_RE.finditer(text):
        t = m.group(0)
        if PLACEHOLDER_RE.fullmatch(t) or not t[0].isalpha():
            continue
        t = t.lower().replace("’", "'")
        c = _CONTRACTION.match(t)
        out += [c.group(1), c.group(2)] if c else [t]
    return out


def make_vectorizer(mask_mode: str, cfg: StyloConfig) -> CountVectorizer:
    return CountVectorizer(tokenizer=fw_tokens, token_pattern=None, lowercase=False, vocabulary=load_function_words(),
                           dtype="float32")


SPEC = ModelSpec(name="function_words", make_vectorizer=make_vectorizer,
                 description="function-word frequencies (spaCy list) + SVM")

if __name__ == "__main__":
    main(SPEC)
