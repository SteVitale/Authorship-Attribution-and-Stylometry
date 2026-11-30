"""Punctuation model: frequency of each single punctuation mark.

Every character that is neither a letter/digit/underscore nor whitespace is a mark (apostrophes inside words and
brackets included). Placeholders are removed before counting, so the brackets of "[NOUN]" are NOT counted.
The set of marks is learned on the TRAIN chunks only. `count_type`: raw counts or tf-idf.

Run:  python stylometry/src/punctuation.py [--mask-modes none ner content] [--seeds 42 43 ...]
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import CountVectorizer

from stylo_common import PLACEHOLDER_RE, ModelSpec, StyloConfig, main

_PUNCT = re.compile(r"[^\w\s]")


def punct_tokens(text: str) -> list[str]:
    return _PUNCT.findall(PLACEHOLDER_RE.sub(" ", text))


def make_vectorizer(mask_mode: str, cfg: StyloConfig) -> CountVectorizer:
    return CountVectorizer(tokenizer=punct_tokens, token_pattern=None, lowercase=False, dtype="float32")


SPEC = ModelSpec(name="punctuation", make_vectorizer=make_vectorizer,
                 description="frequency of each punctuation mark + SVM")

if __name__ == "__main__":
    main(SPEC)
