"""Check that every placeholder becomes exactly ONE token in the chosen encoder. Run it once before `run.py cache`:

    python check_tokens.py

It needs internet only to download the tokenizer (a few KB), not the model. Nothing is written.
"""
import sys

from transformers import AutoTokenizer

from bert.src.config.config import Config

# Alternatives proposed when a word is split (only the ones that really are a single token are printed)
CANDIDATES = {
    "MASK": ["mask", "blank", "hidden"], "NOUN": ["noun", "thing", "object"], "PROPN": ["name", "title", "person"],
    "VERB": ["verb", "action", "act"], "ADJ": ["quality", "descriptive", "property", "attribute"],
    "ADV": ["manner", "how", "way", "degree"], "NUM": ["number", "figure", "count"],
}

cfg = Config()
tok = AutoTokenizer.from_pretrained(cfg.model_name)
print(f"Tokenizer: {cfg.model_name}\n")

print("1) Placeholders as they are written in the dataset files, WITHOUT the fix (just for comparison):")
for tag in cfg.placeholder_words:
    print(f"   [{tag}] -> {tok.tokenize(f'[{tag}]')}")

print("\n2) The words that replace them in embed.py (each must be exactly 1 token):")
bad = []
for tag, word in cfg.placeholder_words.items():
    pieces = tok.tokenize(word) if word is not None else [tok.mask_token]
    ok = len(pieces) == 1
    print(f"   [{tag}] -> '{word}' -> {pieces}  {'OK' if ok else 'PROBLEM: more than one token'}")
    if not ok:
        bad.append(tag)

if bad:
    print("\nPROBLEM: some words are split. Put another word in Config.placeholder_words (config.py), then run this again.")
    for tag in bad:
        single = [w for w in CANDIDATES[tag] if len(tok.tokenize(w)) == 1]
        print(f"   [{tag}] single-token alternatives: {single or 'none of my candidates, try another word'}")
    sys.exit(1)
print("\nAll placeholders are single tokens: you can run `python run.py cache`.")
