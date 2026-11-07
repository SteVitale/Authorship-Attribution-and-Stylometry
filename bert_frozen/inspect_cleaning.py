"""Look at the texts after cleaning (read only, changes nothing).

Run:  python inspect_cleaning.py
"""
import re

from common.config import Config
from preprocessing.cleaning import parse_author
from preprocessing.loading import read_documents

cfg = Config()
docs = read_documents(cfg)
print(f"\n{len(docs)} documents. Length in characters:")
print(docs[cfg.text_col].str.len().describe().round(0).to_string())

print("\n===== Random samples (start | end) =====")
for _, r in docs.sample(n=min(6, len(docs)), random_state=0).iterrows():
    t = r[cfg.text_col]
    print(f"\n--- {r[cfg.doc_col]} ({r[cfg.label_col]}) ---")
    print("START:", t[:300].replace("\n", " "))
    print("END:  ", t[-300:].replace("\n", " "))

print("\n===== Leftovers: Gutenberg words anywhere, author surname anywhere =====")
boiler = re.compile(r"gutenberg|transcriber|\be-?text\b|^[ \t*]*(?-i:Produced by)", re.I | re.M)
for _, r in docs.iterrows():
    t = r[cfg.text_col]
    surname = parse_author(r[cfg.label_col])[0]
    hits = list(boiler.finditer(t))
    n_name = len(re.findall(rf"\b{re.escape(surname)}\b", t, flags=re.I))
    if hits or n_name:
        print(f"\n{r[cfg.doc_col]:<24} boilerplate hits: {len(hits)}, '{surname}' hits: {n_name}")
        for m in hits[:2]:
            print("   ...", t[max(0, m.start() - 60):m.end() + 60].replace("\n", " "))