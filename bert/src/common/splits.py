"""Book-level split of the TRAINING documents, shared by BertAA and by the frozen "same books" control.

BertAA trains the LoRA encoder on some books and fits the SVM head on the OTHERS (so the head never sees
embeddings of books the encoder has memorised). The frozen control uses the SAME function with the SAME
seed to fit its SVM only on the books that BertAA gives to its SVM head: any difference left between the
two models is then due to LoRA, not to the amount of data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_books(docs: pd.DataFrame, ratio: float, seed: int) -> tuple[set, pd.DataFrame]:
    """Choose, for every author, round(n_books * ratio) books for the SVM (at least 1, at most n_books - 1).

    `docs`: the training documents (columns doc_id, author). Returns (svm_doc_ids, report) where `report`
    has one row per author: n_books, n_svm_books, n_enc_books. The real share of SVM books is NOT exactly
    `ratio`: with few books per author it is much larger (e.g. 2 books -> 50%), so always look at the report.
    An author with a single book gets no SVM book (it cannot be split): the function warns about it.
    """
    if not 0.0 < float(ratio) < 1.0:
        raise ValueError("ratio must be strictly between 0 and 1")
    doc_to_author = dict(zip(docs["doc_id"], docs["author"].astype(str)))
    doc_ids = sorted(doc_to_author)
    if len(doc_ids) < 2:
        raise ValueError("Need at least 2 training documents to split books between encoder and SVM head")

    rng = np.random.default_rng(seed)
    svm_docs: set = set()
    single = []
    for author in sorted(set(doc_to_author.values())):
        a_docs = [d for d in doc_ids if doc_to_author[d] == author]
        if len(a_docs) < 2:
            single.append(author)
            continue
        n_svm = max(1, min(len(a_docs) - 1, int(round(len(a_docs) * ratio))))
        svm_docs.update(rng.choice(a_docs, size=n_svm, replace=False).tolist())
    if not svm_docs:
        raise ValueError("No author has >= 2 training books: cannot split books between encoder and SVM head")
    if single:
        print(f"WARNING: author(s) with a single training book get NO SVM book (they are never predicted): {single}")

    rows = []
    for author in sorted(set(doc_to_author.values())):
        a_docs = [d for d in doc_ids if doc_to_author[d] == author]
        n_svm = sum(d in svm_docs for d in a_docs)
        rows.append({"author": author, "n_books": len(a_docs), "n_svm_books": n_svm, "n_enc_books": len(a_docs) - n_svm})
    return svm_docs, pd.DataFrame(rows)
