"""Load the dataset: read files, clean them, optionally mask content with spaCy.

Result: a DataFrame with one row per document and columns
    doc_id, split, author, genre, text
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# 1. Cleaning: Project Gutenberg boilerplate and the author's own name
# --------------------------------------------------------------------------
START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", re.I)
START_OLD = re.compile(r"\*END\*?\s*THE SMALL PRINT[^\n]*\n", re.I)
END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
# Credit paragraph right after the header: "Produced by David Widger ..."
CREDIT = re.compile(r"^[ \t*]*(?:Produced by|E-?text prepared by|Etext produced|Transcribed)"
                    r"[^\n]*(?:\n(?![ \t]*\n)[^\n]*)*", re.I | re.M)
# Last line of old files: "End of the Project Gutenberg EBook of X, by Y"
FOOTER = re.compile(r"^[ \t]*End of (?:the )?Project Gutenberg", re.I | re.M)


def strip_gutenberg(text: str) -> str:
    """Keep only the book: drop Gutenberg header, credits and footer."""
    m = START.search(text) or START_OLD.search(text)
    if m:
        text = text[m.end():]
    m = END.search(text)
    if m:
        text = text[:m.start()]
    m = CREDIT.search(text)
    if m and m.start() < 2000:              # credits only appear near the beginning
        text = text[:m.start()] + text[m.end():]
    m = FOOTER.search(text)
    if m:
        text = text[:m.start()]
    return text


def remove_author_name(text: str, folder: str) -> str:
    """Delete the author's name ("Bennett", "Arnold Bennett", "A. Bennett's"...) from his/her own books.

    `folder` is the author folder name, e.g. "05_Bennett, Arnold".
    """
    name = re.sub(r"^\d+_", "", folder)                       # drop numeric prefix
    if "," in name:
        surname, fore = [p.strip() for p in name.split(",", 1)]
    else:
        *fore_parts, surname = name.split()
        fore = " ".join(fore_parts)
    forenames = re.sub(r"[()]", " ", fore).split()

    prefix = r"(?:(?-i:[A-Z])\.\s*)*"                         # initials: "G. B. "
    if forenames:
        names = "|".join(re.escape(f) for f in sorted(forenames, key=len, reverse=True))
        prefix += rf"(?:(?:{names})\s+)*"
    pattern = re.compile(rf"\b{prefix}{re.escape(surname)}\b(?:['’]s)?", re.I)
    return pattern.sub("", text)


# --------------------------------------------------------------------------
# 2. Content masking with spaCy (proper nouns, named entities, numbers -> [MASK])
# --------------------------------------------------------------------------
MASK_ENT_LABELS = {
    "PERSON", "GPE", "LOC", "ORG", "NORP", "FAC", "EVENT", "WORK_OF_ART", "LAW", "PRODUCT",
    "DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "MONEY", "PERCENT",
}


def _split_text(text: str, limit: int) -> list:
    """Cut a text into contiguous pieces of <= `limit` chars (at a newline/space if possible).

    spaCy needs a lot of RAM on very long texts, so novels are processed in pieces.
    """
    pieces, start = [], 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start:
                end = cut
        pieces.append(text[start:end])
        start = end
    return pieces


def _mask_piece(text: str, doc, token: str) -> str:
    """Replace named entities and PROPN/NUM tokens of a spaCy Doc with `token`."""
    spans = [(e.start_char, e.end_char) for e in doc.ents if e.label_ in MASK_ENT_LABELS]
    spans += [(t.idx, t.idx + len(t.text)) for t in doc if t.pos_ in ("PROPN", "NUM") and t.text != "I"]
    if not spans:
        return text

    spans.sort()
    merged = [spans[0]]                                       # merge overlapping spans
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    out, last = [], 0
    for s, e in merged:
        out += [text[last:s], token]
        last = e
    out.append(text[last:])
    masked = "".join(out)
    esc = re.escape(token)
    return re.sub(rf"{esc}(?:\s+{esc})+", token, masked)      # "[MASK] [MASK]" -> "[MASK]"


def mask_texts(texts: list, token: str, piece_chars: int = 100_000) -> list:
    """Mask a list of documents with spaCy (slow: run once, the result is cached)."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])   # only tagger + NER needed

    pieces, owner = [], []
    for i, text in enumerate(texts):
        for piece in _split_text(text, piece_chars):
            pieces.append(piece)
            owner.append(i)

    out = [[] for _ in texts]
    print(f"[spaCy] masking {len(texts)} documents in {len(pieces)} pieces...")
    for k, (piece, doc) in enumerate(zip(pieces, nlp.pipe(pieces, batch_size=4))):
        out[owner[k]].append(_mask_piece(piece, doc, token))
        if (k + 1) % 200 == 0:
            print(f"  [spaCy] {k + 1}/{len(pieces)}")
    return ["".join(parts) for parts in out]


# --------------------------------------------------------------------------
# 3. Reading the dataset (train / validation / test folders + manifest)
# --------------------------------------------------------------------------
def safe_author_directory(author) -> str:
    """Same rule used by the dataset script to turn an author name into a folder name."""
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def read_documents(cfg, mask: bool) -> pd.DataFrame:
    """Read all documents of the dataset_splits folder (TR + VL + TS together).

    Expected layout (written by `10_optimize_genre_split.py --download`):
        <split_dir>/dataset_manifest.csv        columns: split, author, genre, gutenberg_id, status, ...
        <split_dir>/<split>/<author>/<id>.txt   split is "train", "validation" or "test"

    The manifest is the only place where the genre of a document is stored.
    Documents whose download failed are skipped.
    """
    root = Path(cfg.split_dir)
    manifest_path = root / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path, dtype={"gutenberg_id": str}, encoding="utf-8-sig")
    manifest = manifest[manifest["status"] != "failed"]

    rows, missing = [], []
    for r in manifest.itertuples():
        # The absolute `local_path` of the manifest is not portable: rebuild the path from the folder layout
        path = root / r.split / safe_author_directory(r.author) / f"{r.gutenberg_id}.txt"
        if not path.exists():
            missing.append(str(path))
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        text = remove_author_name(strip_gutenberg(text), r.author)
        rows.append({"doc_id": f"PG{r.gutenberg_id}", "split": r.split, "author": r.author,
                     "genre": r.genre, "text": text})
    if missing:
        print(f"WARNING: {len(missing)} file(s) listed in the manifest are missing, e.g. {missing[0]}")
    if not rows:
        raise FileNotFoundError(f"No documents found in {root}")

    df = pd.DataFrame(rows).sort_values(["split", "author", "doc_id"]).reset_index(drop=True)

    # Optional masking (cached: spaCy is slow)
    if mask:
        key = hashlib.md5("|".join(f"{d}:{len(t)}" for d, t in zip(df.doc_id, df.text)).encode()).hexdigest()[:8]
        cache = Path(cfg.cache_dir) / f"masked_{root.name}_{key}.pkl"
        if cache.exists():
            print(f"[spaCy] loaded cached masked texts: {cache}")
            df = pd.read_pickle(cache)
        else:
            df["text"] = mask_texts(df.text.tolist(), cfg.mask_token)
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_pickle(cache)
    return df
