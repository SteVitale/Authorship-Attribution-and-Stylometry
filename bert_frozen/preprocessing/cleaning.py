"""Remove the Project Gutenberg header/footer, the author's name, and mask content via spaCy."""
import re

START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", re.I)
START_OLD = re.compile(r"\*END\*?\s*THE SMALL PRINT[^\n]*\n", re.I)

END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
# Credit paragraph right after the start marker: "Produced by David Widger ..."
CREDIT = re.compile(r"^[ \t*]*(?:Produced by|E-?text prepared by|Etext produced|Transcribed)"
                    r"[^\n]*(?:\n(?![ \t]*\n)[^\n]*)*", re.I | re.M)
# Last line of the book: "End of the Project Gutenberg EBook of X, by Y"
FOOTER = re.compile(r"^[ \t]*End of (?:the )?Project Gutenberg", re.I | re.M)

_NLP = None

# Named entity labels that carry topic/character/setting information
MASK_ENT_LABELS = {
    "PERSON", "GPE", "LOC", "ORG", "NORP", "FAC",
    "EVENT", "WORK_OF_ART", "LAW", "PRODUCT",
    "DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "MONEY", "PERCENT",
}


def _get_spacy_nlp():
    """Lazy-load spaCy with only tagger and NER enabled for maximum CPU speed."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        _NLP.max_length = 6_000_000  # handle long Victorian novels without splitting errors
    return _NLP


def strip_gutenberg(text: str):
    """Keep only the book, without Gutenberg header, credits and footer.

    Returns (text, found_start, found_end).
    """
    m = START.search(text) or START_OLD.search(text)
    if m:
        text = text[m.end():]
    found_start = m is not None

    m = END.search(text)
    found_end = m is not None
    if m:
        text = text[:m.start()]

    m = CREDIT.search(text)
    if m and m.start() < 2000:                       # only near the beginning
        text = text[:m.start()] + text[m.end():]

    m = FOOTER.search(text)
    if m:
        text, found_end = text[:m.start()], True
    return text, found_start, found_end


def parse_author(folder: str):
    """Folder "05_Bennett, Arnold" -> ("Bennett", ["Arnold"]).

    A numeric prefix ("05_") and parentheses are ignored; "Name Surname"
    (no comma) is accepted too.
    """
    name = re.sub(r"^\d+_", "", folder)
    if "," in name:
        surname, fore = [p.strip() for p in name.split(",", 1)]
    else:
        *fore_parts, surname = name.split()
        fore = " ".join(fore_parts)
    return surname, re.sub(r"[()]", " ", fore).split()


def author_pattern(folder: str):
    """Regex for the author's name: "Bennett", "Bennett's", "Arnold Bennett", "A. Bennett"."""
    surname, forenames = parse_author(folder)
    prefix = r"(?:(?-i:[A-Z])\.\s*)*"                       # initials: "G. B. "
    if forenames:
        names = "|".join(re.escape(f) for f in sorted(forenames, key=len, reverse=True))
        prefix += rf"(?:(?:{names})\s+)*"                   # forenames from the folder name
    return re.compile(rf"\b{prefix}{re.escape(surname)}\b(?:['’]s)?", re.I)


def remove_author_name(text: str, folder: str):
    """Delete the name of the author from his/her own document.

    Returns (text, number of occurrences removed).
    """
    return author_pattern(folder).subn("", text)


def _apply_spans_mask(text: str, doc, mask_token: str) -> tuple[str, int]:
    """Replace all NER entities and PROPN/NUM tokens in a spaCy Doc with mask_token."""
    spans = []
    for ent in doc.ents:
        if ent.label_ in MASK_ENT_LABELS:
            spans.append((ent.start_char, ent.end_char))

    for tok in doc:
        if tok.pos_ in ("PROPN", "NUM") and tok.text != "I":
            spans.append((tok.idx, tok.idx + len(tok.text)))

    if not spans:
        return text, 0

    # Merge overlapping or adjacent character intervals
    spans.sort(key=lambda x: x[0])
    merged = [spans[0]]
    for cur_start, cur_end in spans[1:]:
        prev_start, prev_end = merged[-1]
        if cur_start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, cur_end))
        else:
            merged.append((cur_start, cur_end))

    pieces = []
    last_idx = 0
    for start, end in merged:
        pieces.append(text[last_idx:start])
        pieces.append(mask_token)
        last_idx = end
    pieces.append(text[last_idx:])

    masked_text = "".join(pieces)
    esc = re.escape(mask_token)
    masked_text = re.sub(rf"{esc}(?:\s+{esc})+", mask_token, masked_text)
    return masked_text, len(merged)


def _split_text(text: str, limit: int) -> list:
    """Cut a text into contiguous pieces of at most `limit` characters, at a paragraph /
    line / space boundary when possible. "".join(pieces) == text."""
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


def mask_corpus_spacy(texts: list[str], mask_token: str = "[MASK]", batch_size: int = 4,
                      piece_chars: int = 100_000, n_process: int = 1) -> tuple[list[str], int]:
    """Mask a list of documents with spaCy.

    Every document is processed in pieces of ~piece_chars characters: spaCy needs about 1 GB of
    RAM per 100k characters at once, so a whole novel in one call can exhaust the memory.
    """
    nlp = _get_spacy_nlp()
    pieces, owner = [], []
    for i, text in enumerate(texts):
        for piece in _split_text(text, piece_chars):
            pieces.append(piece)
            owner.append(i)

    masked = [[] for _ in texts]
    total_masked = 0
    print(f"[spaCy] Content masking: {len(texts)} documents in {len(pieces)} pieces...")
    for k, (piece, doc) in enumerate(zip(pieces, nlp.pipe(pieces, batch_size=batch_size, n_process=n_process)), start=1):
        m_text, count = _apply_spans_mask(piece, doc, mask_token)
        masked[owner[k - 1]].append(m_text)
        total_masked += count
        if k % 200 == 0 or k == len(pieces):
            print(f"  [spaCy] {k}/{len(pieces)} pieces ({total_masked:,} entities/proper nouns so far)")
    return ["".join(parts) for parts in masked], total_masked