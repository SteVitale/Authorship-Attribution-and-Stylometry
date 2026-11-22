"""
stylometry_features.py -- estrazione di feature stilometriche dai libri del dataset.

Legge una cartella di file <id>.txt (un libro per file), li divide in chunk, estrae le
feature e scrive una tabella CSV (una riga per chunk).

Da terminale:
    python stylometry_features.py --texts-dir libri/ --out features.csv \
        --metadata metadata.csv --id-col id --split-col split --train-value train

Da un altro script Python:
    from stylometry_features import extract_dataset, StylometricExtractor
    ext = extract_dataset("libri/", "features.csv", metadata="metadata.csv",
                          split_col="split", train_value="train")
    # ext e' l'estrattore gia' "fittato" sul train: ext.transform(altri_testi)

Parti che dipendono dal train (fit): solo il vocabolario e l'IDF dei char n-grammi.
Le feature non sono standardizzate: la scalatura spetta a chi fa il modello.
La sintassi richiede spaCy: pip install spacy && python -m spacy download en_core_web_sm
(oppure --no-syntax per escluderla).
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# =============================================================== liste di riferimento
_FUNCTION_WORDS = """
a an the this that these those such each every either neither another other some any no
all both half enough much many more most few fewer less least several own same
what which whose whatever whichever
i me my mine myself we us our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs themselves one
someone somebody something anyone anybody anything everyone everybody everything
nobody nothing none
who whom whoever whomever where when why how wherever whenever however whether
about above across after against along alongside amid among amongst around as at before
behind below beneath beside besides between beyond by concerning despite down during
except for from in inside into like near of off on onto out outside over past per
regarding round since through throughout till to toward towards under underneath unlike
until unto up upon via with within without versus
and but or nor so yet although though because if unless whereas while whilst once than
lest therefore thus hence moreover furthermore nevertheless nonetheless otherwise
meanwhile consequently accordingly indeed instead
be am is are was were been being have has had having do does did doing done
will would shall should can could may might must ought need dare cannot
don't doesn't didn't isn't aren't wasn't weren't hasn't haven't hadn't won't wouldn't
shan't shouldn't can't couldn't mustn't needn't ain't
i'm i've i'll i'd you're you've you'll you'd he's she's it's we're we've we'll we'd
they're they've they'll they'd that's there's here's what's let's who's
not yes very too quite rather just only even also still already again ever never always
often sometimes usually seldom perhaps maybe almost nearly hardly scarcely barely merely
simply really then there here now soon twice far away back together else anyway somehow
somewhat anywhere somewhere everywhere nowhere ago ahead forth
two three first second third
"""
FUNCTION_WORDS = sorted(set(_FUNCTION_WORDS.split()))

# 17 tag Universal Dependencies (UPOS). spaCy restituisce anche "SPACE": viene ignorato.
UPOS_TAGS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART",
             "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]

PUNCT_MARKS = {
    ".": "period", ",": "comma", ";": "semicolon", ":": "colon", "!": "exclamation",
    "?": "question", "-": "hyphen", "\u2014": "emdash", "'": "apostrophe", '"': "quote",
    "(": "lparen", ")": "rparen",
}

# Etichette di dipendenza dei modelli inglesi di spaCy (set ClearNLP).
DEP_ADVCL, DEP_RELCL, DEP_CCOMP, DEP_ACL = "advcl", "relcl", "ccomp", "acl"
DEP_PASSIVE_AUX, DEP_CONJ, DEP_PREP = "auxpass", "conj", "prep"

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "prof", "capt", "col", "gen", "lieut", "sr", "jr",
           "vs", "messrs", "mme", "rev", "hon", "gov", "sgt", "maj", "cmdr"}

_CHAR_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                           "\u2013": "-", "_": None})
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
_SENT_END = re.compile(r"""([.!?]+["')\]]*)\s+(?=["'(\[]*[A-Z])""")
_PREV_WORD_RE = re.compile(r"([A-Za-z]+)$")
_PG_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                       re.I | re.S)
_PG_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I | re.S)

_GROUP_PREFIX = [("lex_", "lexical"), ("rich_", "richness"), ("punct_", "punctuation"),
                 ("fw_", "function_words"), ("pos_", "pos_tags"), ("posbi_", "pos_bigrams"),
                 ("syn_", "syntax")]


# ================================================================== pre-elaborazione
def strip_gutenberg(text: str) -> str:
    """Toglie intestazione e coda di Project Gutenberg se ancora presenti."""
    m = _PG_START.search(text)
    if m:
        text = text[m.end():]
    m = _PG_END.search(text)
    if m:
        text = text[:m.start()]
    return text


def normalize_text(text: str) -> str:
    """Uniforma le differenze di formattazione dei file Gutenberg, che non sono stile:
    apostrofi e virgolette curvi -> dritti, '--' -> trattino lungo, a capo e spazi multipli
    -> uno spazio (le righe sono a capo fisso), '_' (corsivo) rimosso."""
    t = text.translate(_CHAR_MAP).replace("--", "\u2014")
    return _WS_RE.sub(" ", t).strip()


def split_sentences(text: str) -> list[str]:
    """Divisione in frasi con regex, senza spezzare dopo abbreviazioni (Mr., Mrs., Dr., J.)."""
    sents, start = [], 0
    for m in _SENT_END.finditer(text):
        if m.group(1)[0] == ".":
            prev = _PREV_WORD_RE.search(text[max(0, m.start(1) - 12):m.start(1)])
            if prev:
                w = prev.group(1)
                if w.lower() in _ABBREV or (len(w) == 1 and w.isupper()):
                    continue
        sents.append(text[start:m.end(1)])
        start = m.end()
    if text[start:].strip():
        sents.append(text[start:])
    return [s.strip() for s in sents if s.strip()]


def chunk_text(text: str, n_words: int = 1000, max_chunks: int | None = None) -> list[str]:
    """Spezza un libro in chunk di ~n_words parole, tagliando a fine frase. Se i chunk sono
    piu' di max_chunks ne prende max_chunks equidistanti nel libro."""
    chunks, cur, cur_n = [], [], 0
    for s in split_sentences(normalize_text(text)):
        cur.append(s)
        cur_n += len(_WORD_RE.findall(s))
        if cur_n >= n_words:
            chunks.append(" ".join(cur))
            cur, cur_n = [], 0
    if cur and cur_n >= n_words // 2:
        chunks.append(" ".join(cur))
    if max_chunks and len(chunks) > max_chunks:
        idx = np.unique(np.linspace(0, len(chunks) - 1, max_chunks).round().astype(int))
        chunks = [chunks[i] for i in idx]
    return chunks


# ================================================================== feature lessicali
def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else 0.0


def _std(x) -> float:
    return float(np.std(x)) if len(x) else 0.0


def lexical_features(words: list[str], sentences: list[str]) -> dict:
    wl = [len(w.replace("'", "")) for w in words]
    sl = [len(_WORD_RE.findall(s)) for s in sentences]
    return {
        "lex_word_len_mean": _mean(wl),
        "lex_word_len_std": _std(wl),
        "lex_short_word_ratio": float(np.mean(np.array(wl) <= 3)) if wl else 0.0,
        "lex_sent_len_mean": _mean(sl),
        "lex_sent_len_std": _std(sl),
    }


def richness_features(lw: list[str], window: int = 1000) -> dict:
    """
    Calculate TTR, hapax ratio and Yule's K over consecutive
    word windows. Include the final incomplete window and
    calculate a word-count-weighted average.
    """

    out = {
        "rich_ttr": 0.0,
        "rich_hapax_ratio": 0.0,
        "rich_yule_k": 0.0,
    }

    n = len(lw)

    if n < 2:
        return out

    # Include every word, including the final incomplete window.
    wins = [
        lw[i:i + window]
        for i in range(0, n, window)
    ]

    ttr, hap, yk, weights = [], [], [], []

    for w in wins:

        counts = Counter(w)
        N = len(w)

        ttr.append(len(counts) / N)

        hap.append(
            sum(1 for frequency in counts.values()
                if frequency == 1) / N
        )

        yk.append(
            1e4 * (
                sum(frequency ** 2 for frequency in counts.values()) - N
            ) / (N ** 2)
        )

        weights.append(N)

    out.update(
        rich_ttr=float(np.average(ttr, weights=weights)),
        rich_hapax_ratio=float(np.average(hap, weights=weights)),
        rich_yule_k=float(np.average(yk, weights=weights)),
    )

    return out


def function_word_features(lw: list[str]) -> dict:
    cnt, n = Counter(lw), max(len(lw), 1)
    return {f"fw_{w}": cnt.get(w, 0) / n for w in FUNCTION_WORDS}


def punctuation_features(text: str) -> dict:
    n = max(len(text), 1)
    return {f"punct_{name}": 1000.0 * text.count(ch) / n for ch, name in PUNCT_MARKS.items()}


# ================================================================ feature sintattiche
@dataclass
class ParsedSentence:
    """Rappresentazione minima di una frase analizzata."""
    pos: list            # tag UPOS per token
    dep: list            # etichetta di dipendenza per token
    head: list           # indice della testa nella frase, -1 se radice
    np_lens: list = field(default_factory=list)   # lunghezza dei sintagmi nominali
    pp_lens: list = field(default_factory=list)   # lunghezza dei sintagmi preposizionali


_NLP = {}


def parse_with_spacy(texts: list[str], model: str = "en_core_web_sm", batch_size: int = 8,
                     n_process: int = 1) -> list[list[ParsedSentence]]:
    """Analisi con spaCy (tag, dipendenze, sintagmi)."""
    try:
        import spacy
    except ImportError as e:
        raise ImportError("serve spaCy: pip install spacy && python -m spacy download "
                          f"{model}  (oppure usa use_syntax=False / --no-syntax)") from e
    if model not in _NLP:
        _NLP[model] = spacy.load(model, disable=["ner", "lemmatizer"])
    nlp = _NLP[model]
    nlp.max_length = max(nlp.max_length, max((len(t) for t in texts), default=0) + 1000)
    out = []
    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        sents = []
        for sent in doc.sents:
            toks, s0 = list(sent), sent.start
            head = [t.head.i - s0 if (t.head.i != t.i and s0 <= t.head.i < sent.end) else -1
                    for t in toks]
            sents.append(ParsedSentence(
                pos=[t.pos_ for t in toks], dep=[t.dep_ for t in toks], head=head,
                np_lens=[len(nc) for nc in sent.noun_chunks],
                pp_lens=[sum(1 for _ in t.subtree) for t in toks if t.dep_ == DEP_PREP]))
        out.append(sents)
    return out


def _depths(head: list[int]) -> list[int]:
    depth = []
    for i in range(len(head)):
        d, j = 0, i
        while head[j] != -1 and d < len(head):
            j, d = head[j], d + 1
        depth.append(d)
    return depth


def pos_features(parsed: list[ParsedSentence]) -> tuple[dict, dict]:
    """Frequenze relative dei 17 tag UPOS e dei loro bigrammi (dentro la frase, 17x17)."""
    allowed = set(UPOS_TAGS)
    uni, bi = Counter(), Counter()
    for s in parsed:
        seq = [t for t in s.pos if t in allowed]
        uni.update(seq)
        bi.update(zip(seq, seq[1:]))
    nu, nb = max(sum(uni.values()), 1), max(sum(bi.values()), 1)
    f_uni = {f"pos_{t}": uni.get(t, 0) / nu for t in UPOS_TAGS}
    f_bi = {f"posbi_{a}_{b}": bi.get((a, b), 0) / nb for a in UPOS_TAGS for b in UPOS_TAGS}
    return f_uni, f_bi


def syntax_features(parsed: list[ParsedSentence]) -> dict:
    """Struttura della frase: sintagmi nominali e preposizionali (numero per frase e
    lunghezza media), subordinate, passive, coordinate, profondita' dell'albero."""
    ns = max(len(parsed), 1)
    deps, np_l, pp_l, dmax, dmean = Counter(), [], [], [], []
    for s in parsed:
        deps.update(s.dep)
        np_l += s.np_lens
        pp_l += s.pp_lens
        d = [x for x, p in zip(_depths(s.head), s.pos) if p != "SPACE"]
        if d:
            dmax.append(max(d))
            dmean.append(float(np.mean(d)))
    return {
        "syn_np_per_sent": len(np_l) / ns, "syn_np_len_mean": _mean(np_l),
        "syn_pp_per_sent": len(pp_l) / ns, "syn_pp_len_mean": _mean(pp_l),
        "syn_advcl_per_sent": deps[DEP_ADVCL] / ns, "syn_relcl_per_sent": deps[DEP_RELCL] / ns,
        "syn_ccomp_per_sent": deps[DEP_CCOMP] / ns, "syn_acl_per_sent": deps[DEP_ACL] / ns,
        "syn_passive_per_sent": deps[DEP_PASSIVE_AUX] / ns,
        "syn_coord_per_sent": deps[DEP_CONJ] / ns,
        "syn_depth_max_mean": _mean(dmax), "syn_depth_mean": _mean(dmean),
    }


# ======================================================================== estrattore
class StylometricExtractor:
    """Gruppi di colonne (tra parentesi il numero):
    lexical (5), richness (3), punctuation (12), function_words (317), char_ngrams (<= char_top_k),
    pos_tags (17), pos_bigrams (289), syntax (12). Gli ultimi tre solo con use_syntax=True."""

    def __init__(self, char_ngram_range=(3, 3), char_top_k=3000, char_min_df=5,
                 char_lowercase=False, use_char=True, richness_window=1000, use_syntax=True,
                 spacy_model="en_core_web_sm", spacy_batch_size=8, spacy_n_process=1):
        self.char_ngram_range, self.char_top_k, self.char_min_df = char_ngram_range, char_top_k, char_min_df
        self.char_lowercase, self.use_char = char_lowercase, use_char
        self.richness_window, self.use_syntax = richness_window, use_syntax
        self.spacy_model, self.spacy_batch_size, self.spacy_n_process = spacy_model, spacy_batch_size, spacy_n_process

    def _dense_row(self, text: str, parsed) -> dict:
        words = _WORD_RE.findall(text)
        lw = [w.lower() for w in words]
        row = {}
        row.update(lexical_features(words, split_sentences(text)))
        row.update(richness_features(lw, self.richness_window))
        row.update(punctuation_features(text))
        row.update(function_word_features(lw))
        if self.use_syntax:
            f_uni, f_bi = pos_features(parsed or [])
            row.update(f_uni)
            row.update(f_bi)
            row.update(syntax_features(parsed or []))
        return row

    def fit(self, texts):
        """Calcola dal train il vocabolario dei char n-grammi (i char_top_k piu' frequenti)."""
        texts_n = [normalize_text(t) for t in texts]
        if self.use_char:
            self.char_vec_ = TfidfVectorizer(
                analyzer="char", ngram_range=self.char_ngram_range, lowercase=self.char_lowercase,
                max_features=self.char_top_k, min_df=self.char_min_df, sublinear_tf=True,
                dtype=np.float32).fit(texts_n)
            self.char_names_ = ["char_" + g.replace(" ", "_")
                                for g in self.char_vec_.get_feature_names_out()]
        else:
            self.char_names_ = []
        self.dense_names_ = list(self._dense_row("", [] if self.use_syntax else None))
        self.feature_names_ = self.dense_names_ + self.char_names_
        groups = {g: [] for _, g in _GROUP_PREFIX}
        for n in self.dense_names_:
            for pre, g in _GROUP_PREFIX:
                if n.startswith(pre):
                    groups[g].append(n)
                    break
        groups["char_ngrams"] = list(self.char_names_)
        self.feature_groups_ = {g: c for g, c in groups.items() if c}
        return self

    def transform(self, texts, parsed=None):
        """DataFrame float32: una riga per testo, una colonna per feature."""
        if not hasattr(self, "dense_names_"):
            raise RuntimeError("chiama prima fit()")
        texts_n = [normalize_text(t) for t in texts]
        if self.use_syntax:
            if parsed is None:
                parsed = parse_with_spacy(texts_n, self.spacy_model, self.spacy_batch_size,
                                          self.spacy_n_process)
            if len(parsed) != len(texts_n):
                raise ValueError("parsed e texts devono avere la stessa lunghezza")
        else:
            parsed = [None] * len(texts_n)
        rows = [self._dense_row(t, p) for t, p in zip(texts_n, parsed)]
        dense = pd.DataFrame(rows, columns=self.dense_names_).astype(np.float32)
        if not self.use_char:
            return dense
        char = self.char_vec_.transform(texts_n).toarray()
        return pd.concat([dense, pd.DataFrame(char, columns=self.char_names_)], axis=1)

    def fit_transform(self, texts, parsed=None):
        return self.fit(texts).transform(texts, parsed=parsed)


# ================================================================== lettura del dataset
def _norm_id(x) -> str:
    s = re.sub(r"\.0$", "", str(x).strip().lower())
    return re.sub(r"^pg", "", s)


def index_dataset(texts_dir, metadata=None, id_col="id") -> pd.DataFrame:
    """Elenco dei libri: una riga per file <id>.txt (anche in sottocartelle), con le colonne
    del file di metadata (CSV, o TSV se l'estensione e' .tsv) agganciate tramite l'id."""
    paths = sorted(Path(texts_dir).rglob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"nessun file .txt in {texts_dir}")
    books = pd.DataFrame({"book_id": [_norm_id(p.stem) for p in paths],
                          "path": [str(p) for p in paths]})
    if metadata:
        sep = "\t" if str(metadata).lower().endswith((".tsv", ".tab")) else ","
        meta = pd.read_csv(metadata, sep=sep, dtype=str)
        if id_col not in meta.columns:
            raise KeyError(f"colonna '{id_col}' non trovata nel metadata; colonne: {list(meta.columns)}")
        meta = meta.rename(columns={c: f"meta_{c}" for c in ("path", "chunk", "text") if c in meta.columns})
        meta = meta.rename(columns={id_col: "book_id"})
        meta["book_id"] = meta["book_id"].map(_norm_id)
        books = books.merge(meta.drop_duplicates("book_id"), on="book_id", how="inner")
        if books.empty:
            raise ValueError("nessun id del metadata corrisponde ai nomi dei file .txt "
                             f"(esempi file: {[p.stem for p in paths[:3]]})")
    return books


def _book_chunks(path, chunk_words, max_chunks) -> list[str]:
    text = strip_gutenberg(Path(path).read_text(encoding="utf-8", errors="replace"))
    if not chunk_words:
        return [normalize_text(text)]
    return chunk_text(text, chunk_words, max_chunks)


def extract_dataset(texts_dir, out_csv, metadata=None, id_col="id", split_col=None,
                    train_value="train", chunk_words=1000, max_chunks=10, batch_books=50,
                    fit_max_chunks=50000, limit_books=None, **extractor_kwargs):
    """Estrae le feature da tutti i libri e le scrive in out_csv (una riga per chunk, con
    book_id, numero del chunk, le colonne del metadata e le feature). Il vocabolario dei
    char n-grammi e' calcolato solo sui libri con split_col == train_value (se split_col e'
    omesso, su tutti: attenzione, in quel caso il test contribuisce al vocabolario).
    chunk_words=0 usa il libro intero come un unico testo (lento e pesante con spaCy).
    Restituisce l'estrattore fittato, salvato anche in <out_csv>.extractor.joblib."""
    books = index_dataset(texts_dir, metadata, id_col)
    if limit_books:
        books = books.head(limit_books)
    if split_col:
        if split_col not in books.columns:
            raise KeyError(f"colonna '{split_col}' non trovata; colonne: {list(books.columns)}")
        train_books = books[books[split_col] == train_value]
        if train_books.empty:
            raise ValueError(f"nessun libro con {split_col} == {train_value!r}; "
                             f"valori presenti: {sorted(books[split_col].dropna().unique())[:10]}")
    else:
        print("ATTENZIONE: nessuno split indicato, il fit usa tutti i libri.")
        train_books = books

    train_texts = [t for p in train_books["path"] for t in _book_chunks(p, chunk_words, max_chunks)]
    if not train_texts:
        raise ValueError("nessun testo utilizzabile per il fit")
    if len(train_texts) > fit_max_chunks:
        pick = np.random.default_rng(0).choice(len(train_texts), fit_max_chunks, replace=False)
        train_texts = [train_texts[i] for i in pick]
    ext = StylometricExtractor(**extractor_kwargs).fit(train_texts)
    del train_texts

    meta_cols = [c for c in books.columns if c not in ("book_id", "path")]
    taken = set(ext.feature_names_) | {"book_id", "chunk"}
    rename = {c: f"meta_{c}" for c in meta_cols if c in taken}
    first = True
    for i in range(0, len(books), batch_books):
        texts, rows = [], []
        for _, b in books.iloc[i:i + batch_books].iterrows():
            for k, t in enumerate(_book_chunks(b["path"], chunk_words, max_chunks)):
                texts.append(t)
                rows.append({"book_id": b["book_id"], "chunk": k, **{c: b[c] for c in meta_cols}})
        if texts:
            out = pd.concat([pd.DataFrame(rows).rename(columns=rename), ext.transform(texts)], axis=1)
            out.to_csv(out_csv, mode="w" if first else "a", header=first, index=False,
                       float_format="%.6g")
            first = False
        print(f"libri {min(i + batch_books, len(books))}/{len(books)}")
    joblib.dump(ext, f"{out_csv}.extractor.joblib")
    return ext


def main():
    ap = argparse.ArgumentParser(description="Estrazione di feature stilometriche dal dataset.")
    ap.add_argument("--texts-dir", required=True, help="cartella con i file <id>.txt")
    ap.add_argument("--out", required=True, help="CSV di output")
    ap.add_argument("--metadata", help="CSV/TSV con i metadati (autore, genere, split, ...)")
    ap.add_argument("--id-col", default="id", help="colonna del metadata con l'id del libro")
    ap.add_argument("--split-col", help="colonna del metadata con lo split (train/val/test)")
    ap.add_argument("--train-value", default="train", help="valore di --split-col per il train")
    ap.add_argument("--chunk-words", type=int, default=1000, help="parole per chunk (0 = libro intero)")
    ap.add_argument("--max-chunks", type=int, default=10, help="massimo di chunk per libro")
    ap.add_argument("--char-top-k", type=int, default=3000, help="numero di char n-grammi")
    ap.add_argument("--batch-books", type=int, default=50, help="libri elaborati per volta")
    ap.add_argument("--limit-books", type=int, help="usa solo i primi N libri (per provare)")
    ap.add_argument("--no-syntax", action="store_true", help="salta le feature sintattiche (no spaCy)")
    a = ap.parse_args()
    extract_dataset(a.texts_dir, a.out, metadata=a.metadata, id_col=a.id_col,
                    split_col=a.split_col, train_value=a.train_value,
                    chunk_words=a.chunk_words, max_chunks=a.max_chunks,
                    batch_books=a.batch_books, limit_books=a.limit_books,
                    char_top_k=a.char_top_k, use_syntax=not a.no_syntax)


if __name__ == "__main__":
    main()
