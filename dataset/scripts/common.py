"""Shared SPGC metadata loading, preprocessing, and genre classification."""

from pathlib import Path
import ast
import re
import unicodedata

import pandas as pd

URL = (
    "https://zenodo.org/records/2422561/files/"
    "SPGC-metadata-2018-07-18.csv?download=1"
)

GENRES = {
    "fiction": re.compile(
        r"\bfiction\b|\bfantasy literature\b|\bfairy tales?\b|"
        r"\bshort stories?\b|\bstories\b|\bnovels?\b|\bromance\b|"
        r"\bbildungsromans?\b|\bscience fiction\b|\badventure stories\b|"
        r"\bdetective and mystery stories\b|\blove stories\b|"
        r"\bwestern stories\b|\bdomestic fiction\b",
        re.IGNORECASE,
    ),
    "poetry": re.compile(
        r"\bpoetry\b|\bpoems?\b|\bballads?\b|\bsonnets?\b|\bverse\b",
        re.IGNORECASE,
    ),
    "drama": re.compile(
        r"\bdrama\b|\bplays\b|\btragedies\b|\bcomedies\b",
        re.IGNORECASE,
    ),
    "nonfiction": re.compile(
        r"\bessays?\b|\bbiograph(?:y|ies)\b|\bautobiograph(?:y|ies)\b|"
        r"\bspeeches\b|\bsermons\b|\bpersonal narratives\b|"
        r"\bdescription and travel\b|\bvoyages and travels\b|"
        r"\bhistory and criticism\b|\bphilosoph(?:y|ies)\b|\bethics\b|"
        r"\bpolitical science\b|\beconomics\b|\bmathematics\b|"
        r"\bcalculus\b|\bregimental histories\b",
        re.IGNORECASE,
    ),
    "letters": re.compile(
        r"\bletters\b|\bcorrespondence\b", 
        re.IGNORECASE
    ),
}
GENRE_COLUMNS = list(GENRES)
COLLECTION_PATTERN = r"complete works|collected|selected|anthology|works of"
UNKNOWN_AUTHOR_PATTERN = r"\b(?:Various|Anonymous|Unknown)\b"
GUTENBERG_START_MARKER = re.compile(
    r"^\s*\*{0,3}\s*START\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b",
    re.IGNORECASE,
)
GUTENBERG_END_MARKER = re.compile(
    r"^\s*(?:\*{0,3}\s*)?END\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b"
    r"|^\s*End\s+of\s+(?:the\s+)?Project\s+Gutenberg\s+EBook\b",
    re.IGNORECASE,
)


def clean_gutenberg_text(text):
    """Keep only the text between Project Gutenberg's wrapper markers."""
    lines = text.lstrip("\ufeff").splitlines()
    start = next(
        (i for i, line in enumerate(lines) if GUTENBERG_START_MARKER.match(line)),
        None,
    )
    if start is None:
        raise ValueError("Project Gutenberg start marker not found")
    end = next(
        (
            i for i in range(start + 1, len(lines))
            if GUTENBERG_END_MARKER.match(lines[i])
        ),
        None,
    )
    if end is None:
        raise ValueError("Project Gutenberg end marker not found after start marker")
    cleaned = "\n".join(lines[start + 1 : end]).strip()
    if not cleaned:
        raise ValueError("No book text between Project Gutenberg markers")
    return cleaned + "\n"


def count_word_chunks(text, chunk_words):
    """Count complete non-overlapping chunks using whitespace-separated words."""
    if chunk_words < 1:
        raise ValueError("chunk_words must be at least 1")
    return len(re.findall(r"\S+", text)) // chunk_words


def parse_metadata(value):
    """Parse string representations of lists, sets, or tuples."""
    if isinstance(value, (list, set, tuple)):
        return list(value)
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if isinstance(parsed, (list, set, tuple)):
        return list(parsed)
    if isinstance(parsed, str):
        return [parsed]
    return []


def is_english_only(value):
    """Return whether metadata lists only English language codes."""
    languages = parse_metadata(value)
    if not languages:
        return False
    return all(
        str(language).strip().lower().replace("_", "-").split("-", 1)[0]
        in {"en", "eng"}
        for language in languages
    )


def normalize_title(title):
    """Normalize a title for approximate duplicate detection/search."""
    title = str(title).split("\n")[0].lower()
    title = unicodedata.normalize("NFKD", title)
    title = title.encode("ascii", "ignore").decode("ascii")
    title = re.sub(r"[^a-z0-9]+", " ", title)
    return re.sub(r"\s+", " ", title).strip()


def classify_subject(subject):
    """Assign at most one heuristic genre to an individual subject."""
    subject = str(subject).lower()
    for genre, pattern in GENRES.items():
        if pattern.search(subject):
            return genre
    return None


def classify_document(subjects):
    """Return all distinct heuristic genres found in a document's subjects."""
    genres = {
        genre for subject in subjects
        if (genre := classify_subject(subject)) is not None
    }
    return sorted(genres)


def load_metadata(url=URL, local_path="../data/SPGC-metadata-raw.csv"):
    local_file = Path(local_path)
    
    # Se il file grezzo esiste già in locale, evita il download
    if local_file.exists():
        print(f"Caricamento metadati SPGC dal file locale: {local_file}")
        return pd.read_csv(local_file)
        
    # Altrimenti scaricalo e salvalo in locale per i futuri avvii
    print(f"Download metadati SPGC da {url} in corso...")
    df = pd.read_csv(url)
    
    local_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(local_file, index=False)
    
    return df


def preprocess_metadata(raw_df, verbose=True):
    """Apply the project's established filters and approximate deduplication."""
    df = raw_df.copy()
    df["lang"] = df["language"].apply(parse_metadata)
    df["subjects_list"] = df["subjects"].apply(parse_metadata)
    df["downloads"] = pd.to_numeric(df["downloads"], errors="coerce").fillna(0)

    df = df[
        df["lang"].apply(is_english_only)
        & df["type"].eq("Text")
        & df["author"].notna()
        & df["title"].notna()
    ].copy()

    df["author"] = df["author"].str.strip()
    df = df[
        ~df["author"].str.contains(
            UNKNOWN_AUTHOR_PATTERN, case=False, na=False, regex=True
        )
    ].copy()
    df = df[
        ~df["title"].str.contains(
            COLLECTION_PATTERN, case=False, na=False, regex=True
        )
    ].copy()

    duplicate_ids = int(df["id"].duplicated().sum())
    df = df.drop_duplicates(subset="id", keep="first").copy()

    df["normalized_title"] = df["title"].apply(normalize_title)
    df = df.sort_values("downloads", ascending=False)
    duplicate_author_titles = int(
        df.duplicated(subset=["author", "normalized_title"]).sum()
    )
    df = df.drop_duplicates(
        subset=["author", "normalized_title"], keep="first"
    ).copy()

    df = df.reset_index(drop=True)
    if verbose:
        print("\nPREPROCESSING")
        print("-" * 50)
        print("Original records:", len(raw_df))
        print("Duplicate Gutenberg IDs removed:", duplicate_ids)
        print("Repeated author/title records removed:", duplicate_author_titles)
        print("Documents after preprocessing:", len(df))
    return df


import re

SUFFIX_RULES = [
    ("letters", re.compile(r"\b(correspondence|letters|diaries|memoirs|personal narratives|autobiograph\w*)\b", re.I)),
    ("nonfiction", re.compile(r"\b(history and criticism|criticism and interpretation|essays|lectures|addresses|speeches|sermons|biograph\w*|history|description and travel|voyages and travels|social life and customs|philosophy|ethics)\b", re.I)),
    ("drama", re.compile(r"\b(drama|plays|tragedies|comedies|operas|masques|dialogs|dialogues|monologues)\b", re.I)),
    ("poetry", re.compile(r"\b(poetry|poems|ballads|sonnets|verse|odes|epics|hymns|elegies|rhymes)\b", re.I)),
    ("fiction", re.compile(r"\b(fiction|stories|tales|novels|novellas|fables|folklore|legends|romances|bildungsromans|picaresque)\b", re.I)),
]

FULL_RULES = [
    ("letters", re.compile(r"\b(correspondence|letters|diaries|memoirs|personal narratives|autobiograph\w*)\b", re.I)),
    ("drama", re.compile(r"\b(drama|plays|tragedies|comedies|operas|masques|dialogs|dialogues|monologues)\b", re.I)),
    ("poetry", re.compile(r"\b(poetry|poems|ballads|sonnets|verse|odes|epics|hymns|elegies|rhymes)\b", re.I)),
    ("fiction", re.compile(r"\b(fiction|stories|tales|novels|novellas|fables|folklore|legends|romances|bildungsromans|picaresque)\b", re.I)),
    ("nonfiction", re.compile(r"\b(essays|lectures|addresses|speeches|sermons|criticism|treatises|pamphlets|aphorisms|maxims|philosophy|ethics|history|biograph\w*|description and travel|voyages and travels|social life and customs|civilization|politics and government|antiquities|science|natural history|evolution|psychology|social problems|education|economics)\b", re.I)),
]

EXCLUDE_RE = re.compile(r"\b(dictionaries|encyclopedias|catalogs|periodicals|bibliography|indexes|directories|gazetteers|almanacs)\b", re.I)

def classify_single_subject(subj_str):
    """Restituisce il macro-genere di un singolo subject LCSH (o None)."""
    s = str(subj_str).strip()
    if not s or EXCLUDE_RE.search(s):
        return None
    
    # 1. Controlla prima il suffisso finale dopo '--' (la vera forma del testo in LCSH)
    last_part = s.split("--")[-1].strip()
    for genre, pattern in SUFFIX_RULES:
        if pattern.search(last_part):
            return genre
            
    # 2. Se il suffisso non è indicativo, controlla l'intera stringa
    for genre, pattern in FULL_RULES:
        if pattern.search(s):
            return genre
            
    return None

def add_genre_labels(df):
    """Assegna la lista di macro-generi unici a ciascun documento."""
    df = df.copy()
    genres_col = []
    for subj_list in df["subjects_list"]:
        matched = set()
        if isinstance(subj_list, (list, set, tuple)):
            for s in subj_list:
                g = classify_single_subject(s)
                if g:
                    matched.add(g)
        genres_col.append(sorted(matched))
    df["genres"] = genres_col
    return df

# per ora è super fixed negli autori risultati
def assign_author_era(df):
    """Assegna un'era letteraria basata sull'anno di nascita estratto dai metadati."""
    df = df.copy()
    
    # Converte la colonna nativa di Gutenberg in numeri (gli errori/NaN vengono gestiti in automatico da "coerce")
    df['birth_year'] = pd.to_numeric(df['authoryearofbirth'], errors="coerce")
    
    # Stimiamo l'anno di massima attività (40 anni dopo la nascita)
    df['active_year'] = df['birth_year'] + 40
    
    bins = [1750, 1830, 1880, 1930, 2000]
    labels = [
        "Romantic (1750-1830)", 
        "Early Victorian (1830-1880)", 
        "Late Victorian/Edwardian (1880-1930)", 
        "Modernist (1930+)"
    ]
    
    df['era'] = pd.cut(df['active_year'], bins=bins, labels=labels)
    return df


import re, unicodedata
from difflib import SequenceMatcher

def work_key(title):
    t = str(title).split("\n")[0].lower()
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = t.split("\u2014")[0]                 # "Title — Complete"
    t = t.split(":")[0]                      # drop subtitle
    t = re.sub(r"\b(complete|volumes?|vol|parts?)\b.*$", "", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def add_work_id(df, thr=0.9):
    df = df.copy()
    df["work_key"] = df["title"].apply(work_key)
    reps, ids = {}, []
    for author, key in zip(df["author"], df["work_key"]):
        r = reps.setdefault(author, [])
        for k in r:
            if SequenceMatcher(None, key, k).ratio() >= thr:
                key = k
                break
        else:
            r.append(key)
        ids.append(f"{author}|{key}")
    df["work_id"] = ids
    return df

def one_per_work(df):
    """One document per work: the 'Complete' edition if present, else the most downloaded."""
    df = df.copy()
    df["is_complete"] = df["title"].str.contains("complete", case=False)
    df = df.sort_values(["is_complete", "downloads"], ascending=False)
    return df.drop_duplicates("work_id").drop(columns="is_complete")

def split_namesakes(df):
    """Authors with several different birth years become different authors: 'Name (year)'."""
    df = df.copy()
    df["authoryearofbirth"] = pd.to_numeric(df["authoryearofbirth"], errors="coerce")
    n_years = df.groupby("author")["authoryearofbirth"].transform("nunique")
    year = df["authoryearofbirth"].map(lambda y: "?" if pd.isna(y) else str(int(y)))
    df.loc[n_years > 1, "author"] = df["author"] + " (" + year + ")"
    return df