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
        df["lang"].apply(lambda languages: languages == ["en"])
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


def add_genre_labels(df):
    result = df.copy()
    result["genres"] = result["subjects_list"].apply(classify_document)
    return result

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
