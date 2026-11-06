import ast
import os

import pandas as pd

META_PATH = "../Dataset/data/metadata_preprocessed.csv"
OUT_PATH = "data/selected_books.csv"          # letto da get_selected_books.py

# 9 autori (3 per periodo), scritti ESATTAMENTE come nella colonna author
AUTHORS = {
    "Edgeworth, Maria":         "romantic",
    "Irving, Washington":       "romantic",
    "Trollope, Frances Milton": "romantic",
    "Howells, William Dean":    "early_victorian",
    "Hawthorne, Nathaniel":     "early_victorian",
    "Dickens, Charles":         "early_victorian",
    "London, Jack":             "late_victorian",
    "Galsworthy, John":         "late_victorian",
    "Shaw, Bernard":            "late_victorian",
}

GENRES_TO_KEEP = ["fiction", "drama", "nonfiction"]

# True  = solo libri con UNA sola etichetta di genere (consigliato per il test
#         cross-genere: nessun libro "a cavallo" tra due generi).
# False = tieni anche i libri con più etichette, purché tutte in GENRES_TO_KEEP
#         (la colonna genre diventa es. "fiction+nonfiction").
SINGLE_GENRE_ONLY = True

MIN_BOOKS = 3        # sotto questa soglia, per autore e genere, stampa un avviso


def parse_list(value):
    """'['fiction']' -> ['fiction']; accetta anche liste vere e valori mancanti."""
    if isinstance(value, (list, set, tuple)):
        return list(value)
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return list(parsed) if isinstance(parsed, (list, set, tuple)) else []


def pick_genre(genres):
    """Restituisce l'etichetta di genere del libro, oppure None se va escluso."""
    if not genres or not set(genres) <= set(GENRES_TO_KEEP):
        return None
    if SINGLE_GENRE_ONLY and len(genres) != 1:
        return None
    return "+".join(sorted(genres))


meta = pd.read_csv(META_PATH)

# nel CSV 'genres' e 'language' sono stringhe che rappresentano liste
meta["genres_list"] = meta["genres"].apply(parse_list)
meta["is_en"] = meta["language"].apply(lambda s: parse_list(s) == ["en"])
meta["genre"] = meta["genres_list"].apply(pick_genre)
meta["period"] = meta["author"].map(AUTHORS)

# --- selezione ---------------------------------------------------------------
sel = meta[
    meta["author"].isin(AUTHORS)
    & (meta["type"] == "Text")
    & meta["is_en"]
    & meta["genre"].notna()
]
sel = sel.drop_duplicates(subset=["author", "title"])      # deduplica PRIMA di scaricare
sel = sel.sort_values(["period", "author", "genre", "title"])

# --- controlli ---------------------------------------------------------------
missing = [a for a in AUTHORS if a not in sel["author"].values]
for a in missing:
    print(f"ATTENZIONE: nessun libro per '{a}'")

table = pd.crosstab(sel["author"], sel["genre"]).reindex(list(AUTHORS))
print(len(sel), "libri")
print(table.to_string())
for author, row in table.iterrows():
    for genre, n in row.items():
        if n < MIN_BOOKS:
            print(f"ATTENZIONE: {author} ha solo {n} libri in '{genre}' (< {MIN_BOOKS})")

cols = ["id", "title", "author", "authoryearofbirth", "authoryearofdeath",
        "period", "genre", "downloads"]
os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
sel[cols].to_csv(OUT_PATH, index=False)
print("Salvato in", OUT_PATH)