"""Find the best authors for each literary era based on selected macro-genres.

An author qualifies if they have at least --min-docs single-genre documents
in at least --min-genres out of the selected TARGET_GENRES.

Run:
    python 03_best_author_by_era.py --min-docs 3 --min-genres 2
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from common import (
    add_genre_labels,
    load_metadata,
    preprocess_metadata,
)

OUTPUT_DIR = Path("../data")

# IMPOSTA QUI L'INSIEME DEI GENERI DA CONSIDERARE
TARGET_GENRES = ["fiction", "drama", "nonfiction"]

ACTIVE_YEAR_OFFSET = 40
ERA_BINS = [-np.inf, 1500, 1660, 1750, 1830, 1880, 1930, np.inf]
ERA_LABELS = [
    "Medieval (<1500)",
    "Renaissance (1500-1660)",
    "Restoration & Augustan (1660-1750)",
    "Romantic (1750-1830)",
    "Early Victorian (1830-1880)",
    "Late Victorian/Edwardian (1880-1930)",
    "Modernist/Contemporary (1930+)",
]

WIDTH = 90
HEAVY = "=" * WIDTH
LIGHT = "-" * WIDTH


def assign_era_from_metadata(df):
    """Assign an era to every author using the SPGC birth year column."""
    df = df.copy()
    df["birth_year"] = pd.to_numeric(df["authoryearofbirth"], errors="coerce")
    df["active_year"] = df["birth_year"] + ACTIVE_YEAR_OFFSET
    df["era"] = pd.cut(df["active_year"], bins=ERA_BINS, labels=ERA_LABELS)
    return df


def build_genre_table(df, genres):
    """Documents per author and genre, keeping single-genre records only."""
    single = df[df["genres"].str.len().eq(1)].copy()
    single["genre"] = single["genres"].str[0]
    table = single.pivot_table(
        index="author", columns="genre", values="id",
        aggfunc="nunique", fill_value=0,
    )
    return table.reindex(columns=genres, fill_value=0)


def best_authors_per_era(df, genre_table, genres, min_docs, min_genres, top_n):
    author_info = (
        df.dropna(subset=["era"])
        .drop_duplicates("author")
        .set_index("author")[["era", "birth_year"]]
    )
    table = genre_table.join(author_info, how="inner")

    qualifying_mask = table[genres] >= min_docs
    table["qualifying_genres_count"] = qualifying_mask.sum(axis=1)
    table["tot"] = table[genres].sum(axis=1)

    qualified = table[table["qualifying_genres_count"] >= min_genres].copy()
    
    qualified = qualified.sort_values(
        ["era", "qualifying_genres_count", "tot"],
        ascending=[True, False, False],
    )
    ranked = qualified.groupby("era", observed=True).head(top_n).copy()
    ranked["rank"] = ranked.groupby("era", observed=True).cumcount() + 1
    
    return ranked, qualified


def print_report(ranked, qualified, genres, min_docs, min_genres, top_n):
    print("\n" + HEAVY)
    print("BEST AUTHORS PER LITERARY ERA (MACRO-GENRES)".center(WIDTH))
    print(HEAVY)
    print(f"Selected genres  : {', '.join(genres)}")
    print(f"Criterion        : >= {min_docs} docs in >= {min_genres} of the selected genres")
    print(f"Ranking          : total documents")
    print(f"Shown per era    : top {top_n}")

    # Rimuoviamo "rank" dalla lista delle colonne stampate
    cols = genres + ["tot", "birth_year"]
    
    for era in ERA_LABELS:
        n_q = int((qualified["era"] == era).sum())
        print("\n" + HEAVY)
        print(f" {era}  |  {n_q} qualifying author(s) | top {top_n}")
        print(HEAVY)
        
        sub = ranked[ranked["era"] == era].copy()
        if sub.empty:
            print("  (no qualifying authors)")
            continue
            
        # Anteponiamo il rank direttamente all'indice (il nome dell'autore)
        sub.index = sub["rank"].astype(str) + ". " + sub.index.astype(str)
        
        sub = sub[cols].copy()
        sub["birth_year"] = sub["birth_year"].astype(int)
        print(sub.to_string())

    print("\n" + HEAVY)
    print("SUMMARY".center(WIDTH))
    print(HEAVY)
    print(f"{'Era':<45}{'Qualifying':>15}{'Shown':>10}")
    print(LIGHT)
    for era in ERA_LABELS:
        n_q = int((qualified["era"] == era).sum())
        n_s = int((ranked["era"] == era).sum())
        print(f"{era:<45}{n_q:>15}{n_s:>10}")
    print(LIGHT)
    print(f"{'TOTAL':<45}{len(qualified):>15}{len(ranked):>10}")
    print(HEAVY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-docs", type=int, default=2,
                        help="Minimum documents required per genre.")
    parser.add_argument("--min-genres", type=int, default=3,
                        help="Minimum number of genres an author must satisfy.")
    parser.add_argument("--top-n", type=int, default=12,
                        help="Max authors kept per era.")
    args = parser.parse_args()

    df = add_genre_labels(preprocess_metadata(load_metadata()))
    df = assign_era_from_metadata(df)

    n_authors = df["author"].nunique()
    no_era = df.loc[df["era"].isna(), "author"].nunique()
    print(f"\nAuthors: {n_authors} | excluded (missing birth year): {no_era}")

    genre_table = build_genre_table(df, TARGET_GENRES)
    ranked, qualified = best_authors_per_era(
        df, genre_table, TARGET_GENRES, args.min_docs, args.min_genres, args.top_n
    )
    
    print_report(ranked, qualified, TARGET_GENRES, args.min_docs, args.min_genres, args.top_n)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "authors_best_by_era_macrogenres.csv"
    ranked.to_csv(out)
    print("\nSaved:", out)

    # Esporta la lista esatta dei singoli documenti validi per gli autori nella top-N
    single_docs = df[df["genres"].str.len().eq(1)].copy()
    single_docs["genre"] = single_docs["genres"].str[0]
    
    selected_authors = ranked.index.unique()
    docs_to_download = single_docs[
        single_docs["author"].isin(selected_authors) & 
        single_docs["genre"].isin(TARGET_GENRES)
    ][["id", "author", "title", "genre", "era", "birth_year"]].copy()
    
    docs_out = OUTPUT_DIR / "selected_documents_to_download.csv"
    docs_to_download.to_csv(docs_out, index=False)
    print(f"Saved {len(docs_to_download)} exact document records to: {docs_out}")


if __name__ == "__main__":
    main()