"""Estrae esattamente i 335 documenti dei 12 autori Late Victorian/Edwardian per fiction, drama e nonfiction."""

from pathlib import Path
import pandas as pd

from common import (
    add_genre_labels,
    load_metadata,
    preprocess_metadata,
)

OUTPUT_CSV = Path("../data/late_victorian_12_authors_docs.csv")

TARGET_AUTHORS = [
    "London, Jack",
    "Galsworthy, John",
    "Shaw, Bernard",
    "Bangs, John Kendrick",
    "Bennett, Arnold",
    "Jerome, Jerome K. (Jerome Klapka)",
    "Maugham, W. Somerset (William Somerset)",
    "Strindberg, August",
    "Yeats, W. B. (William Butler)",
    "Wilde, Oscar",
    "Tagore, Rabindranath",
    "Milne, A. A. (Alan Alexander)",
]

TARGET_GENRES = ["fiction", "drama", "nonfiction"]


def main():
    # 1. Stessa identica pipeline di 03_best_author_by_era.py
    df = add_genre_labels(preprocess_metadata(load_metadata(), verbose=False))

    # 2. Mantiene solo i documenti single-genre esattamente come in build_genre_table()
    single = df[df["genres"].str.len().eq(1)].copy()
    single["genre"] = single["genres"].str[0]

    # 3. Filtra esclusivamente i 12 autori e i 3 generi richiesti
    subset = single[
        single["author"].isin(TARGET_AUTHORS)
        & single["genre"].isin(TARGET_GENRES)
    ].copy()

    # Ordina gli autori esattamente secondo il ranking 1..12 della tua tabella
    author_order = {name: i for i, name in enumerate(TARGET_AUTHORS, start=1)}
    subset["author_rank"] = subset["author"].map(author_order)
    subset["clean_id"] = subset["id"].astype(str).str.replace("PG", "", regex=False)
    subset["gutenberg_url"] = "https://www.gutenberg.org/ebooks/" + subset["clean_id"]

    subset = subset.sort_values(
        ["author_rank", "genre", "downloads"],
        ascending=[True, True, False],
    )

    # 4. Tabella di controllo a terminale per verificare che i conti tornino al 100%
    check_table = (
        subset.pivot_table(
            index=["author_rank", "author"],
            columns="genre",
            values="id",
            aggfunc="nunique",
            fill_value=0,
        )
        .reindex(columns=TARGET_GENRES, fill_value=0)
    )
    check_table["tot"] = check_table.sum(axis=1)

    print("\nVERIFICA CONTEGGI PER AUTORE:")
    print("=" * 80)
    print(check_table.to_string())
    print("-" * 80)
    print(f"TOTALE DOCUMENTI ESTRATTI: {len(subset)} (Attesi: 335)")
    print("=" * 80)

    # 5. Esporta il CSV pulito con tutti i dettagli
    cols = [
        "author_rank",
        "author",
        "genre",
        "id",
        "clean_id",
        "title",
        "downloads",
        "subjects_list",
        "gutenberg_url",
    ]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    subset[cols].to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nLista salvata in: {OUTPUT_CSV}")



if __name__ == "__main__":
    main()