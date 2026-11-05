"""Generate the candidate-author list and candidate plots.

Run:
    python 01_candidates.py
    python 01_candidates.py --no-plots
"""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd

from common import (
    GENRE_COLUMNS,
    add_genre_labels,
    load_metadata,
    preprocess_metadata,
    assign_author_era,
)

OUTPUT_DIR = Path("../data")
PLOTS_DIR = Path("../plots")
MIN_DOCS_PER_GENRE = 2
MIN_GENRES = 2


def build_single_genre_table(df):
    """Count documents per author and genre, retaining single-genre records."""
    single = df[df["genres"].str.len().eq(1)].copy()
    single["genre"] = single["genres"].str[0]
    table = single.pivot_table(
        index="author", columns="genre", values="id",
        aggfunc="nunique", fill_value=0,
    )
    table = table.reindex(columns=GENRE_COLUMNS, fill_value=0)
    return single, table


def select_candidate_authors(
    genre_table,
    min_docs_per_genre=MIN_DOCS_PER_GENRE,
    min_genres=MIN_GENRES,
):
    qualifying = genre_table.ge(min_docs_per_genre).sum(axis=1)
    selected = genre_table.loc[qualifying.ge(min_genres)].copy()
    selected["total_documents"] = genre_table.sum(axis=1).loc[selected.index]
    selected["_qualifying_genres"] = qualifying.loc[selected.index]
    selected = selected.sort_values(
        ["_qualifying_genres", "total_documents"], ascending=False
    )
    return selected.drop(columns="_qualifying_genres")


def plot_candidate_heatmap(candidates, output_dir=PLOTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    values = candidates[GENRE_COLUMNS]
    if values.empty:
        print("No candidates: heatmap skipped.")
        return
    fig, ax = plt.subplots(figsize=(9, max(6, 0.38 * len(values))))
    image = ax.imshow(values.values, aspect="auto")
    ax.set_xticks(range(len(GENRE_COLUMNS)))
    ax.set_xticklabels(GENRE_COLUMNS)
    ax.set_yticks(range(len(values.index)))
    ax.set_yticklabels(values.index)
    ax.set_title("Candidate authors: document counts by genre")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Author")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            ax.text(col, row, str(values.iloc[row, col]),
                    ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Number of documents")
    fig.tight_layout()
    fig.savefig(output_dir / "candidate_genre_heatmap.png", dpi=200)
    plt.close(fig)


def plot_candidate_stacked_bars(candidates, output_dir=PLOTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    values = candidates[GENRE_COLUMNS]
    if values.empty:
        print("No candidates: stacked chart skipped.")
        return
    fig, ax = plt.subplots(figsize=(10, max(6, 0.38 * len(values))))
    values.plot(kind="barh", stacked=True, ax=ax, width=0.8)
    ax.set_title("Candidate authors: documents by genre")
    ax.set_xlabel("Number of documents")
    ax.set_ylabel("Author")
    ax.invert_yaxis()
    ax.legend(title="Genre", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "candidate_genre_stacked_bars.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true",
                        help="Do not generate candidate plots.")
    parser.add_argument("--min-docs", type=int, default=MIN_DOCS_PER_GENRE,
                        help="Minimum documents required in each qualifying genre.")
    parser.add_argument("--min-genres", type=int, default=MIN_GENRES,
                        help="Minimum number of qualifying genres.")
    args = parser.parse_args()

    raw = load_metadata()
    df = add_genre_labels(preprocess_metadata(raw))
    
    # 1. Assegna l'era a tutto il dataset ripulito
    df = assign_author_era(df)
    
    single, genre_table = build_single_genre_table(df)
    candidates = select_candidate_authors(
        genre_table, args.min_docs, args.min_genres
    )

    # 2. Mappa l'era sui candidati selezionati
    era_map = df.drop_duplicates('author').set_index('author')['era']
    candidates['era'] = era_map

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "metadata_preprocessed.csv", index=False)
    candidates.to_csv(OUTPUT_DIR / "authors_candidates.csv")

    print("\nCANDIDATE SELECTION")
    print("-" * 50)
    print(f"Criteria: >= {args.min_docs} documents in >= {args.min_genres} genres")
    print("Candidate authors:", len(candidates))
    # Stampa direttamente il DataFrame completo con generi, totale ed era
    print(candidates.to_string()) 
    print("\nSaved:")
    print("-", OUTPUT_DIR / "metadata_preprocessed.csv")
    print("-", OUTPUT_DIR / "authors_candidates.csv")

    if not args.no_plots:
        plot_candidate_heatmap(candidates)
        plot_candidate_stacked_bars(candidates)
        print("Candidate plots saved in:", PLOTS_DIR)


if __name__ == "__main__":
    main()
