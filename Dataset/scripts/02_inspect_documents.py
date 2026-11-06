"""Inspect documents belonging to authors in authors_candidates.csv.

Run examples:
    python 02_inspect_documents.py --list-authors
    python 02_inspect_documents.py --author "Yeats"
    python 02_inspect_documents.py --all
    python 02_inspect_documents.py --author "Wilde" --title "Dorian Gray"
    python 02_inspect_documents.py --id 174
"""

from pathlib import Path
import argparse
import re

import pandas as pd

from common import GENRE_COLUMNS, normalize_title, parse_metadata

OUTPUT_DIR = Path("../data")
METADATA_FILE = OUTPUT_DIR / "metadata_preprocessed.csv"
CANDIDATES_FILE = OUTPUT_DIR / "authors_best_by_era_macrogenres.csv"


def load_candidate_data():
    """Load the outputs of 01_candidates.py; do not recalculate candidates."""
    missing = [p for p in (METADATA_FILE, CANDIDATES_FILE) if not p.exists()]
    if missing:
        paths = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Required file(s) not found: {paths}. Run 01_candidates.py first."
        )

    df = pd.read_csv(METADATA_FILE)
    candidates = pd.read_csv(CANDIDATES_FILE, index_col=0)

    # CSV stores Python list representations as strings.
    for column in ("genres", "subjects_list"):
        if column in df.columns:
            df[column] = df[column].apply(parse_metadata)
    df["normalized_title"] = df["title"].apply(normalize_title)
    return df, candidates


def candidate_author_names(candidates):
    return candidates.index.astype(str).tolist()


def filter_candidate_documents(df, candidates):
    names = candidate_author_names(candidates)
    # Keep the same single-genre document population used to select candidates.
    return df[
        df["author"].isin(names) & df["genres"].apply(lambda x: len(x) == 1)
    ].copy()


def print_author_documents(documents, author=None):
    if author is not None:
        print("\n" + "=" * 90)
        print(author)
        print("=" * 90)

    if documents.empty:
        print("No matching documents found.")
        return

    # Crea una colonna temporanea con la stringa del genere per evitare il conflitto con le liste
    documents = documents.copy()
    documents["genre_str"] = documents["genres"].apply(
        lambda x: x[0] if isinstance(x, list) and len(x) > 0 else str(x)
    )

    documents = documents.sort_values(
        ["author", "genre_str", "downloads"], ascending=[True, True, False]
    )
    
    for (name, genre), group in documents.groupby(
        ["author", "genre_str"], sort=True
    ):
        print(f"\n{name} — {genre.upper()} ({len(group)} documents)")
        print("-" * 90)
        for _, row in group.iterrows():
            clean_id = str(row['id']).replace('PG', '')
            print(
                f"ID: {clean_id} | Downloads: {int(row['downloads'])}\n"
                f"Title: {row['title']}\n"
                f"Subjects: {row['subjects_list']}\n"
                f"Gutenberg: https://www.gutenberg.org/ebooks/{clean_id}\n"
            )

def export_documents_csv(documents, output_path):
    """Export matching documents to a CSV file."""

    if documents.empty:
        print("No matching documents to export.")
        return

    export_df = documents.copy()

    # Convert the genre list into a string
    export_df["genre"] = export_df["genres"].apply(
        lambda x: x[0] if isinstance(x, list) and len(x) > 0 else str(x)
    )

    # Clean Gutenberg IDs
    export_df["id"] = (
        export_df["id"].astype(str).str.replace("PG", "", regex=False)
    )

    # Build Gutenberg URLs
    export_df["gutenberg_url"] = (
        "https://www.gutenberg.org/ebooks/" + export_df["id"]
    )

    # Convert subjects list into a readable string
    export_df["subjects"] = export_df["subjects_list"].apply(
        lambda x: "; ".join(map(str, x)) if isinstance(x, list) else str(x)
    )

    # Select and order relevant columns
    columns = [
        "id",
        "title",
        "author",
        "genre",
        "downloads",
        "subjects",
        "gutenberg_url",
    ]

    export_df = export_df[columns]

    export_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nExported {len(export_df)} documents to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-authors", action="store_true",
                       help="List candidate authors.")
    group.add_argument("--all", action="store_true",
                       help="Print documents for all candidate authors.")
    group.add_argument("--author", help="Candidate author name or substring.")
    group.add_argument("--id", dest="gutenberg_id",
                       help="Find a candidate document by Gutenberg ID.")
    parser.add_argument("--title", help="Filter by title (substring by default).")
    parser.add_argument("--exact-title", action="store_true",
                        help="Match the normalized title exactly.")
    parser.add_argument(
        "--export-csv",
        nargs="?",
        const="../data/documents_export.csv",
        help="Export matching documents to CSV."
    )
    args = parser.parse_args()

    df, candidates = load_candidate_data()
    docs = filter_candidate_documents(df, candidates)

    if args.list_authors:
        print("\n".join(candidate_author_names(candidates)))
        return

    if args.all:
        if args.export_csv:
            export_documents_csv(docs, args.export_csv)
        else:
            print_author_documents(docs)
        return

    if args.author:
        matching = [
            name for name in candidate_author_names(candidates)
            if args.author.casefold() in name.casefold()
        ]
        if not matching:
            print("No candidate author matches:", args.author)
            return
        docs = docs[docs["author"].isin(matching)]

    if args.gutenberg_id is not None:
        docs = docs[docs["id"].astype(str).eq(str(args.gutenberg_id))]

    if args.title:
        if args.exact_title:
            target = normalize_title(args.title)
            docs = docs[docs["normalized_title"].eq(target)]
        else:
            docs = docs[docs["title"].str.contains(
                re.escape(args.title), case=False, na=False
            )]

    if args.export_csv:
        export_documents_csv(docs, args.export_csv)
    else:
        print_author_documents(docs)


if __name__ == "__main__":
    main()
