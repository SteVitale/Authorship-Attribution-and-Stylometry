"""Descriptive statistics for the original and preprocessed SPGC metadata.

Run:
    python 03_dataset_stats.py
"""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd

from common import load_metadata, parse_metadata, preprocess_metadata

OUTPUT_DIR = Path("../data")
PLOTS_DIR = Path("../plots")


def language_statistics(raw):
    languages = raw["language"].apply(parse_metadata).explode().dropna()
    return languages.value_counts().rename_axis("language").reset_index(name="records")


def subject_statistics(df, top_n=25):
    subjects = df["subjects_list"].explode().dropna()
    return subjects.value_counts().head(top_n).rename_axis(
        "subject"
    ).reset_index(name="documents")


def plot_bar(series, title, xlabel, path, figsize=(10, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    series.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=20,
                        help="Number of top authors/subjects to display.")
    args = parser.parse_args()

    raw = load_metadata()
    processed = preprocess_metadata(raw)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDATASET SIZE")
    print("-" * 50)
    print("Raw metadata records:", len(raw))
    print("After project preprocessing:", len(processed))
    print("Unique authors after preprocessing:", processed["author"].nunique())
    print("Unique Gutenberg IDs after preprocessing:", processed["id"].nunique())

    language_counts = language_statistics(raw)
    author_counts = processed.groupby("author")["id"].nunique().sort_values(
        ascending=False
    )
    top_subjects = subject_statistics(processed, args.top)

    print("\nRECORDS BY LANGUAGE (raw metadata)")
    print(language_counts.to_string(index=False))
    print(f"\nTOP {args.top} AUTHORS (preprocessed metadata)")
    print(author_counts.head(args.top).to_string())
    print(f"\nTOP {args.top} SUBJECTS (preprocessed metadata)")
    print(top_subjects.to_string(index=False))

    #language_counts.to_csv(OUTPUT_DIR / "language_statistics.csv", index=False)
    #top_subjects.to_csv(OUTPUT_DIR / "top_subjects.csv", index=False)
    #author_counts.rename("documents").to_csv(OUTPUT_DIR / "author_document_counts.csv")

    plot_bar(
        author_counts.head(args.top),
        f"Top {args.top} authors by document count",
        "Documents",
        PLOTS_DIR / "top_authors.png",
    )
    plot_bar(
        top_subjects.set_index("subject")["documents"],
        f"Top {args.top} subjects",
        "Documents",
        PLOTS_DIR / "top_subjects.png",
    )
    plot_bar(
        language_counts.set_index("language")["records"].head(args.top),
        "Records by language",
        "Records",
        PLOTS_DIR / "languages.png",
    )

    print("\nStatistics CSVs saved in:", OUTPUT_DIR)
    print("Statistics plots saved in:", PLOTS_DIR)


if __name__ == "__main__":
    main()
