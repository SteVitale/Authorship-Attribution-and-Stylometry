"""Compare every one-genre Test/Validation assignment using split-wise quotas.

The three remaining genres form the Training pool. Authors must meet the
minimums for Test, Validation, and the combined Training pool. Each split gets
its own quota: the minimum number of available documents per selected author.

Run from this directory:
    python 10_optimize_genre_split.py
    python 10_optimize_genre_split.py --min-test 3 --min-val 2 --min-train 2
"""

import argparse
from itertools import permutations
from pathlib import Path
import re
import time

import pandas as pd
import requests

from common import (
    GENRE_COLUMNS,
    add_genre_labels,
    add_work_id,
    load_metadata,
    one_per_work,
    preprocess_metadata,
    split_namesakes,
)


def build_clean_documents(metadata_path):
    """Load cleaned single-genre documents, deduplicated to one record per work."""
    df = split_namesakes(load_metadata(local_path=str(metadata_path)))
    df = add_genre_labels(preprocess_metadata(df, verbose=False))
    df = df[df["genres"].str.len().eq(1)].copy()
    df["genre"] = df["genres"].str[0]
    df = df[df["genre"].isin(GENRE_COLUMNS)].copy()
    df = one_per_work(add_work_id(df))
    df["gutenberg_id"] = (
        df["id"].astype(str).str.replace(r"^PG", "", regex=True)
        .str.replace(r"\.0$", "", regex=True)
    )
    return df


def build_author_genre_counts(documents):
    """Count eligible books by author and single macro-genre."""
    return (
        documents.groupby(["author", "genre"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=GENRE_COLUMNS, fill_value=0)
        .astype(int)
    )


def evaluate_assignments(counts, min_test, min_val, min_train):
    """Evaluate all ordered Test/Validation genre pairs."""
    rows = []
    for test_genre, val_genre in permutations(GENRE_COLUMNS, 2):
        train_genres = [
            genre for genre in GENRE_COLUMNS
            if genre not in {test_genre, val_genre}
        ]
        qualified = counts[
            (counts[test_genre] >= min_test)
            & (counts[val_genre] >= min_val)
            # & (counts[train_genres] >= min_train).all(axis=1)
            & (counts[train_genres].sum(axis=1) >= min_train)
        ]

        if qualified.empty:
            quota_test = quota_val = quota_train = 0
        else:
            quota_test = int(qualified[test_genre].min())
            quota_val = int(qualified[val_genre].min())
            quota_train = int(qualified[train_genres].sum(axis=1).min())

        authors = len(qualified)
        test_docs = authors * quota_test
        val_docs = authors * quota_val
        train_docs = authors * quota_train
        rows.append(
            {
                "test": test_genre,
                "validation": val_genre,
                "training": ", ".join(train_genres),
                "authors": authors,
                "quota_test/author": quota_test,
                "quota_val/author": quota_val,
                "quota_train/author": quota_train,
                "train_docs": train_docs,
                "val_docs": val_docs,
                "test_docs": test_docs,
                "total_docs": train_docs + val_docs + test_docs,
            }
        )

    return pd.DataFrame(rows).sort_values(
        [
            "total_docs",
            "train_docs",
            "quota_test/author",
            "quota_val/author",
            "quota_train/author",
            "authors",
            "test",
            "validation",
        ],
        ascending=[False, False, False, False, False, False, True, True],
        ignore_index=True,
    )


def select_split_documents(documents, counts, best, min_test, min_val, min_train):
    """Select exactly each qualified author's split-specific quota."""
    test_genre = best["test"]
    val_genre = best["validation"]
    train_genres = [
        genre for genre in GENRE_COLUMNS if genre not in {test_genre, val_genre}
    ]
    qualified = counts[
        (counts[test_genre] >= min_test)
        & (counts[val_genre] >= min_val)
        & (counts[train_genres].sum(axis=1) >= min_train)
    ]
    quotas = {
        "test": int(best["quota_test/author"]),
        "validation": int(best["quota_val/author"]),
        "train": int(best["quota_train/author"]),
    }

    selected = []
    for author in qualified.index:
        author_docs = documents[documents["author"].eq(author)]
        for split, genres in (
            ("test", [test_genre]),
            ("validation", [val_genre]),
            ("train", train_genres),
        ):
            candidates = author_docs[author_docs["genre"].isin(genres)].copy()
            candidates = candidates.sort_values(
                ["downloads", "gutenberg_id"],
                ascending=[False, True],
                kind="stable",
            )
            chosen = candidates.head(quotas[split]).copy()
            if len(chosen) != quotas[split]:
                raise RuntimeError(
                    f"{author!r} has only {len(chosen)} documents for {split}; "
                    f"expected {quotas[split]}."
                )
            chosen["split"] = split
            selected.append(chosen)

    if not selected:
        return pd.DataFrame(columns=[*documents.columns, "split"])

    result = pd.concat(selected, ignore_index=True)
    observed = result.groupby(["split", "author"]).size()
    for split, quota in quotas.items():
        if not observed.xs(split, level="split").eq(quota).all():
            raise RuntimeError(f"Selected {split} documents do not meet the quota.")
    return result


def get_candidate_urls(doc_id):
    """Build text-file URLs on the official Project Gutenberg pglaf mirrors."""
    num_str = str(doc_id).upper().removeprefix("PG").strip()
    if not num_str.isdigit():
        raise ValueError(f"Invalid Gutenberg ID: {doc_id!r}")
    tree_path = (
        "/".join(list(num_str[:-1])) + f"/{num_str}"
        if len(num_str) > 1
        else f"0/{num_str}"
    )
    return [
        f"https://{host}/{tree_path}/{num_str}{suffix}.txt"
        for host in ("aleph.pglaf.org", "gutenberg.pglaf.org")
        for suffix in ("-0", "-8", "")
    ]


def safe_author_directory(author):
    """Make author names safe as directory names on common operating systems."""
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def download_book(session, doc_id, destination):
    """Try both official mirrors and return (success, URL, error)."""
    errors = []
    for url in get_candidate_urls(doc_id):
        try:
            response = session.get(url, timeout=20)
            if response.status_code != 200:
                errors.append(f"{url}: HTTP {response.status_code}")
                continue
            content_type = response.headers.get("Content-Type", "").lower()
            if (
                "text/html" in content_type
                or response.text.lstrip().lower().startswith(("<!doctype", "<html"))
            ):
                errors.append(f"{url}: received HTML instead of plain text")
                continue
            if len(response.content) < 500:
                errors.append(f"{url}: response is shorter than 500 bytes")
                continue

            encoding = "latin-1" if "-8.txt" in url else "utf-8"
            destination.write_text(
                response.content.decode(encoding, errors="replace"),
                encoding="utf-8",
            )
            return True, url, ""
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
    return False, "", "; ".join(errors)


def download_selected_documents(selected, output_dir):
    """Download selected books and save a manifest of successes and failures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "AuthorshipDatasetResearch/1.0 (Project Gutenberg text downloader)"}
    )
    manifest_rows = []

    for row in selected.itertuples(index=False):
        book_id = str(row.gutenberg_id)
        destination = (
            output_dir
            / str(row.split)
            / safe_author_directory(row.author)
            / f"{book_id}.txt"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists() and destination.stat().st_size >= 500:
            status, source_url, error = "present", "", ""
        else:
            success, source_url, error = download_book(
                session, book_id, destination
            )
            status = "downloaded" if success else "failed"
            if not success:
                print(f"[FAILED] {row.split} / {row.author} / {book_id}: {error}")
            time.sleep(0.15)

        manifest_rows.append(
            {
                "split": row.split,
                "author": row.author,
                "genre": row.genre,
                "gutenberg_id": book_id,
                "title": row.title,
                "local_path": str(destination.resolve())
                if status != "failed"
                else "",
                "source_url": source_url,
                "status": status,
                "error": error,
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = output_dir / "dataset_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    counts = manifest["status"].value_counts().to_dict()
    print(f"\nManifest: {manifest_path.resolve()}")
    print(
        f"Download summary: {counts.get('downloaded', 0)} downloaded, "
        f"{counts.get('present', 0)} already present, "
        f"{counts.get('failed', 0)} failed."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_metadata = Path(__file__).resolve().parents[1] / "data" / "SPGC-metadata-raw.csv"
    parser.add_argument(
        "--metadata",
        type=Path,
        default=default_metadata,
        help="SPGC metadata CSV (default: dataset/data/SPGC-metadata-raw.csv).",
    )
    parser.add_argument(
        "--min-test",
        type=int,
        default=1,
        help="Minimum documents per author in the selected Test genre (default: 1).",
    )
    parser.add_argument(
        "--min-val",
        type=int,
        default=1,
        help="Minimum documents per author in the selected Validation genre (default: 1).",
    )
    parser.add_argument(
        "--min-train",
        type=int,
        default=1,
        help="Minimum combined documents per author in the 3 Training genres (default: 1).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the books in the top-ranked configuration and write its manifest.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "dataset_splits",
        help="Root output directory for split folders and dataset_manifest.csv.",
    )
    args = parser.parse_args()

    if min(args.min_test, args.min_val, args.min_train) < 1:
        parser.error("all minimum thresholds must be at least 1")

    documents = build_clean_documents(args.metadata)
    counts = build_author_genre_counts(documents)
    results = evaluate_assignments(
        counts,
        min_test=args.min_test,
        min_val=args.min_val,
        min_train=args.min_train,
    )

    print(f"\nAuthors with at least one classified work: {len(counts)}")
    print(
        "Qualification: --min-test in Test, --min-val in Validation, "
        "--min-train in the combined Training pool."
    )
    print(
        "Each split is balanced independently to its minimum per-author quota; "
        "Training draws from the combined pool of its 3 genres."
    )
    print("\nAssignments ranked by total balanced documents:")
    print(results.to_string(index=False))

    if not results.empty and results.iloc[0]["total_docs"] > 0:
        best = results.iloc[0]
        print(
            f"\nBest: Test={best['test']} "
            f"({best['quota_test/author']}/author), "
            f"Validation={best['validation']} ({best['quota_val/author']}/author), "
            f"Training={best['training']} ({best['quota_train/author']}/author) | "
            f"{best['authors']} authors, {best['total_docs']} documents total."
        )
    else:
        print("\nNo assignment has authors meeting all the selected thresholds.")
        return

    if args.download:
        selected = select_split_documents(
            documents,
            counts,
            best,
            min_test=args.min_test,
            min_val=args.min_val,
            min_train=args.min_train,
        )
        print(
            f"\nSelected {len(selected)} books for {selected['author'].nunique()} "
            f"authors (test={best['test']}, validation={best['validation']}, "
            f"training={best['training']})."
        )
        download_selected_documents(selected, args.output_dir)


if __name__ == "__main__":
    main()
