"""Compare every one-genre Test/Validation assignment using split-wise quotas.

The three remaining genres form the Training pool. Authors must meet the
minimums for Test, Validation, and the combined Training pool. Each split gets
its own quota: the minimum number of available documents per selected author.

Run from this directory:
    python 10_optimize_genre_split.py
    python 10_optimize_genre_split.py --min-test 3 --min-val 2 --min-train 2
    python 10_optimize_genre_split.py --chunk-words 1000
    python 10_optimize_genre_split.py --chunk-words 1000 --max-authors 20
    python 10_optimize_genre_split.py --chunk-words 1000 \\
        --min-authors 10 --max-authors 20
    python 10_optimize_genre_split.py --chunk-words 1000 --max-authors 20 \\
        --author-source catalog
    python 10_optimize_genre_split.py --chunk-words 1000 \\
        --min-test-chunks 100 --min-val-chunks 30 --min-train-chunks 90

Chunk-aware mode measures candidate Gutenberg texts for authors from a selected
cohort source, caches them, and ranks assignments by balanced Training chunks,
then combined Test and Validation chunks. Use --max-authors to cap the cohort.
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
    clean_gutenberg_text,
    count_word_chunks,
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


def evaluate_chunk_assignments(
    documents,
    chunk_counts,
    authors,
    min_test,
    min_val,
    min_train,
    min_test_chunks,
    min_val_chunks,
    min_train_chunks,
    max_authors=None,
    min_authors=1,
):
    """Rank assignments by the balanced chunks retained in each split."""
    data = documents[
        documents["author"].isin(authors)
        & documents["gutenberg_id"].astype(str).isin(chunk_counts)
    ].copy()
    data["chunk_count"] = data["gutenberg_id"].astype(str).map(chunk_counts).astype(int)
    doc_counts = build_author_genre_counts(data)
    chunk_table = (
        data.groupby(["author", "genre"])["chunk_count"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=authors, columns=GENRE_COLUMNS, fill_value=0)
        .astype(int)
    )

    rows = []
    for test_genre, val_genre in permutations(GENRE_COLUMNS, 2):
        train_genres = [
            genre for genre in GENRE_COLUMNS
            if genre not in {test_genre, val_genre}
        ]
        qualified_index = doc_counts[
            (doc_counts[test_genre] >= min_test)
            & (doc_counts[val_genre] >= min_val)
            & (doc_counts[train_genres].sum(axis=1) >= min_train)
            & (chunk_table[test_genre] >= max(1, min_test_chunks))
            & (chunk_table[val_genre] >= max(1, min_val_chunks))
            & (
                chunk_table[train_genres].sum(axis=1)
                >= max(1, min_train_chunks)
            )
        ].index

        if max_authors is None:
            cohorts = (
                [qualified_index]
                if len(qualified_index) == len(authors)
                and len(qualified_index) >= min_authors
                else []
            )
        else:
            author_ranking = pd.DataFrame(index=qualified_index)
            author_ranking["train"] = chunk_table.loc[
                qualified_index, train_genres
            ].sum(axis=1)
            author_ranking["test"] = chunk_table.loc[qualified_index, test_genre]
            author_ranking["validation"] = chunk_table.loc[
                qualified_index, val_genre
            ]
            author_ranking["test_val"] = (
                author_ranking["test"] + author_ranking["validation"]
            )
            author_ranking = author_ranking.sort_values(
                ["train", "test_val", "test", "validation"],
                ascending=[False, False, False, False],
                kind="stable",
            )
            cohorts = [
                author_ranking.head(size).index
                for size in range(
                    min_authors, min(max_authors, len(author_ranking)) + 1
                )
            ]

        candidates = []
        for qualified in cohorts:
            test_quota = int(chunk_table.loc[qualified, test_genre].min())
            val_quota = int(chunk_table.loc[qualified, val_genre].min())
            train_quota = int(
                chunk_table.loc[qualified, train_genres].sum(axis=1).min()
            )
            if min(test_quota, val_quota, train_quota) < 1:
                continue
            author_count = len(qualified)
            candidates.append(
                {
                    "authors": author_count,
                    "_selected_authors": list(qualified),
                    "test_chunks/author": test_quota,
                    "validation_chunks/author": val_quota,
                    "train_chunks/author": train_quota,
                    "test_chunks": author_count * test_quota,
                    "validation_chunks": author_count * val_quota,
                    "test_val_chunks": author_count * (test_quota + val_quota),
                    "train_chunks": author_count * train_quota,
                }
            )

        candidate = max(
            candidates,
            key=lambda item: (
                item["train_chunks"],
                item["test_chunks"] + item["validation_chunks"],
                item["authors"],
                item["test_chunks"],
                item["validation_chunks"],
            ),
            default=None,
        )
        if candidate is None:
            candidate = {
                "authors": 0,
                "_selected_authors": [],
                "test_chunks/author": 0,
                "validation_chunks/author": 0,
                "train_chunks/author": 0,
                "test_chunks": 0,
                "validation_chunks": 0,
                "test_val_chunks": 0,
                "train_chunks": 0,
            }
        author_count = candidate["authors"]
        test_quota = candidate["test_chunks/author"]
        val_quota = candidate["validation_chunks/author"]
        train_quota = candidate["train_chunks/author"]
        rows.append(
            {
                "test": test_genre,
                "validation": val_genre,
                "training": ", ".join(train_genres),
                "authors": author_count,
                "cohort_available": author_count > 0,
                "_selected_authors": candidate["_selected_authors"],
                "test_chunks/author": test_quota,
                "validation_chunks/author": val_quota,
                "train_chunks/author": train_quota,
                "minimum_test_chunks": min_test_chunks,
                "minimum_validation_chunks": min_val_chunks,
                "minimum_train_chunks": min_train_chunks,
                "test_chunks": candidate["test_chunks"],
                "validation_chunks": candidate["validation_chunks"],
                "test_val_chunks": candidate["test_val_chunks"],
                "train_chunks": candidate["train_chunks"],
                "total_balanced_chunks": author_count
                * (test_quota + val_quota + train_quota),
            }
        )

    return pd.DataFrame(rows).sort_values(
        [
            "train_chunks",
            "test_val_chunks",
            "test_chunks",
            "validation_chunks",
            "authors",
            "test",
            "validation",
        ],
        ascending=[False, False, False, False, False, True, True],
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


def measure_candidate_chunk_counts(
    documents,
    authors,
    source_paths,
    cache_dir,
    chunk_words,
):
    """Measure all eligible works for a fixed author cohort; cache downloaded text."""
    authors = set(authors)
    candidates = documents[documents["author"].isin(authors)]
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "AuthorshipDatasetResearch/1.0 (Project Gutenberg text downloader)"}
    )

    measured = {}
    rows = []
    for row in candidates.itertuples(index=False):
        book_id = str(row.gutenberg_id)
        source_path = source_paths.get(book_id)
        if source_path and source_path.is_file() and source_path.stat().st_size >= 500:
            path = source_path
            source = "existing"
        else:
            path = cache_dir / f"{book_id}.txt"
            source = "cache"
        error = ""

        if not path.is_file() or path.stat().st_size < 500:
            downloaded, source_url, error = download_book(session, book_id, path)
            source = "downloaded" if downloaded else "unavailable"
            time.sleep(0.15)
        else:
            source_url = ""

        status = "measured"
        words = chunks = 0
        if source != "unavailable":
            try:
                text = clean_gutenberg_text(
                    path.read_text(encoding="utf-8", errors="replace")
                )
                words = len(re.findall(r"\S+", text))
                chunks = count_word_chunks(text, chunk_words)
                measured[book_id] = chunks
            except (OSError, UnicodeError, ValueError) as exc:
                status = "rejected"
                error = str(exc)
        else:
            status = "unavailable"

        rows.append(
            {
                "author": row.author,
                "genre": row.genre,
                "gutenberg_id": book_id,
                "title": row.title,
                "source": source,
                "source_url": source_url,
                "status": status,
                "words": words,
                "chunks": chunks,
                "local_path": str(path.resolve()) if status == "measured" else "",
                "error": error,
            }
        )
        print(
            f"[{status.upper()}] {row.author} / {book_id}: "
            f"{chunks} chunks" + (f" ({error})" if error else "")
        )

    report = pd.DataFrame(rows)
    return measured, report


def select_chunk_split_documents(documents, authors, best, chunk_counts):
    """Keep all eligible works in their assigned genres for the cohort."""
    test_genre = best["test"]
    val_genre = best["validation"]
    train_genres = [
        genre for genre in GENRE_COLUMNS if genre not in {test_genre, val_genre}
    ]
    selected = documents[
        documents["author"].isin(authors)
        & documents["gutenberg_id"].astype(str).isin(chunk_counts)
    ].copy()
    selected["split"] = ""
    selected.loc[selected["genre"].eq(test_genre), "split"] = "test"
    selected.loc[selected["genre"].eq(val_genre), "split"] = "validation"
    selected.loc[selected["genre"].isin(train_genres), "split"] = "train"
    return selected[selected["split"].ne("")].copy()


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
    default_data_dir = Path(__file__).resolve().parents[1] / "data"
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
        "--chunk-words",
        type=int,
        help=(
            "Rank genre assignments by complete non-overlapping word chunks instead "
            "of book counts."
        ),
    )
    parser.add_argument(
        "--min-test-chunks",
        type=int,
        default=0,
        help=(
            "Additional minimum complete chunks per author in Test; at least one "
            "is always required (default: no additional minimum)."
        ),
    )
    parser.add_argument(
        "--min-val-chunks",
        type=int,
        default=0,
        help=(
            "Additional minimum complete chunks per author in Validation; at least "
            "one is always required (default: no additional minimum)."
        ),
    )
    parser.add_argument(
        "--min-train-chunks",
        type=int,
        default=0,
        help=(
            "Additional minimum combined complete chunks per author in Training; "
            "at least one is always required (default: no additional minimum)."
        ),
    )
    parser.add_argument(
        "--max-authors",
        type=int,
        help=(
            "Maximum author cohort size for --chunk-words. The selected authors "
            "maximize Training chunks first, then Test and Validation chunks."
        ),
    )
    parser.add_argument(
        "--min-authors",
        type=int,
        default=1,
        help=(
            "Minimum author cohort size for --chunk-words (default: 1). "
            "With --max-authors, only cohort sizes within that range are ranked."
        ),
    )
    parser.add_argument(
        "--author-source",
        choices=("manifest", "catalog"),
        default="manifest",
        help=(
            "Candidate authors for --chunk-words: current authors manifest "
            "(default) or all authors with classified metadata."
        ),
    )
    parser.add_argument(
        "--authors-manifest",
        type=Path,
        default=default_data_dir / "dataset_splits" / "dataset_manifest.csv",
        help="Manifest defining the author cohort/cache paths for --chunk-words.",
    )
    parser.add_argument(
        "--length-cache",
        type=Path,
        default=default_data_dir / "chunk_length_cache",
        help="Directory used to cache candidate texts for chunk measurement.",
    )
    parser.add_argument(
        "--strict-chunk-lengths",
        action="store_true",
        help="Abort chunk-aware ranking if any candidate text could not be measured.",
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
    if min(
        args.min_test_chunks,
        args.min_val_chunks,
        args.min_train_chunks,
    ) < 0:
        parser.error("chunk minimum thresholds cannot be negative")
    if args.chunk_words is not None and args.chunk_words < 1:
        parser.error("--chunk-words must be at least 1")
    if args.max_authors is not None and args.max_authors < 1:
        parser.error("--max-authors must be at least 1")
    if args.min_authors < 1:
        parser.error("--min-authors must be at least 1")
    if args.max_authors is not None and args.min_authors > args.max_authors:
        parser.error("--min-authors cannot be greater than --max-authors")
    if args.min_authors > 1 and args.chunk_words is None:
        parser.error("--min-authors requires --chunk-words")
    if args.max_authors is not None and args.chunk_words is None:
        parser.error("--max-authors requires --chunk-words")
    if args.author_source != "manifest" and args.chunk_words is None:
        parser.error("--author-source requires --chunk-words")

    documents = build_clean_documents(args.metadata)

    if args.chunk_words is not None:
        author_manifest = pd.DataFrame()
        if args.authors_manifest.is_file():
            author_manifest = pd.read_csv(
                args.authors_manifest, dtype=str
            ).fillna("")
            if not {"author", "local_path"}.issubset(author_manifest.columns):
                parser.error(
                    "--authors-manifest must contain 'author' and 'local_path' "
                    "columns"
                )
        elif args.author_source == "manifest":
            parser.error(
                f"Author cohort manifest not found: {args.authors_manifest}"
            )

        if args.author_source == "manifest":
            authors = sorted(author_manifest["author"].unique())
            cohort_description = "manifest"
        else:
            authors = sorted(build_author_genre_counts(documents).index)
            cohort_description = "metadata catalog"
        if not authors:
            parser.error(f"No authors found in the selected {cohort_description}")

        source_paths = {}
        if not author_manifest.empty and "gutenberg_id" in author_manifest:
            for row in author_manifest.itertuples(index=False):
                if not row.local_path:
                    continue
                path = Path(row.local_path)
                if not path.is_absolute():
                    path = args.authors_manifest.parent / path
                source_paths[str(row.gutenberg_id).removeprefix("PG")] = path

        measured_chunks, length_report = measure_candidate_chunk_counts(
            documents,
            authors,
            source_paths,
            args.length_cache,
            args.chunk_words,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        length_report_path = args.output_dir / "chunk_length_report.csv"
        length_report.to_csv(length_report_path, index=False, encoding="utf-8-sig")
        failed = length_report[length_report["status"].ne("measured")]
        print(
            f"\nMeasured {len(length_report) - len(failed)}/{len(length_report)} "
            f"candidate books for {len(authors)} authors; "
            f"{len(failed)} could not be measured."
        )
        print(f"Chunk length report: {length_report_path.resolve()}")
        if args.strict_chunk_lengths and not failed.empty:
            raise RuntimeError(
                f"Strict chunk-length mode: {len(failed)} candidate books could "
                f"not be measured. Review {length_report_path} and rerun."
            )
        if not failed.empty:
            print(
                "WARNING: assignments use only measured books; failed candidates "
                "may change the ranking. Rerun to retry unavailable downloads."
            )

        results = evaluate_chunk_assignments(
            documents,
            measured_chunks,
            authors,
            min_test=args.min_test,
            min_val=args.min_val,
            min_train=args.min_train,
            min_test_chunks=args.min_test_chunks,
            min_val_chunks=args.min_val_chunks,
            min_train_chunks=args.min_train_chunks,
            max_authors=args.max_authors,
            min_authors=args.min_authors,
        )
        print(
            f"\nChunk-aware search among {len(authors)} {cohort_description} "
            f"authors; cohort size {args.min_authors} to "
            f"{args.max_authors or len(authors)} authors. "
            f"Additional chunk thresholds (one chunk per split is always "
            f"required): {args.min_test_chunks}/"
            f"{args.min_val_chunks}/"
            f"{args.min_train_chunks} chunks in Test/Validation/Training, plus "
            f"{args.min_test}/{args.min_val}/{args.min_train} books respectively."
        )
        print(
            f"Each book contributes floor(cleaned whitespace words / "
            f"{args.chunk_words}) complete non-overlapping chunks."
        )
        print("\nGenre assignments ranked by balanced chunks:")
        display_columns = {
            "test": "Test",
            "validation": "Val",
            "authors": "Auth",
            "test_chunks/author": "T/A",
            "validation_chunks/author": "V/A",
            "train_chunks/author": "Tr/A",
            "test_chunks": "T tot",
            "validation_chunks": "V tot",
            "train_chunks": "Tr tot",
        }
        print(
            results[list(display_columns)]
            .rename(columns=display_columns)
            .to_string(index=False)
        )

        valid = results[results["cohort_available"]]
        if valid.empty:
            print(
                "\nNo assignment produced at least one balanced chunk per author "
                "in Test, Validation, and Training. Lower the book/chunk "
                "thresholds or use another author source."
            )
            return

        best = valid.iloc[0]
        print(
            "\nBest assignment (training-first balanced chunk totals): "
            f"Test={best['test']} "
            f"({best['test_chunks/author']} chunks/author), "
            f"Validation={best['validation']} "
            f"({best['validation_chunks/author']}), "
            f"Training={best['training']} "
            f"({best['train_chunks/author']}) | "
            f"{int(best['total_balanced_chunks'])} balanced chunks total."
        )
        if args.download:
            selected_authors = best["_selected_authors"]
            selected = select_chunk_split_documents(
                documents, selected_authors, best, measured_chunks
            )
            print(
                f"\nDownloading {len(selected)} eligible books for "
                f"{len(selected_authors)} authors using the chunk-ranked assignment."
            )
            download_selected_documents(selected, args.output_dir)
            print(
                "\nTo make the next chunked dataset match the ranked balanced "
                "chunk totals exactly, run 11_clean_chunk_balance.py --no-augment."
            )
        return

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
