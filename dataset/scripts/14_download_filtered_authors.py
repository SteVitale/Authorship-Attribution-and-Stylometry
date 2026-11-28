"""Download books for authors selected by thresholds in authors_summary.csv.

Examples (run from this script's directory):
    python 14_download_filtered_authors.py --min-genre-count 2 --min-estimated-tokens 1000000
    python 14_download_filtered_authors.py --min-genre-count 3

When both thresholds are given, authors must meet both inclusive bounds.
"""

import argparse
import importlib.util
from pathlib import Path
import re
import sys
import time

import pandas as pd
import requests

GENRES = ["fiction", "poetry", "drama", "nonfiction", "letters"]
SCRIPT_DIR = Path(__file__).resolve().parent
METADATA_PATH = SCRIPT_DIR.parent / "data" / "SPGC-metadata-raw.csv"


def build_genre_catalog(metadata_path):
    from common import add_genre_labels, load_metadata, preprocess_metadata

    sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location(
        "dataset_builder", SCRIPT_DIR / "07_build_clean_dataset.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load 07_build_clean_dataset.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    metadata = load_metadata(local_path=str(metadata_path))
    documents = add_genre_labels(
        preprocess_metadata(builder.split_namesakes(metadata), verbose=False)
    )
    single_genre = documents[documents["genres"].str.len().eq(1)].copy()
    single_genre["genre"] = single_genre["genres"].str[0]
    return single_genre[single_genre["genre"].isin(GENRES)].copy()


def normalize_book_id(doc_id):
    book_id = re.sub(r"\.0$", "", str(doc_id).upper().removeprefix("PG").strip())
    if not book_id.isdigit():
        raise ValueError(f"Invalid Gutenberg ID: {doc_id!r}")
    return book_id


def candidate_urls(doc_id):
    book_id = normalize_book_id(doc_id)
    tree_path = (
        "/".join(list(book_id[:-1])) + f"/{book_id}"
        if len(book_id) > 1
        else f"0/{book_id}"
    )
    return [
        f"https://{host}/{tree_path}/{book_id}{suffix}.txt"
        for host in ("aleph.pglaf.org", "gutenberg.pglaf.org")
        for suffix in ("-0", "-8", "")
    ]


def safe_author_directory(author):
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def download_book(session, doc_id, destination):
    errors = []
    for url in candidate_urls(doc_id):
        try:
            response = session.get(url, timeout=(5, 20))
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
            temporary_path = destination.with_suffix(".txt.part")
            temporary_path.write_text(
                response.content.decode(encoding, errors="replace"), encoding="utf-8"
            )
            temporary_path.replace(destination)
            return url, ""
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
        except OSError as exc:
            return "", f"Could not write {destination}: {exc}"
    return "", "; ".join(errors)


def select_authors(summary, min_genre_count, min_estimated_tokens):
    required = {"author", "genre_count", "estimated_tokens", *GENRES}
    missing = sorted(required - set(summary.columns))
    if missing:
        raise ValueError(
            "Summary is missing required columns: " + ", ".join(missing)
        )
    if summary["author"].isna().any() or summary["author"].duplicated().any():
        raise ValueError("Summary must contain one non-empty row per author")

    for column in ["genre_count", "estimated_tokens", *GENRES]:
        summary[column] = pd.to_numeric(summary[column], errors="raise")
        if summary[column].isna().any():
            raise ValueError(f"Summary column {column!r} contains missing values")

    actual_genre_count = summary[GENRES].gt(0).sum(axis=1)
    if not actual_genre_count.eq(summary["genre_count"]).all():
        raise ValueError("Summary genre_count does not match the per-genre columns")

    selected = summary
    if min_genre_count is not None:
        selected = selected[selected["genre_count"] >= min_genre_count]
    if min_estimated_tokens is not None:
        selected = selected[selected["estimated_tokens"] >= min_estimated_tokens]
    return selected.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=SCRIPT_DIR / "analysis_out" / "authors_summary.csv",
        help="Author summary CSV; must include estimated_tokens.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=METADATA_PATH,
        help="SPGC metadata CSV used to identify books.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "analysis_out" / "filtered_author_dataset",
        help="Directory for downloaded books, selected authors, and manifest.",
    )
    parser.add_argument(
        "--min-genre-count",
        type=int,
        help="Inclusive minimum genre_count for an author.",
    )
    parser.add_argument(
        "--min-estimated-tokens",
        type=int,
        help="Inclusive minimum estimated_tokens for an author.",
    )
    args = parser.parse_args()

    if args.min_genre_count is None and args.min_estimated_tokens is None:
        parser.error("provide at least one threshold option")
    if args.min_genre_count is not None and args.min_genre_count < 0:
        parser.error("--min-genre-count must be non-negative")
    if args.min_estimated_tokens is not None and args.min_estimated_tokens < 0:
        parser.error("--min-estimated-tokens must be non-negative")
    if not args.input.is_file():
        parser.error(f"Author summary not found: {args.input}")

    summary = pd.read_csv(args.input)
    selected = select_authors(
        summary, args.min_genre_count, args.min_estimated_tokens
    )
    if selected.empty:
        parser.error("No authors meet the requested thresholds")

    catalog = build_genre_catalog(args.metadata)
    documents = catalog[catalog["author"].isin(set(selected["author"]))].copy()
    actual_counts = (
        documents.groupby(["author", "genre"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=selected["author"], columns=GENRES, fill_value=0)
    )
    expected_counts = selected.set_index("author")[GENRES].astype(int)
    if not actual_counts.equals(expected_counts):
        raise RuntimeError(
            "Book counts in the metadata do not match authors_summary.csv. "
            "Regenerate the author summary and try again."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(
        args.output_dir / "selected_authors.csv", index=False, encoding="utf-8-sig"
    )
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "AuthorshipDatasetResearch/1.0 "
                "(Project Gutenberg text downloader)"
            )
        }
    )
    manifest_rows = []

    for row in documents.itertuples(index=False):
        book_id = normalize_book_id(row.id)
        destination = (
            args.output_dir
            / safe_author_directory(row.author)
            / row.genre
            / f"{book_id}.txt"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.is_file() and destination.stat().st_size >= 500:
            status, source_url, error = "present", "", ""
        else:
            source_url, error = download_book(session, book_id, destination)
            status = "downloaded" if source_url else "failed"
            if status == "failed":
                print(f"[FAILED] {row.author} / {book_id}: {error}")
            time.sleep(0.15)

        manifest_rows.append(
            {
                "author": row.author,
                "genre": row.genre,
                "gutenberg_id": book_id,
                "title": row.title,
                "local_path": str(destination.resolve()) if status != "failed" else "",
                "source_url": source_url,
                "status": status,
                "error": error,
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = args.output_dir / "dataset_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    counts = manifest["status"].value_counts().to_dict()
    print(
        f"Selected {len(selected)} authors and {len(documents)} books. "
        f"Manifest: {manifest_path.resolve()}"
    )
    print(
        f"Download summary: {counts.get('downloaded', 0)} downloaded, "
        f"{counts.get('present', 0)} already present, "
        f"{counts.get('failed', 0)} failed."
    )


if __name__ == "__main__":
    main()
