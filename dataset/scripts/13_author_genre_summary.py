"""Create one row per author with work counts across the five macro-genres.

Run after 08_gutemberg.py, from this directory:
    python 13_author_genre_summary.py
    python 13_author_genre_summary.py --input analysis_out/authors_by_genre.csv
    python 13_author_genre_summary.py --estimate-tokens --token-sample-size 10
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


def load_metadata_builder():
    sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location(
        "dataset_builder", SCRIPT_DIR / "07_build_clean_dataset.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load 07_build_clean_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_genre_catalog(metadata_path):
    from common import add_genre_labels, load_metadata, preprocess_metadata

    builder = load_metadata_builder()
    metadata = load_metadata(local_path=str(metadata_path))
    documents = add_genre_labels(
        preprocess_metadata(builder.split_namesakes(metadata), verbose=False)
    )
    single_genre = documents[documents["genres"].str.len().eq(1)].copy()
    single_genre["genre"] = single_genre["genres"].str[0]
    return single_genre[single_genre["genre"].isin(GENRES)].copy()


def candidate_urls(doc_id):
    book_id = re.sub(r"\.0$", "", str(doc_id).upper().removeprefix("PG").strip())
    if not book_id.isdigit():
        raise ValueError(f"Invalid Gutenberg ID: {doc_id!r}")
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


def count_book_tokens(session, doc_id, cache_dir):
    from common import clean_gutenberg_text

    cache_path = cache_dir / f"{doc_id}.txt"
    source_url = ""
    if not cache_path.is_file() or cache_path.stat().st_size < 500:
        errors = []
        for url in candidate_urls(doc_id):
            try:
                response = session.get(url, timeout=(5, 10))
                if response.status_code != 200:
                    errors.append(f"HTTP {response.status_code} from {url}")
                    continue
                content_type = response.headers.get("Content-Type", "").lower()
                if (
                    "text/html" in content_type
                    or response.text.lstrip().lower().startswith(("<!doctype", "<html"))
                ):
                    errors.append(f"HTML response from {url}")
                    continue
                if len(response.content) < 500:
                    errors.append(f"Response shorter than 500 bytes from {url}")
                    continue

                encoding = "latin-1" if "-8.txt" in url else "utf-8"
                cache_path.write_text(
                    response.content.decode(encoding, errors="replace"),
                    encoding="utf-8",
                )
                source_url = url
                break
            except requests.RequestException as exc:
                errors.append(f"{url}: {exc}")
        else:
            raise RuntimeError("; ".join(errors))
        time.sleep(0.15)

    text = clean_gutenberg_text(
        cache_path.read_text(encoding="utf-8", errors="replace")
    )
    return len(text.split()), source_url


def estimate_genre_lengths(catalog, sample_size, seed, cache_dir, report_path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "AuthorshipDatasetResearch/1.0 (Project Gutenberg text sampler)"}
    )
    samples = []
    averages = {}

    for genre in GENRES:
        genre_docs = catalog[catalog["genre"].eq(genre)]
        if genre_docs.empty:
            raise RuntimeError(f"No eligible documents found for genre {genre!r}")
        sample = genre_docs.sample(
            n=min(sample_size, len(genre_docs)), random_state=seed
        )
        successful_tokens = []
        for row in sample.itertuples(index=False):
            book_id = re.sub(
                r"\.0$", "", str(row.id).upper().removeprefix("PG").strip()
            )
            result = {
                "genre": genre,
                "gutenberg_id": book_id,
                "title": row.title,
                "status": "failed",
                "tokens": "",
                "source_url": "",
                "error": "",
            }
            try:
                tokens, source_url = count_book_tokens(session, book_id, cache_dir)
                result.update(status="measured", tokens=tokens, source_url=source_url)
                successful_tokens.append(tokens)
            except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
                result["error"] = str(exc)
            samples.append(result)

        if not successful_tokens:
            raise RuntimeError(
                f"Could not measure any sample books for genre {genre!r}"
            )
        averages[genre] = sum(successful_tokens) / len(successful_tokens)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(samples).to_csv(report_path, index=False, encoding="utf-8-sig")
    failed = sum(row["status"] == "failed" for row in samples)
    print(
        f"Token sample report: {report_path.resolve()} "
        f"({len(samples) - failed}/{len(samples)} measured, {failed} failed)"
    )
    return averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("analysis_out/authors_by_genre.csv"),
        help="Input produced by 08_gutemberg.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis_out/authors_summary.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--estimate-tokens",
        action="store_true",
        help=(
            "Estimate total tokens using a random sample of books per genre; "
            "requires Project Gutenberg text downloads."
        ),
    )
    parser.add_argument(
        "--token-sample-size",
        type=int,
        default=10,
        help="Books sampled per genre for token estimates (default: 10).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=METADATA_PATH,
        help="SPGC metadata CSV used to identify sample books.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible genre samples.",
    )
    args = parser.parse_args()

    if args.token_sample_size < 1:
        parser.error("--token-sample-size must be at least 1")
    if not args.input.is_file():
        parser.error(
            f"Input not found: {args.input}. Run 08_gutemberg.py first."
        )

    counts = pd.read_csv(args.input)
    required = {"genre", "author", "docs"}
    if not required.issubset(counts.columns):
        parser.error(
            f"Input must contain columns: {', '.join(sorted(required))}"
        )

    counts = counts[["genre", "author", "docs"]].copy()
    counts["docs"] = pd.to_numeric(counts["docs"], errors="raise")
    unknown_genres = sorted(set(counts["genre"].dropna()) - set(GENRES))
    if unknown_genres:
        parser.error(f"Unknown genres in input: {', '.join(unknown_genres)}")

    summary = (
        counts.pivot_table(
            index="author",
            columns="genre",
            values="docs",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=GENRES, fill_value=0)
        .astype(int)
    )
    summary.insert(0, "total_works", summary.sum(axis=1))
    summary.insert(1, "genre_count", summary[GENRES].gt(0).sum(axis=1))

    if args.estimate_tokens:
        catalog = build_genre_catalog(args.metadata)
        input_counts = counts.groupby("genre")["docs"].sum().reindex(GENRES, fill_value=0)
        catalog_counts = catalog.groupby("genre").size().reindex(GENRES, fill_value=0)
        if not input_counts.equals(catalog_counts.astype(input_counts.dtype)):
            raise RuntimeError(
                "Input work counts do not match the cleaned metadata catalog. "
                "Regenerate authors_by_genre.csv with 08_gutemberg.py first."
            )

        averages = estimate_genre_lengths(
            catalog,
            args.token_sample_size,
            args.seed,
            args.output.parent / "token_sample_cache",
            args.output.parent / "token_sample_report.csv",
        )
        for genre in GENRES:
            summary[f"estimated_tokens_{genre}"] = (
                summary[genre] * averages[genre]
            ).round().astype("int64")
        summary["estimated_tokens"] = summary[
            [f"estimated_tokens_{genre}" for genre in GENRES]
        ].sum(axis=1)
        print(
            "Estimated average tokens per work by genre: "
            + ", ".join(f"{genre}={averages[genre]:,.0f}" for genre in GENRES)
        )

    summary = summary.sort_values(
        ["total_works", "author"], ascending=[False, True], kind="stable"
    ).reset_index()
    summary.columns.name = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(summary)} authors to {args.output.resolve()}")


if __name__ == "__main__":
    main()
