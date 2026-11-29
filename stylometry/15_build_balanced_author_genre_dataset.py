"""Build a 13-author dataset with full training text and balanced held-out splits.

The input is the author/genre tree created by 14_download_filtered_authors.py.
The output contains cleaned text documents (not saved chunks) and a manifest
compatible with the stylometric trainer's data loader. All available training
text is retained; validation and test receive the largest equal chunk quota
supported by every selected author.
"""

import argparse
import csv
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))
from bert.src.common.chunking import chunk_ids
import svm_config as config

DEFAULT_INPUT = REPO_ROOT / "dataset" / "scripts" / "analysis_out" / "filtered_author_dataset"
DEFAULT_OUTPUT = REPO_ROOT / "dataset" / "stylometry_dataset_full_train"
TOKENIZER_NAME = config.MODEL_NAME
CHUNK_SIZE = config.CHUNK_SIZE
START_MARKER = re.compile(
    r"^\s*\*{0,3}\s*START\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b",
    re.IGNORECASE,
)
END_MARKER = re.compile(
    r"^\s*(?:\*{0,3}\s*)?END\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b"
    r"|^\s*End\s+of\s+(?:the\s+)?Project\s+Gutenberg\s+EBook\b",
    re.IGNORECASE,
)

# Each author's genres are assigned to exactly one split. These assignments
# provide coverage of all five genres in every split with the current corpus.
ASSIGNMENTS = {
    "Bennett, Arnold": {
        "train": ("fiction",), "validation": ("letters",), "test": ("nonfiction",)
    },
    "Dickens, Charles": {
        "train": ("nonfiction", "poetry"), "validation": ("fiction",), "test": ("letters",)
    },
    "Doyle, Arthur Conan": {
        "train": ("letters", "poetry"), "validation": ("nonfiction",), "test": ("fiction",)
    },
    "James, Henry": {
        "train": ("fiction",), "validation": ("nonfiction",), "test": ("letters",)
    },
    "Jerome, Jerome K. (Jerome Klapka)": {
        "train": ("fiction", "nonfiction"), "validation": ("letters",), "test": ("drama",)
    },
    "Lang, Andrew": {
        "train": ("nonfiction",), "validation": ("fiction",), "test": ("poetry",)
    },
    "London, Jack": {
        "train": ("fiction",), "validation": ("drama",), "test": ("nonfiction",)
    },
    "MacDonald, George": {
        "train": ("fiction",), "validation": ("poetry",), "test": ("nonfiction",)
    },
    "Scott, Walter": {
        "train": ("letters", "poetry"), "validation": ("nonfiction",), "test": ("fiction",)
    },
    "Shakespeare, William": {
        "train": ("drama",), "validation": ("fiction",), "test": ("poetry",)
    },
    "Stevenson, Robert Louis": {
        "train": ("poetry",), "validation": ("fiction",), "test": ("nonfiction",)
    },
    "Twain, Mark": {
        "train": ("letters",), "validation": ("nonfiction",), "test": ("fiction",)
    },
    "Wharton, Edith": {
        "train": ("fiction",), "validation": ("letters",), "test": ("nonfiction",)
    },
}


def safe_author_directory(author):
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def clean_gutenberg_text(text):
    lines = text.lstrip("\ufeff").splitlines()
    start = next(
        (index for index, line in enumerate(lines) if START_MARKER.match(line)),
        None,
    )
    if start is None:
        raise ValueError("Project Gutenberg start marker not found")
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if END_MARKER.match(lines[index])
        ),
        None,
    )
    if end is None:
        raise ValueError("Project Gutenberg end marker not found after start marker")
    body = "\n".join(lines[start + 1:end]).strip()
    if not body:
        raise ValueError("No book text between Project Gutenberg markers")
    return body


def tokenize_text(text, tokenizer):
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    chunks = chunk_ids(encoded["input_ids"], CHUNK_SIZE)
    return chunks, encoded["offset_mapping"]


def chunk_count(text, tokenizer):
    chunks, _ = tokenize_text(text, tokenizer)
    return len(chunks)


def read_clean_book(path):
    raw = path.read_text(encoding="utf-8", errors="replace")
    return clean_gutenberg_text(raw)


def available_chunks(input_root, tokenizer):
    totals = defaultdict(int)
    skipped_books = []
    for author, split_assignments in ASSIGNMENTS.items():
        for split, genres in split_assignments.items():
            for genre in genres:
                genre_root = input_root / author / genre
                if not genre_root.is_dir():
                    continue
                for source in sorted(genre_root.glob("*.txt")):
                    try:
                        totals[(author, split)] += chunk_count(
                            read_clean_book(source), tokenizer
                        )
                    except (OSError, UnicodeError, ValueError) as exc:
                        continue
    return totals, skipped_books


def write_prefix_chunks(text, count, tokenizer, destination):
    chunks, offsets = tokenize_text(text, tokenizer)
    if not 1 <= count <= len(chunks):
        raise ValueError(f"Invalid chunk prefix length for {destination}: {count}")
    if count == len(chunks):
        retained = text
    else:
        end_token = sum(len(chunk) for chunk in chunks[:count])
        retained = text[:offsets[end_token - 1][1]]
    if not retained:
        raise ValueError(f"No tokens to retain for {destination}")
    actual = chunk_count(retained, tokenizer)
    if actual != count:
        raise RuntimeError(
            f"Chunk count changed while trimming {destination}: "
            f"expected {count}, got {actual}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(retained, encoding="utf-8", newline="\n")
    return actual


def build_dataset(input_root, output_root, requested_quotas, tokenizer):
    missing_authors = sorted(set(ASSIGNMENTS) - {
        path.name for path in input_root.iterdir() if path.is_dir()
    })
    if missing_authors:
        raise RuntimeError(
            "Selected author directories are missing: " + ", ".join(missing_authors)
        )

    genres = sorted({
        genre
        for assignment in ASSIGNMENTS.values()
        for split_genres in assignment.values()
        for genre in split_genres
    })
    for split in ("train", "validation", "test"):
        coverage = {
            genre: sum(
                genre in ASSIGNMENTS[author][split]
                for author in ASSIGNMENTS
            )
            for genre in genres
        }
        missing = [genre for genre, count in coverage.items() if count == 0]
        if missing:
            raise RuntimeError(f"{split} has no authors for genres: {missing}")

    if output_root.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {output_root}"
        )

    available, skipped_books = available_chunks(input_root, tokenizer)
    max_quotas = {
        split: min(available[(author, split)] for author in ASSIGNMENTS)
        for split in ("train", "validation", "test")
    }
    quotas = {
        "train": requested_quotas["train"],
        "validation": (
            max_quotas["validation"]
            if requested_quotas["validation"] is None
            else requested_quotas["validation"]
        ),
        "test": (
            max_quotas["test"]
            if requested_quotas["test"] is None
            else requested_quotas["test"]
        ),
    }
    for split, quota in quotas.items():
        if quota is not None and quota < 1:
            raise RuntimeError(f"No usable chunks are available for {split}")
        if quota is not None and quota > max_quotas[split]:
            raise RuntimeError(
                f"Requested {quota} chunks per author for {split}, but the "
                f"maximum supported by the current data is {max_quotas[split]}"
            )

    manifest_rows = []
    split_totals = defaultdict(int)
    split_genre_totals = defaultdict(int)
    used_paths = set()

    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}.", dir=output_root.parent
    ) as temporary:
        staging_root = Path(temporary) / output_root.name
        data_root = staging_root / "none"
        data_root.mkdir(parents=True)

        for author in sorted(ASSIGNMENTS):
            for split in ("train", "validation", "test"):
                allowed_genres = ASSIGNMENTS[author][split]
                candidates = []
                for genre in allowed_genres:
                    genre_root = input_root / author / genre
                    if not genre_root.is_dir():
                        continue
                    for source in sorted(genre_root.glob("*.txt")):
                        try:
                            text = read_clean_book(source)
                            chunks = chunk_count(text, tokenizer)
                            if chunks:
                                candidates.append((source, genre, text, chunks))
                        except (OSError, UnicodeError, ValueError) as exc:
                            skipped_books.append((source, str(exc)))

                candidates.sort(key=lambda item: (-item[3], item[0].stem))
                remaining = quotas[split]
                for source, genre, text, book_chunks in candidates:
                    if remaining == 0:
                        break
                    kept = (
                        book_chunks
                        if remaining is None
                        else min(remaining, book_chunks)
                    )
                    relative = Path(
                        split, safe_author_directory(author), f"{source.stem}.txt"
                    )
                    if relative in used_paths:
                        raise RuntimeError(f"Duplicate output document path: {relative}")
                    used_paths.add(relative)
                    destination = data_root / relative
                    actual = write_prefix_chunks(text, kept, tokenizer, destination)
                    manifest_rows.append({
                        "split": split,
                        "author": author,
                        "genre": genre,
                        "gutenberg_id": source.stem,
                        "title": "",
                        "local_path": relative.as_posix(),
                        "status": "selected",
                        "source_url": "",
                        "error": "",
                        "chunks": actual,
                        "source_path": source.relative_to(input_root).as_posix(),
                    })
                    split_totals[(author, split)] += actual
                    split_genre_totals[(split, genre)] += actual
                    if remaining is not None:
                        remaining -= actual

                if remaining:
                    raise RuntimeError(
                        f"{author} / {split} is short by {remaining} chunks "
                        f"(requested {quotas[split]})"
                    )

        expected = {
            (author, split)
            for author in ASSIGNMENTS
            for split in ("train", "validation", "test")
        }
        if set(split_totals) != expected:
            raise RuntimeError("At least one author has no chunks in a split")
        for author in ASSIGNMENTS:
            if split_totals[(author, "train")] != available[(author, "train")]:
                raise RuntimeError(
                    f"Training data for {author} was not fully retained"
                )
            for split in ("validation", "test"):
                if split_totals[(author, split)] != quotas[split]:
                    raise RuntimeError(
                        f"{author} / {split} has {split_totals[(author, split)]} "
                        f"chunks; expected balanced quota {quotas[split]}"
                    )

        manifest_fields = [
            "split", "author", "genre", "gutenberg_id", "title", "local_path",
            "status", "source_url", "error",
        ]
        with (data_root / "dataset_manifest.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=manifest_fields)
            writer.writeheader()
            writer.writerows(
                {key: row[key] for key in manifest_fields} for row in manifest_rows
            )

        with (data_root / "author_split_chunk_counts.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            fields = ["author", "train", "validation", "test"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for author in sorted(ASSIGNMENTS):
                writer.writerow({
                    "author": author,
                    **{
                        split: split_totals[(author, split)]
                        for split in ("train", "validation", "test")
                    },
                })

        with (data_root / "split_genre_chunk_counts.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["split", "genre", "chunks"]
            )
            writer.writeheader()
            for split in ("train", "validation", "test"):
                for genre in genres:
                    writer.writerow({
                        "split": split,
                        "genre": genre,
                        "chunks": split_genre_totals[(split, genre)],
                    })

        with (data_root / "split_assignments.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            fields = ["author", "train_genres", "validation_genres", "test_genres"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for author in sorted(ASSIGNMENTS):
                writer.writerow({
                    "author": author,
                    "train_genres": ";".join(ASSIGNMENTS[author]["train"]),
                    "validation_genres": ";".join(ASSIGNMENTS[author]["validation"]),
                    "test_genres": ";".join(ASSIGNMENTS[author]["test"]),
                })

        staging_root.rename(output_root)

    print(
        f"Created {output_root} with {len(ASSIGNMENTS)} authors, "
        f"{len(manifest_rows)} documents."
    )
    for split in ("train", "validation", "test"):
        total = sum(split_totals[(author, split)] for author in ASSIGNMENTS)
        if split == "train":
            counts = [split_totals[(author, split)] for author in ASSIGNMENTS]
            print(
                f"  train: all available chunks, {total} total "
                f"({min(counts)}-{max(counts)} per author)"
            )
        else:
            print(
                f"  {split}: {quotas[split]} chunks/author "
                f"({total} total; maximum supported={max_quotas[split]})"
            )
    print("Chunk totals by split/genre:")
    for split in ("train", "validation", "test"):
        values = ", ".join(
            f"{genre}={split_genre_totals[(split, genre)]}" for genre in genres
        )
        print(f"  {split}: {values}")
    print(
        "Skipped "
        f"{len({(path, error) for path, error in skipped_books})} "
        "unreadable or uncleanable source documents."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--train-chunks-per-author",
        type=int,
        help=(
            "Optional cap on training chunks per author. By default, retain all "
            "available training chunks without balancing authors."
        ),
    )
    parser.add_argument(
        "--validation-chunks-per-author",
        type=int,
        help="Chunks per author in validation; defaults to the maximum supported by the data.",
    )
    parser.add_argument(
        "--test-chunks-per-author",
        type=int,
        help="Chunks per author in test; defaults to the maximum supported by the data.",
    )
    args = parser.parse_args()
    requested_quotas = {
        "train": args.train_chunks_per_author,
        "validation": args.validation_chunks_per_author,
        "test": args.test_chunks_per_author,
    }
    for split, quota in requested_quotas.items():
        if quota is not None and quota < 1:
            parser.error(f"--{split}-chunks-per-author must be at least 1")
    if not args.input.is_dir():
        parser.error(f"Input dataset directory not found: {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    if not tokenizer.is_fast:
        parser.error(f"Tokenizer {TOKENIZER_NAME!r} must be a fast tokenizer")
    build_dataset(
        args.input.resolve(),
        args.output.resolve(),
        requested_quotas,
        tokenizer,
    )


if __name__ == "__main__":
    main()
