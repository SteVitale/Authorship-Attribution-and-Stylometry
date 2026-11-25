"""Build a second train/validation/test protocol from the current training books.

Books are grouped by author and genre. Groups with at least three books are
split across all three partitions; smaller groups stay in training so that the
same author/genre labels are represented in training, validation, and test.
The source dataset is not modified and no books are downloaded.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re
import os

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
START_MARKER = re.compile(
    r"^\s*\*{0,3}\s*START\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b",
    re.IGNORECASE,
)
END_MARKER = re.compile(
    r"^\s*(?:\*{0,3}\s*)?END\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b"
    r"|^\s*End\s+of\s+(?:the\s+)?Project\s+Gutenberg\s+EBook\b",
    re.IGNORECASE,
)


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
            index for index in range(start + 1, len(lines))
            if END_MARKER.match(lines[index])
        ),
        None,
    )
    if end is None:
        raise ValueError("Project Gutenberg end marker not found")
    body = "\n".join(lines[start + 1:end]).strip()
    if not body:
        raise ValueError("No book text between Project Gutenberg markers")
    return body


def allocate_counts(book_count):
    if book_count < 3:
        return {"train": book_count, "validation": 0, "test": 0}
    held_out = max(1, int(book_count * 0.15 + 0.5))
    held_out = min(held_out, (book_count - 1) // 2)
    return {
        "train": book_count - 2 * held_out,
        "validation": held_out,
        "test": held_out,
    }


def assign_group(books):
    counts = allocate_counts(len(books))
    if not counts["validation"]:
        return {book["gutenberg_id"]: "train" for book in books}

    total_tokens = sum(book["token_count"] for book in books)
    targets = {
        "train": total_tokens * 0.70,
        "validation": total_tokens * 0.15,
        "test": total_tokens * 0.15,
    }
    split_priority = {"train": 0, "validation": 1, "test": 2}
    assigned_tokens = {split: 0 for split in counts}
    assigned_counts = {split: 0 for split in counts}
    assignments = {}

    for book in sorted(
        books,
        key=lambda item: (-item["token_count"], item["gutenberg_id"]),
    ):
        available = [
            split for split in counts
            if assigned_counts[split] < counts[split]
        ]
        split = min(
            available,
            key=lambda name: (
                assigned_tokens[name] / max(targets[name], 1),
                split_priority[name],
            ),
        )
        assignments[book["gutenberg_id"]] = split
        assigned_counts[split] += 1
        assigned_tokens[split] += book["token_count"]

    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DATA_DIR / "dataset",
        help="Existing dataset root containing train/ and dataset_manifest.csv.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DATA_DIR / "dataset_in_genre",
        help="Output root for the new split folders and reports.",
    )
    args = parser.parse_args()

    manifest_path = args.input_root / "dataset_manifest.csv"
    if not manifest_path.is_file():
        parser.error(f"Manifest not found: {manifest_path}")
    if args.output_root.exists() and any(args.output_root.iterdir()):
        parser.error(
            f"Output directory is not empty: {args.output_root}. "
            "Choose another --output-root."
        )

    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "author", "genre", "gutenberg_id", "title"}
        if not required.issubset(reader.fieldnames or ()):
            parser.error(f"Manifest must contain columns: {', '.join(sorted(required))}")
        source_rows = [row for row in reader if row["split"] == "train"]

    if not source_rows:
        parser.error(f"No training books in {manifest_path}")

    books = []
    seen_ids = set()
    for row in source_rows:
        book_id = str(row["gutenberg_id"]).strip()
        if book_id in seen_ids:
            parser.error(f"Duplicate training Gutenberg ID: {book_id}")
        seen_ids.add(book_id)
        source = args.input_root / "train" / row["author"] / f"{book_id}.txt"
        if not source.is_file():
            parser.error(f"Training text not found: {source}")
        try:
            text = clean_gutenberg_text(
                source.read_text(encoding="utf-8", errors="replace")
            )
        except (OSError, UnicodeError, ValueError) as exc:
            parser.error(f"Could not count tokens in {source}: {exc}")
        book = {
            **row,
            "gutenberg_id": book_id,
            "source_path": source.resolve(),
            "token_count": len(re.findall(r"\S+", text)),
        }
        books.append(book)

    groups = defaultdict(list)
    for book in books:
        groups[(book["author"], book["genre"])].append(book)

    for group in groups.values():
        assignments = assign_group(group)
        for book in group:
            book["new_split"] = assignments[book["gutenberg_id"]]

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    token_rows = []
    for book in books:
        split = book["new_split"]
        author = book["author"]
        book_id = book["gutenberg_id"]
        destination = args.output_root / split / author / f"{book_id}.txt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        relative_source = os.path.relpath(book["source_path"], destination.parent)
        destination.symlink_to(relative_source)

        manifest_rows.append(
            {
                "split": split,
                "author": author,
                "genre": book["genre"],
                "gutenberg_id": book_id,
                "title": book["title"],
                "local_path": f"{split}/{author}/{book_id}.txt",
                "source_url": book.get("source_url", ""),
                "status": book.get("status", "available"),
                "error": "",
            }
        )
        token_rows.append(
            {
                "original_split": "train",
                "new_split": split,
                "author": author,
                "genre": book["genre"],
                "gutenberg_id": book_id,
                "title": book["title"],
                "body_whitespace_tokens": book["token_count"],
            }
        )

    manifest_columns = [
        "split", "author", "genre", "gutenberg_id", "title",
        "local_path", "source_url", "status", "error",
    ]
    with (args.output_root / "dataset_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_columns)
        writer.writeheader()
        writer.writerows(manifest_rows)

    token_columns = [
        "original_split", "new_split", "author", "genre", "gutenberg_id",
        "title", "body_whitespace_tokens",
    ]
    with (args.output_root / "book_token_counts.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=token_columns)
        writer.writeheader()
        writer.writerows(token_rows)

    split_totals = defaultdict(lambda: [0, 0])
    split_genres = defaultdict(lambda: [0, 0])
    for book in books:
        split = book["new_split"]
        split_totals[split][0] += 1
        split_totals[split][1] += book["token_count"]
        split_genres[(split, book["genre"])][0] += 1
        split_genres[(split, book["genre"])][1] += book["token_count"]

    eligible_groups = sum(len(group) >= 3 for group in groups.values())
    print(f"Counted {len(books)} training books in {len(groups)} author/genre groups.")
    print(f"Groups represented in all three splits: {eligible_groups}.")
    print("Split totals (books, body whitespace tokens):")
    for split in ("train", "validation", "test"):
        count, tokens = split_totals[split]
        print(f"  {split:10s} {count:3d} books, {tokens:>10,} tokens")
    print(f"Output: {args.output_root.resolve()}")
    print("Token counts: book_token_counts.csv (whitespace-separated body tokens).")


if __name__ == "__main__":
    main()
