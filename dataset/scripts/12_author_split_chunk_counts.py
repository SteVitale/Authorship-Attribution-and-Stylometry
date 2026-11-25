"""Summarize chunk counts by author and dataset split.

Example:
    python dataset/scripts/12_author_split_chunk_counts.py \
        dataset/data/dataset_in_genre

Chunks are counted per book as floor(body whitespace-separated words / chunk
size), then summed by author and split. Gutenberg wrapper text is excluded.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re


START_MARKER = re.compile(
    r"^\s*\*{0,3}\s*START\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b",
    re.IGNORECASE,
)
END_MARKER = re.compile(
    r"^\s*(?:\*{0,3}\s*)?END\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\b"
    r"|^\s*End\s+of\s+(?:the\s+)?Project\s+Gutenberg\s+EBook\b",
    re.IGNORECASE,
)
SPLITS = ("train", "validation", "test")


def count_body_words(path):
    lines = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").splitlines()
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
    return len(re.findall(r"\S+", "\n".join(lines[start + 1:end])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Dataset directory containing dataset_manifest.csv and the split files.",
    )
    parser.add_argument(
        "--chunk-words",
        type=int,
        default=1000,
        help="Whitespace-separated body words per chunk (default: 1000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV path (default: <dataset_root>/author_split_counts.csv).",
    )
    args = parser.parse_args()
    if args.chunk_words < 1:
        parser.error("--chunk-words must be at least 1")

    root = args.dataset_root.resolve()
    manifest_path = root / "dataset_manifest.csv"
    if not manifest_path.is_file():
        parser.error(f"Manifest not found: {manifest_path}")

    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "author", "gutenberg_id", "local_path"}
        if not required.issubset(reader.fieldnames or ()):
            parser.error(
                f"Manifest must contain columns: {', '.join(sorted(required))}"
            )
        entries = list(reader)

    totals = defaultdict(lambda: {split: 0 for split in SPLITS})
    errors = []
    for row in entries:
        split = row["split"].strip()
        if split not in SPLITS:
            continue

        raw_path = Path(row["local_path"])
        book_path = raw_path if raw_path.is_absolute() else root / raw_path
        if not book_path.is_file():
            book_path = root / split / row["author"] / f"{row['gutenberg_id']}.txt"
        if not book_path.is_file():
            errors.append(f"{row['gutenberg_id']}: file not found: {book_path}")
            continue
        try:
            word_count = count_body_words(book_path)
        except (OSError, ValueError) as exc:
            errors.append(f"{row['gutenberg_id']}: {exc}")
            continue

        totals[row["author"]][split] += word_count // args.chunk_words

    if errors:
        parser.error(
            f"Could not count {len(errors)} book(s); first error: {errors[0]}"
        )
    if not totals:
        parser.error(f"No books found in train/validation/test in {manifest_path}")

    columns = ["author", "train", "validation", "test"]

    output = args.output or root / "author_split_counts.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for author in sorted(totals):
            result = {"author": author}
            result.update(totals[author])
            writer.writerow(result)

    print(
        f"Wrote {len(totals)} authors from {len(entries)} manifest rows to "
        f"{output.resolve()}."
    )
    print(
        f"Counts are body whitespace-separated words; each book's chunks are "
        f"floor(words / {args.chunk_words})."
    )


if __name__ == "__main__":
    main()
