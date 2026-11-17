from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
OUTPUT_PATH = Path("data/processed/dataset_chunks.csv")
CHUNK_SIZE = 510

# Cartelle degli autori selezionati nello screenshot
SELECTED_AUTHORS = {
    "01_London, Jack",
    "04_Bangs, John Kendrick",
    "05_Bennett, Arnold",
    "06_Jerome, Jerome K. (Jerome Klapka)",
}

VALID_GENRES = {"fiction", "nonfiction", "drama"}


def read_text_file(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 510, drop_last: bool = True) -> list[str]:
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    if drop_last and chunks and len(chunks[-1]) < chunk_size:
        chunks.pop()
    return chunks


def build_unified_dataset(
    data_dir: Path = DATA_DIR,
    selected_authors: set[str] = SELECTED_AUTHORS,
    chunk_size: int = CHUNK_SIZE,
) -> pd.DataFrame:
    rows = []

    if not data_dir.exists():
        raise FileNotFoundError(f"Cartella dati non trovata: {data_dir.resolve()}")

    for author_dir in sorted(data_dir.iterdir()):
        if not author_dir.is_dir() or author_dir.name not in selected_authors:
            continue

        author_id = int(author_dir.name.split("_", 1)[0])

        for book_path in sorted(author_dir.glob("*.txt")):
            parts = book_path.stem.split("_", 1)
            if len(parts) < 2:
                continue

            genre, doc_id = parts[0].lower(), parts[1]
            if genre not in VALID_GENRES:
                continue

            text = normalize_whitespace(read_text_file(book_path))
            for chunk in chunk_text(text, chunk_size=chunk_size, drop_last=True):
                rows.append(
                    {
                        "text": chunk,
                        "target": author_id,
                        "genre": genre,
                        "doc_id": f"{author_id}_{doc_id}",
                    }
                )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_unified_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset salvato in {OUTPUT_PATH} ({len(df)} chunk totali).")
    print(df.groupby(["genre", "target"]).size().unstack(fill_value=0))