import re
from pathlib import Path
import pandas as pd

# 1. Configurazione percorsi e parametri
DATA_DIR = Path("data")
OUTPUT_DIR = Path("data/processed")
CHUNK_SIZE = 510

# Cartelle degli autori selezionati nello screenshot
SELECTED_AUTHORS = {
    "01_London, Jack",
    "04_Bangs, John Kendrick",
    "05_Bennett, Arnold",
    "06_Jerome, Jerome K. (Jerome Klapka)",
}

# Mapping genere -> split del dataset
GENRE_TO_SPLIT = {
    "fiction": "train",
    "nonfiction": "val",
    "drama": "test",
}


def read_text_file(file_path: Path) -> str:
    """Legge il file gestendo eventuali encoding non-UTF8 tipici di Project Gutenberg."""
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1")


def normalize_whitespace(text: str) -> str:
    """Normalizza a capo e spazi multipli preservando punteggiatura e struttura stilistica."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 510, drop_last: bool = True) -> list[str]:
    """Divide il testo in blocchi contigui di lunghezza fissa `chunk_size` caratteri."""
    chunks = [
        text[i : i + chunk_size]
        for i in range(0, len(text), chunk_size)
    ]
    if drop_last and chunks and len(chunks[-1]) < chunk_size:
        chunks.pop()
    return chunks


def build_datasets(
    data_dir: Path = DATA_DIR,
    selected_authors: set[str] = SELECTED_AUTHORS,
    chunk_size: int = CHUNK_SIZE,
    clean_whitespace: bool = True,
    drop_last: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Costruisce i DataFrame train (fiction), val (nonfiction) e test (drama)
    con colonne ['text', 'target'].
    """
    records: dict[str, list[dict[str, object]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    if not data_dir.exists():
        raise FileNotFoundError(f"Cartella dati non trovata: {data_dir.resolve()}")

    for author_dir in sorted(data_dir.iterdir()):
        if not author_dir.is_dir() or author_dir.name not in selected_authors:
            continue

        # Estrae l'ID autore dal prefisso della cartella (es. '01_London, Jack' -> 1)
        author_id = int(author_dir.name.split("_", 1)[0])

        for book_path in sorted(author_dir.glob("*.txt")):
            # Estrae il genere dal nome file (es. 'fiction_PG215.txt' -> 'fiction')
            parts = book_path.stem.split("_", 1)
            if len(parts) < 2:
                continue

            genre = parts[0].lower()
            split_name = GENRE_TO_SPLIT.get(genre)
            if split_name is None:
                continue

            raw_text = read_text_file(book_path)
            text = normalize_whitespace(raw_text) if clean_whitespace else raw_text

            for chunk in chunk_text(text, chunk_size=chunk_size, drop_last=drop_last):
                records[split_name].append(
                    {
                        "text": chunk,
                        "target": author_id,
                    }
                )

    datasets = {
        split: pd.DataFrame(rows, columns=["text", "target"])
        for split, rows in records.items()
    }
    return datasets


if __name__ == "__main__":
    datasets = build_datasets()

    train_df = datasets["train"]
    val_df = datasets["val"]
    test_df = datasets["test"]

    # Salvataggio su disco (CSV)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, df in datasets.items():
        out_path = OUTPUT_DIR / f"{split_name}.csv"
        df.to_csv(out_path, index=False)

    # Report rapido sulla distribuzione dei chunk per split e autore
    for split_name, df in datasets.items():
        print(f"\n=== {split_name.upper()} (totale chunk: {len(df)}) ===")
        if not df.empty:
            print(df["target"].value_counts().sort_index().to_string())
        else:
            print("Nessun chunk trovato.")