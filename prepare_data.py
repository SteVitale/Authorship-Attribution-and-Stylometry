import random
import re
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
PROCESSED_DIR = Path("data/processed")
CHUNK_SIZE = 510
RANDOM_SEED = 42

SELECTED_AUTHORS = {
    "01_London, Jack",
    "04_Bangs, John Kendrick",
    "05_Bennett, Arnold",
    "06_Jerome, Jerome K. (Jerome Klapka)",
}

GENRES = ["fiction", "nonfiction", "drama"]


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


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, drop_last: bool = True) -> list[str]:
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    if drop_last and chunks and len(chunks[-1]) < chunk_size:
        chunks.pop()
    return chunks


def load_all_chunks(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Carica tutti i libri degli autori selezionati e restituisce un DataFrame unico."""
    rows = []
    for author_dir in sorted(data_dir.iterdir()):
        if not author_dir.is_dir() or author_dir.name not in SELECTED_AUTHORS:
            continue

        author_id = int(author_dir.name.split("_", 1)[0])

        for book_path in sorted(author_dir.glob("*.txt")):
            parts = book_path.stem.split("_", 1)
            if len(parts) < 2:
                continue

            genre, doc_id = parts[0].lower(), parts[1]
            if genre not in GENRES:
                continue

            text = normalize_whitespace(read_text_file(book_path))
            for chunk in chunk_text(text):
                rows.append(
                    {
                        "text": chunk,
                        "target": author_id,
                        "genre": genre,
                        "doc_id": doc_id,
                    }
                )

    return pd.DataFrame(rows)


def build_cross_genre_splits(df: pd.DataFrame, out_dir: Path) -> None:
    """Train su fiction, Validation su nonfiction, Test su drama."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = {"train": "fiction", "val": "nonfiction", "test": "drama"}

    for split_name, genre in mapping.items():
        split_df = df[df["genre"] == genre][["text", "target"]].reset_index(drop=True)
        split_df.to_csv(out_dir / f"{split_name}.csv", index=False)
        print(f"[CROSS-GENRE] {split_name:5s} ({genre:10s}) -> {len(split_df)} chunk")


def build_in_genre_splits(df: pd.DataFrame, out_base_dir: Path, seed: int = RANDOM_SEED) -> None:
    """
    Per ogni genere crea train (70%), val (15%), test (15%).
    Divide a livello di documento (doc_id) se l'autore ha >= 3 libri in quel genere,
    altrimenti divide in blocchi contigui di chunk per garantire la presenza in tutti gli split.
    """
    rng = random.Random(seed)

    for genre in GENRES:
        genre_dir = out_base_dir / genre
        genre_dir.mkdir(parents=True, exist_ok=True)
        genre_df = df[df["genre"] == genre]

        splits: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}

        for author_id, author_df in genre_df.groupby("target"):
            doc_ids = sorted(author_df["doc_id"].unique().tolist())

            if len(doc_ids) >= 3:
                rng.shuffle(doc_ids)
                n_docs = len(doc_ids)
                n_train = max(1, int(round(0.70 * n_docs)))
                n_val = max(1, int(round(0.15 * n_docs)))
                if n_train + n_val >= n_docs:
                    n_train = n_docs - 2
                    n_val = 1

                train_docs = set(doc_ids[:n_train])
                val_docs = set(doc_ids[n_train : n_train + n_val])
                test_docs = set(doc_ids[n_train + n_val :])

                splits["train"].append(author_df[author_df["doc_id"].isin(train_docs)])
                splits["val"].append(author_df[author_df["doc_id"].isin(val_docs)])
                splits["test"].append(author_df[author_df["doc_id"].isin(test_docs)])
            else:
                n_chunks = len(author_df)
                i_train = int(0.70 * n_chunks)
                i_val = int(0.85 * n_chunks)

                splits["train"].append(author_df.iloc[:i_train])
                splits["val"].append(author_df.iloc[i_train:i_val])
                splits["test"].append(author_df.iloc[i_val:])

        for split_name in ["train", "val", "test"]:
            split_df = (
                pd.concat(splits[split_name], ignore_index=True)[["text", "target"]]
                if splits[split_name]
                else pd.DataFrame(columns=["text", "target"])
            )
            split_df.to_csv(genre_dir / f"{split_name}.csv", index=False)
            print(f"[IN-GENRE | {genre:10s}] {split_name:5s} -> {len(split_df)} chunk")


if __name__ == "__main__":
    full_df = load_all_chunks(DATA_DIR)
    build_cross_genre_splits(full_df, PROCESSED_DIR / "cross_genre")
    print("-" * 55)
    build_in_genre_splits(full_df, PROCESSED_DIR / "in_genre")