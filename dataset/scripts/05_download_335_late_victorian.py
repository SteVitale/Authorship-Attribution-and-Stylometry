"""Individua ed effettua il download diretto dei 335 testi (Late Victorian/Edwardian, 12 autori, 3 generi)."""

from pathlib import Path
import time
import re
import pandas as pd
import requests

from common import (
    add_genre_labels,
    load_metadata,
    preprocess_metadata,
)

DATA_DIR = Path("../data")
DOCS_CSV = DATA_DIR / "late_victorian_12_authors_docs.csv"
OUTPUT_DIR = DATA_DIR / "texts_late_victorian"

TARGET_AUTHORS = [
    "London, Jack",
    "Galsworthy, John",
    "Shaw, Bernard",
    "Bangs, John Kendrick",
    "Bennett, Arnold",
    "Jerome, Jerome K. (Jerome Klapka)",
    "Maugham, W. Somerset (William Somerset)",
    "Strindberg, August",
    "Yeats, W. B. (William Butler)",
    "Wilde, Oscar",
    "Tagore, Rabindranath",
    "Milne, A. A. (Alan Alexander)",
]

TARGET_GENRES = ["fiction", "drama", "nonfiction"]


def build_exact_335_list():
    """Genera (o carica) la lista esatta dei 335 documenti e verifica i conteggi."""
    if DOCS_CSV.exists():
        docs = pd.read_csv(DOCS_CSV)
        if len(docs) == 335:
            print(f"Caricata lista esistente da {DOCS_CSV} ({len(docs)} documenti).")
            return docs

    print("Estrazione dei 335 documenti dai metadati in corso...")
    df = add_genre_labels(preprocess_metadata(load_metadata(), verbose=False))

    single = df[df["genres"].str.len().eq(1)].copy()
    single["genre"] = single["genres"].str[0]

    subset = single[
        single["author"].isin(TARGET_AUTHORS)
        & single["genre"].isin(TARGET_GENRES)
    ].copy()

    author_order = {name: i for i, name in enumerate(TARGET_AUTHORS, start=1)}
    subset["author_rank"] = subset["author"].map(author_order)
    subset["clean_id"] = subset["id"].astype(str).str.replace("PG", "", regex=False)
    subset["gutenberg_url"] = "https://www.gutenberg.org/ebooks/" + subset["clean_id"]

    subset = subset.sort_values(
        ["author_rank", "genre", "downloads"],
        ascending=[True, True, False],
    )

    cols = [
        "author_rank",
        "author",
        "genre",
        "id",
        "clean_id",
        "title",
        "downloads",
        "subjects_list",
        "gutenberg_url",
    ]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subset[cols].to_csv(DOCS_CSV, index=False, encoding="utf-8-sig")
    print(f"Lista salvata in {DOCS_CSV}: {len(subset)} documenti trovati.")
    return subset[cols]


def get_candidate_urls(doc_id):
    """Restituisce gli URL dei mirror ufficiali (senza rate-limit/captcha) e i fallback diretti."""
    num_str = str(doc_id).upper().replace("PG", "").strip()
    if len(num_str) == 1:
        tree_path = f"0/{num_str}"
    else:
        tree_path = "/".join(list(num_str[:-1])) + f"/{num_str}"

    aleph_base = f"https://aleph.pglaf.org/{tree_path}"
    gutenberg_mirror = f"https://gutenberg.pglaf.org/{tree_path}"

    return [
        f"{aleph_base}/{num_str}-0.txt",
        f"{aleph_base}/{num_str}-8.txt",
        f"{aleph_base}/{num_str}.txt",
        f"{gutenberg_mirror}/{num_str}-0.txt",
        f"{gutenberg_mirror}/{num_str}-8.txt",
        f"{gutenberg_mirror}/{num_str}.txt",
        f"https://www.gutenberg.org/cache/epub/{num_str}/pg{num_str}.txt",
        f"https://www.gutenberg.org/files/{num_str}/{num_str}-0.txt",
        f"https://www.gutenberg.org/files/{num_str}/{num_str}.txt",
    ]


def sanitize_filename(name):
    """Pulisce il nome dell'autore per creare cartelle valide su Linux/Windows."""
    return re.sub(r'[<>:"/\\|?*]', "_", str(name)).strip()


def download_single_book(session, doc_id, dest_path):
    """Prova tutti gli URL candidati finché non scarica un vero file di testo valido."""
    for url in get_candidate_urls(doc_id):
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code == 200:
                ctype = resp.headers.get("Content-Type", "").lower()
                # Scarta eventuali pagine HTML di errore mascherate da 200 OK
                if "text/html" in ctype or resp.text.lstrip().startswith(("<!DOCTYPE", "<html")):
                    continue
                if len(resp.content) < 500:
                    continue

                encoding = "utf-8" if ("-0.txt" in url or "pg" in url) else "latin-1"
                text = resp.content.decode(encoding, errors="replace")
                dest_path.write_text(text, encoding="utf-8")
                return True, url
        except requests.RequestException:
            continue
    return False, None


def main():
    docs = build_exact_335_list()
    total = len(docs)
    print(f"\nAvvio download di {total} documenti in: {OUTPUT_DIR}\n" + "=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36"
    })

    downloaded = 0
    skipped = 0
    failed = []

    for (rank, author), group in docs.groupby(["author_rank", "author"], sort=True):
        author_dir = OUTPUT_DIR / f"{int(rank):02d}_{sanitize_filename(author)}"
        author_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{int(rank):02d}/12] {author} ({len(group)} documenti)")

        for _, row in group.iterrows():
            doc_id = str(row["id"])
            if not doc_id.startswith("PG"):
                doc_id = f"PG{doc_id}"
            genre = str(row["genre"])
            dest_file = author_dir / f"{genre}_{doc_id}.txt"

            if dest_file.exists() and dest_file.stat().st_size > 500:
                skipped += 1
                print(f"  [GIA' PRESENTE] {doc_id} ({genre})")
                continue

            ok, used_url = download_single_book(session, doc_id, dest_file)
            if ok:
                downloaded += 1
                size_kb = dest_file.stat().st_size // 1024
                print(f"  [OK] {doc_id:<8} | {genre:<10} | {size_kb:>5} KB | {str(row['title'])[:40]}")
            else:
                failed.append({
                    "author": author,
                    "id": doc_id,
                    "genre": genre,
                    "title": row["title"],
                })
                print(f"  [FALLITO] {doc_id:<8} | {genre:<10} | {str(row['title'])[:40]}")

            time.sleep(0.15)

    print("\n" + "=" * 75)
    print("RIEPILOGO DOWNLOAD (335 DOCUMENTI LATE VICTORIAN / EDWARDIAN)")
    print("=" * 75)
    print(f"Totale previsti         : {total}")
    print(f"Scaricati con successo  : {downloaded}")
    print(f"Gia' presenti (saltati) : {skipped}")
    print(f"Falliti                 : {len(failed)}")
    print("=" * 75)

    if failed:
        fail_path = DATA_DIR / "failed_late_victorian_downloads.csv"
        pd.DataFrame(failed).to_csv(fail_path, index=False)
        print(f"Lista dei file non trovati salvata in: {fail_path}")


if __name__ == "__main__":
    main()
