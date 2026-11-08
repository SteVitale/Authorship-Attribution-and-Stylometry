"""Pipeline definitiva Zero-Noise per la selezione autori, export CSV e download testi.

Esempi di utilizzo (dalla cartella Dataset/scripts):
  1. Solo analisi a schermo (nessun file scritto):
     python 07_build_clean_dataset.py --min-docs 5

  2. Analisi + Esportazione dei CSV puliti (autori + documenti) per Early e Late:
     python 07_build_clean_dataset.py --min-docs 5 --export

  3. Pipeline completa (Analisi + Export CSV + Download testi via mirror pglaf):
     python 07_build_clean_dataset.py --min-docs 5 --export --download
"""

import argparse
from difflib import SequenceMatcher
from pathlib import Path
import re
import time
import unicodedata

import pandas as pd
import requests

from common import (
    add_genre_labels,
    assign_author_era,
    load_metadata,
    preprocess_metadata,
)

DATA_DIR = Path("../data")
TARGET_GENRES = ["fiction", "nonfiction"]

ERAS = {
    "early": "Early Victorian (1830-1880)",
    "late": "Late Victorian/Edwardian (1880-1930)",
}

# ==============================================================================
# 1. FILTRI "ZERO-NOISE" (AUTORI E TITOLI SPURI / ANTOLOGIE / FIGLI / CO-AUTORI)
# ==============================================================================

# Autori esclusi a priori perché prevalentemente curatori/antologisti/traduttori
# o biografi con massicce citazioni di altri autori del corpus.
AUTHOR_BLACKLIST = {
    "Lang, Andrew",            # Curatore dei Fairy Books (scritti/tradotti da vari autori)
    "Paine, Albert Bigelow",   # Biografo/curatore di Mark Twain (forte leakage con Twain)
    "Quiller-Couch, Arthur",   # Curatore di antologie (Oxford Book of English Verse, fiabe tradotte)
    "Jacobs, Joseph",          # Raccoglitore di fiabe popolari/folklore, non narrativa propria
    "Mabie, Hamilton Wright",  # Curatore di serie antologiche ("Famous Stories Every Child Should Know")
}

# Titoli che indicano opere non scritte dall'autore (figli/parenti/curatori),
# raccolte omnibus multi-genere, estratti/ristampe parziali di altri libri,
# traduzioni o opere co-scritte tra due autori candidati.
TITLE_BLACKLIST_RE = re.compile(
    r"(?:"
    r"\bcomplete\b.*?\bworks\b|"
    r"\bcomplete\s+essays\b|"
    r"\bcollected\s+works\b|"
    r"\bselected\s+works\b|"
    r"\bselections\s+from\b|"
    r"\bchoice\s+stories\s+from\b|"
    r"\breprinted\s+from\b|"
    r"\bextracts?\s+from\s+(?!adam's\s+diary)|"  # Salva il romanzo satirico di Twain "Extracts from Adam's Diary"
    r"\(\s*from\s*:|"                            # Scarta estratti espliciti tipo '(From: "True Stories...")'
    r"\bindex\s+to\s+all\b|"
    r"\blinked\s+index\b|"
    r"\bcompiled\s+from\b|"
    r"\bcompiled\s+by\b|"
    r"\bedited\s+by\b|"
    r"\btranslated\s+from\s+(?!the\s+original\s+ms)|"
    r"\btranslated\s+by\b|"
    r"\bretold\s+by\b|"
    r"\badapted\s+by\b|"
    r"\bfairy\s+book\b|"
    r"\bmother\s+goose\b|"
    r"\barabian\s+nights\b|"
    r"\bbiography\s+by\b|"
    r"\bby\s+her\s+(?:son|daughter|husband|sister)\b|"
    r"\bby\s+his\s+(?:son|daughter|wife|brother)\b|"
    r"\bmemoirs?\s+of\s+.*?\s+by\b|"
    r"\bletters\s+and\s+journals\b|"
    r"\bgilded\s+age\b|"                         # Co-scritto da Mark Twain + Charles Dudley Warner
    r"\bwhole\s+history\s+of\s+grandfather's\s+chair\b"  # Raccolta duplicata dei singoli volumi di Grandfather's Chair
    r")",
    re.IGNORECASE,
)

# ==============================================================================
# 2. DEDUPLICAZIONE CHIRURGICA DELLE OPERE (NESSUN VOLUME SPEZZATO O FUSIONE ERRATA)
# ==============================================================================

ROMAN_NUM_RE = re.compile(
    r"\b(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii|xiv|xv|xvi|xvii|xviii|xix|xx)\b"
)
WORD_NUM_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b"
)

# Riconosce indicatori di volume/parte/edizione per pulire la chiave del titolo
VOLUME_EDITION_STRIP_RE = re.compile(
    r"(?:,|\s+—|\s+-|\s+|\()"
    r"(?:complete\b|"
    r"volumes?\s+(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"vol\.?\s*(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"parts?\s+(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"books?\s+(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"(?:first|second|third|fourth)\s+series\b|"
    r"a?\s*new\s+edition\b|revised\s+edition\b|young\s+folks'?\s+edition\b|"
    r"\w+teenth\s+edition\b|(?:second|third|fourth|fifth)\s+edition\b|"
    r"illustrated(?:\s+edition)?\b|annotated\b|the\s+original\s+manuscript\b).*$",
    re.IGNORECASE,
)

# Riconosce se un file specifico è solo un singolo volume/parte staccata
PARTIAL_VOLUME_RE = re.compile(
    r"(?:\bvolumes?\s+(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"\bvol\.?\s*(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"\bparts?\s+(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"\bbooks?\s+(?:[0-9]+|[ivxlcdm]+|one|two|three|four|five|six)\b|"
    r"\b(?:first|second|third|fourth)\s+series\b)",
    re.IGNORECASE,
)
COMPLETE_EDITION_RE = re.compile(r"\bcomplete\b", re.IGNORECASE)


def split_namesakes(df):
    """Separa gli omonimi con anno di nascita diverso in 'Autore (anno)'."""
    df = df.copy()
    df["authoryearofbirth"] = pd.to_numeric(df["authoryearofbirth"], errors="coerce")
    n_years = df.groupby("author")["authoryearofbirth"].transform("nunique")
    year = df["authoryearofbirth"].map(lambda y: "?" if pd.isna(y) else str(int(y)))
    df.loc[n_years > 1, "author"] = df["author"] + " (" + year + ")"
    return df


def clean_work_key(title):
    """Restituisce la chiave canonica dell'opera, senza sottotitoli né numeri di volume."""
    orig = str(title).split("\n")[0].lower()
    orig = unicodedata.normalize("NFKD", orig).encode("ascii", "ignore").decode("ascii")

    t = VOLUME_EDITION_STRIP_RE.sub("", orig)
    t = t.split("\u2014")[0]  # Rimuove tutto dopo em-dash '—'
    t = t.split(":")[0]       # Rimuove il sottotitolo dopo ':'
    t = t.split(";")[0]       # Rimuove il sottotitolo dopo ';' (es. "; or, ...")

    t = re.sub(r"[^a-z0-9]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # Rimuove articoli e prefissi descrittivi ridondanti
    t = re.sub(r"^(?:the|a|an)\s+", "", t)
    t = re.sub(r"^(?:history of|life of|life and times of|story of)\s+", "", t)
    t = re.sub(r"^(?:the|a|an)\s+", "", t)
    t = re.sub(r"\s+or\s+.*$", "", t)
    t = re.sub(r"\s+in\s+prose$", "", t)  # "A Christmas Carol in Prose" -> "christmas carol"
    t = t.strip()

    # Fallback di sicurezza se il titolo era composto solo da parole rimosse
    if not t:
        t = re.sub(r"[^a-z0-9]+", " ", orig).strip()
    return t


def seq_signature(key):
    """Estrae cifre arabe, numeri romani e numeri in parola per impedire fusioni tra Vol I e Vol II o Richard I e III."""
    return (
        re.findall(r"\d+", key),
        ROMAN_NUM_RE.findall(key),
        WORD_NUM_RE.findall(key),
    )


def keys_represent_same_work(k1, k2, thr=0.88):
    """Verifica se due chiavi dello stesso autore rappresentano la stessa opera."""
    if not k1 or not k2:
        return False
    # Mai fondere se hanno numeri arabi, romani o cardinali diversi (es. Richard I vs Richard III)
    if seq_signature(k1) != seq_signature(k2):
        return False
    if k1 == k2:
        return True
    if SequenceMatcher(None, k1, k2).ratio() >= thr:
        return True
    # Gestisce casi come "cleopatra" vs "cleopatra queen of egypt"
    shorter, longer = (k1, k2) if len(k1) <= len(k2) else (k2, k1)
    if len(shorter) >= 7 and longer.startswith(shorter + " "):
        return True
    return False


def assign_clean_work_ids(df):
    """Assegna un work_id univoco a ciascuna opera distinta di un autore."""
    df = df.copy()
    df["work_key"] = df["title"].apply(clean_work_key)
    reps = {}
    work_ids = []
    for author, key in zip(df["author"], df["work_key"]):
        author_keys = reps.setdefault(author, [])
        for existing_key in author_keys:
            if keys_represent_same_work(key, existing_key):
                canonical_key = existing_key
                break
        else:
            author_keys.append(key)
            canonical_key = key
        work_ids.append(f"{author}|{canonical_key}")
    df["work_id"] = work_ids
    return df


def select_best_edition_per_work(df):
    """Mantiene 1 solo file per opera:
    Priorità 1 (tier 2): Edizione 'Complete'
    Priorità 2 (tier 1): Volume singolo integro (non 'Vol. 1', 'Part 2', ecc.)
    Priorità 3 (tier 0): Volume parziale (solo se non esiste edizione integra), ordinato per download.
    """
    df = df.copy()
    is_complete = df["title"].str.contains(COMPLETE_EDITION_RE, na=False)
    is_partial = df["title"].str.contains(PARTIAL_VOLUME_RE, na=False) & ~is_complete

    df["edition_tier"] = 1
    df.loc[is_complete, "edition_tier"] = 2
    df.loc[is_partial, "edition_tier"] = 0

    df = df.sort_values(["edition_tier", "downloads"], ascending=[False, False])
    deduped = df.drop_duplicates(subset="work_id", keep="first").copy()
    return deduped.drop(columns=["edition_tier"])


# ==============================================================================
# 3. MOTORE DI DOWNLOAD (IDENTICO ALLA LOGICA FUNZIONANTE DI 05_download_...)
# ==============================================================================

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


def download_era_corpus(docs_df, era_key):
    """Scarica tutti i documenti selezionati per una specifica era nella struttura per BERT."""
    output_dir = DATA_DIR / f"texts_{era_key}_victorian"
    total = len(docs_df)
    n_authors = docs_df["author"].nunique()

    print(f"\n" + "=" * 80)
    print(f"AVVIO DOWNLOAD [{era_key.upper()}]: {total} documenti ({n_authors} autori) -> {output_dir}")
    print("=" * 80)

    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36"
    })

    downloaded = 0
    skipped = 0
    failed = []

    for (rank, author), group in docs_df.groupby(["author_rank", "author"], sort=True):
        author_dir = output_dir / f"{int(rank):02d}_{sanitize_filename(author)}"
        author_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{int(rank):02d}/{n_authors:02d}] {author} ({len(group)} documenti)")

        for _, row in group.iterrows():
            doc_id = str(row["id"])
            if not doc_id.startswith("PG"):
                doc_id = f"PG{doc_id}"
            genre = str(row["genre"])
            dest_file = author_dir / f"{genre}_{doc_id}.txt"

            if dest_file.exists() and dest_file.stat().st_size > 500:
                skipped += 1
                print(f"  [GIA' PRESENTE] {doc_id:<8} ({genre})")
                continue

            ok, _ = download_single_book(session, doc_id, dest_file)
            if ok:
                downloaded += 1
                size_kb = dest_file.stat().st_size // 1024
                print(f"  [OK] {doc_id:<8} | {genre:<10} | {size_kb:>5} KB | {str(row['title'])[:45]}")
            else:
                failed.append({
                    "era": era_key,
                    "author_rank": rank,
                    "author": author,
                    "id": doc_id,
                    "genre": genre,
                    "title": row["title"],
                })
                print(f"  [FALLITO] {doc_id:<8} | {genre:<10} | {str(row['title'])[:45]}")

            time.sleep(0.15)

    print("\n" + "=" * 80)
    print(f"RIEPILOGO DOWNLOAD [{era_key.upper()}]")
    print("=" * 80)
    print(f"Totale previsti         : {total}")
    print(f"Scaricati con successo  : {downloaded}")
    print(f"Gia' presenti (saltati) : {skipped}")
    print(f"Falliti                 : {len(failed)}")
    print("=" * 80)

    if failed:
        fail_path = DATA_DIR / f"failed_{era_key}_victorian_downloads.csv"
        pd.DataFrame(failed).to_csv(fail_path, index=False)
        print(f"Lista dei file non trovati salvata in: {fail_path}")


# ==============================================================================
# 4. SELEZIONE AUTORI E REPORT PER ERA
# ==============================================================================

def process_single_era(df_clean, era_key, min_docs, top_n, do_export, do_download):
    era_label = ERAS[era_key]
    era_df = df_clean[df_clean["era"] == era_label].copy()

    # Deduplicazione per opera (1 opera = 1 solo documento)
    era_with_ids = assign_clean_work_ids(era_df)
    works = select_best_edition_per_work(era_with_ids)

    # Tabella Autore x Genere
    table = (
        works.pivot_table(
            index="author",
            columns="genre",
            values="id",
            aggfunc="nunique",
            fill_value=0,
        )
        .reindex(columns=TARGET_GENRES, fill_value=0)
    )

    # Informazioni aggiuntive per il ranking (anno di nascita e download medi/totali)
    author_meta = (
        works.groupby("author")
        .agg(
            birth_year=("birth_year", "first"),
            total_downloads=("downloads", "sum"),
        )
    )
    table = table.join(author_meta, how="inner")
    table["birth_year"] = table["birth_year"].astype(int)
    table["min_genre_docs"] = table[TARGET_GENRES].min(axis=1)
    table["total_docs"] = table[TARGET_GENRES].sum(axis=1)

    # Filtra gli autori con almeno --min-docs opere distinte in CIASCUN genere
    qualified = table[(table["fiction"] >= min_docs) & (table["nonfiction"] >= min_docs)].copy()

    # Ordina premiando la solidità nel genere minoritario (min_genre_docs),
    # poi il numero totale di opere, infine la popolarità (downloads)
    qualified = qualified.sort_values(
        ["min_genre_docs", "total_docs", "total_downloads"],
        ascending=[False, False, False],
    )

    selected_authors_df = qualified.head(top_n).copy()
    selected_authors_df["author_rank"] = range(1, len(selected_authors_df) + 1)

    # Filtra i documenti appartenenti ai Top-N autori selezionati
    rank_map = selected_authors_df["author_rank"].to_dict()
    selected_docs = works[works["author"].isin(selected_authors_df.index)].copy()
    selected_docs["author_rank"] = selected_docs["author"].map(rank_map)
    selected_docs["clean_id"] = selected_docs["id"].astype(str).str.replace("PG", "", regex=False)
    selected_docs["gutenberg_url"] = "https://www.gutenberg.org/ebooks/" + selected_docs["clean_id"]

    selected_docs = selected_docs.sort_values(
        ["author_rank", "genre", "downloads"],
        ascending=[True, True, False],
    )

    # Stampa riepilogo a schermo
    print("\n" + "#" * 88)
    print(f" ERA: {era_label.upper()}  |  Criterio: >= {min_docs} opere in fiction & nonfiction")
    print("#" * 88)
    print(f"File grezzi single-genre nell'era : {len(era_df)}")
    print(f"Opere uniche dopo deduplicazione  : {len(works)} (rimossi {len(era_df) - len(works)} doppioni/volumi)")
    print(f"Autori qualificati (>= {min_docs}/genere) : {len(qualified)} -> Selezionati Top {len(selected_authors_df)}")
    print("-" * 88)

    display_cols = ["author_rank", "fiction", "nonfiction", "total_docs", "birth_year", "total_downloads"]
    print(selected_authors_df[display_cols].to_string())
    print("-" * 88)
    print(
        f"TOTALE DOCUMENTI PULITI [{era_key.upper()}]: {len(selected_docs)} "
        f"(Fiction: {int(selected_authors_df['fiction'].sum())}, "
        f"Nonfiction: {int(selected_authors_df['nonfiction'].sum())})"
    )

    if do_export:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        authors_csv = DATA_DIR / f"clean_authors_{era_key}_victorian.csv"
        docs_csv = DATA_DIR / f"clean_docs_{era_key}_victorian.csv"

        selected_authors_df.to_csv(authors_csv, encoding="utf-8-sig")

        doc_cols = [
            "author_rank",
            "author",
            "birth_year",
            "era",
            "genre",
            "id",
            "clean_id",
            "work_id",
            "title",
            "downloads",
            "subjects_list",
            "gutenberg_url",
        ]
        selected_docs[doc_cols].to_csv(docs_csv, index=False, encoding="utf-8-sig")
        print(f"\n[EXPORT COMPLETATO - {era_key.upper()}]")
        print(f"  -> Tabella Autori    : {authors_csv}")
        print(f"  -> Tabella Documenti : {docs_csv} ({len(selected_docs)} record)")

    if do_download:
        download_era_corpus(selected_docs, era_key)


def main():
    parser = argparse.ArgumentParser(
        description="Selezione rigorosa autori/opere (Zero-Noise), export CSV e download testi."
    )
    # I 3 argomenti principali richiesti
    parser.add_argument(
        "--min-docs",
        type=int,
        default=5,
        help="Numero minimo di opere distinte richieste per OGNI genere (default: 5).",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Esporta i CSV definitivi degli autori e dei documenti in ../data/.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Scarica fisicamente i file .txt dei documenti selezionati usando i mirror pglaf.",
    )
    # Argomenti opzionali di controllo fine
    parser.add_argument(
        "--era",
        choices=["early", "late", "both"],
        default="both",
        help="Quale era elaborare: 'early', 'late' o 'both' (default: both).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="Numero massimo di migliori autori da mantenere per era (default: 15).",
    )
    args = parser.parse_args()

    # 1. Caricamento metadati e separazione omonimi per anno di nascita
    raw = split_namesakes(load_metadata())
    df = add_genre_labels(preprocess_metadata(raw, verbose=False))
    df = assign_author_era(df)

    # 2. Mantiene rigorosamente solo i documenti single-genre appartenenti a fiction o nonfiction
    single = df[df["genres"].str.len().eq(1)].copy()
    single["genre"] = single["genres"].str[0]
    single = single[single["genre"].isin(TARGET_GENRES)].copy()

    # 3. Applica i filtri Zero-Noise su autori e titoli spuri/omnibus/figli/curatori
    before_filter = len(single)
    mask_author_ok = ~single["author"].isin(AUTHOR_BLACKLIST)
    mask_title_ok = ~single["title"].str.contains(TITLE_BLACKLIST_RE, na=False)
    clean_single = single[mask_author_ok & mask_title_ok].copy()

    print(
        f"\n[FILTRO ZERO-NOISE] Documenti single-genre (fiction/nonfiction): {before_filter} "
        f"-> {len(clean_single)} (rimossi {before_filter - len(clean_single)} titoli/autori spuri)"
    )

    eras_to_run = ["early", "late"] if args.era == "both" else [args.era]
    for era_key in eras_to_run:
        process_single_era(
            clean_single,
            era_key=era_key,
            min_docs=args.min_docs,
            top_n=args.top_n,
            do_export=args.export,
            do_download=args.download,
        )


if __name__ == "__main__":
    main()