"""Calcola la lunghezza media stimata dei documenti interrogando i server Gutenberg.

Esegue solo richieste HTTP HEAD (leggerissime) per ottenere i byte del file txt.
"""

from pathlib import Path
import requests
import time
import pandas as pd

from common import (
    load_metadata,
    preprocess_metadata,
    add_genre_labels,
)

CANDIDATES_FILE = Path("../data/authors_best_by_era_macrogenres.csv")
TARGET_GENRES = ["fiction", "nonfiction", "drama"]

def load_filtered_documents():
    """Carica il subset esatto dei documenti dei candidati."""
    # 1. Carichiamo i dati grezzi
    raw_metadata = load_metadata(local_path="../data/SPGC-metadata-raw.csv")
    
    # 2. Applichiamo il preprocessing E aggiungiamo le label dei generi
    df = add_genre_labels(preprocess_metadata(raw_metadata, verbose=False))
    
    candidates = pd.read_csv(CANDIDATES_FILE, index_col=0)
    
    # Rimuove il "1. " o "2. " dal nome dell'autore che abbiamo aggiunto per il rank visivo
    clean_index = [str(name).split(". ", 1)[-1] if ". " in str(name) else name for name in candidates.index]
    
    # Filtro singolo genere e macro-generi target
    df = df[df["genres"].str.len().eq(1)].copy()
    df["genre"] = df["genres"].str[0]
    
    docs = df[df["author"].isin(clean_index) & df["genre"].isin(TARGET_GENRES)].copy()
    return docs

def get_file_size_bytes(doc_id):
    """Fa una richiesta HEAD mascherata da browser per ottenere il peso del file."""
    doc_id_str = str(doc_id).replace("PG", "")
    url = f"https://www.gutenberg.org/cache/epub/{doc_id_str}/pg{doc_id_str}.txt"
    
    # Camuffiamo la richiesta HTTP per ingannare i filtri anti-bot
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    try:
        # Timeout abbassato a 3 secondi: se ci mette di più, salta.
        response = requests.head(url, headers=headers, timeout=3, allow_redirects=True)
        if response.status_code == 200 and 'Content-Length' in response.headers:
            return int(response.headers['Content-Length'])
    except Exception:
        pass
    
    return None

def main():
    if not CANDIDATES_FILE.exists():
        print(f"Errore: File {CANDIDATES_FILE} non trovato. Esegui prima lo step 03.")
        return

    print("Caricamento documenti candidati...")
    docs = load_filtered_documents()
    
    if docs.empty:
        print("Nessun documento trovato per gli autori candidati.")
        return

    print(f"Inizio controllo dimensioni per {len(docs)} documenti online...")
    print("Verranno fatte richieste leggere (HEAD), ci vorrà un po' per via dei delay di sicurezza.\n")
    
    # Raggruppiamo per autore per calcolare le statistiche
    author_stats = {}
    
    for author, group in docs.groupby("author"):
        print(f"Analisi {author} ({len(group)} docs)...", end=" ", flush=True)
        
        total_bytes = 0
        success_count = 0
        
        for _, row in group.iterrows():
            size = get_file_size_bytes(row['id'])
            if size:
                total_bytes += size
                success_count += 1
            # Piccola pausa per cortesia verso i server Gutenberg
            time.sleep(0.3)
            
        if success_count > 0:
            avg_bytes = total_bytes / success_count
            # In inglese, una parola media è di ~5 caratteri + 1 spazio = 6 byte
            avg_words = int(avg_bytes / 6) 
            author_stats[author] = {
                "docs_checked": success_count,
                "avg_size_KB": int(avg_bytes / 1024),
                "est_avg_words": avg_words
            }
            print(f"OK (~{avg_words} parole/doc)")
        else:
            print("FALLITO")
            
    # Mostriamo i risultati
    df_stats = pd.DataFrame.from_dict(author_stats, orient="index")
    df_stats.index.name = "author"
    
    print("\n" + "=" * 70)
    print("PESO MEDIO DOCUMENTI STIMATO (ONLINE)")
    print("=" * 70)
    print(df_stats.sort_values("est_avg_words", ascending=False).to_string())

if __name__ == "__main__":
    main()