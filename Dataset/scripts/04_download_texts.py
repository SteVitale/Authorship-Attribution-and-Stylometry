"""Scarica i documenti in modo stabile usando RSYNC (metodo SPGC)."""

import os
import subprocess
from pathlib import Path
import pandas as pd

from common import parse_metadata

TEXTS_DIR = Path("../data/texts")
METADATA_FILE = Path("../data/metadata_preprocessed.csv")
CANDIDATES_FILE = Path("../data/authors_candidates.csv")

def load_and_filter_documents():
    df = pd.read_csv(METADATA_FILE)
    candidates = pd.read_csv(CANDIDATES_FILE, index_col=0)
    
    if "genres" in df.columns:
        df["genres"] = df["genres"].apply(parse_metadata)
        
    names = candidates.index.astype(str).tolist()
    return df[df["author"].isin(names) & df["genres"].apply(lambda x: len(x) == 1)].copy()

def get_gutenberg_rsync_path(doc_id):
    """
    Ricostruisce la struttura delle cartelle del server rsync di Gutenberg.
    Esempio: ID 12345 -> 1/2/3/4/12345/
    """
    doc_id_str = str(doc_id).replace("PG", "")
    if len(doc_id_str) == 1:
        return f"0/{doc_id_str}/"
    
    # Prende tutte le cifre tranne l'ultima, separate da slash
    path_parts = "/".join(list(doc_id_str[:-1]))
    return f"{path_parts}/{doc_id_str}/"

def main():
    docs = load_and_filter_documents()
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Preparazione al download di {len(docs)} documenti via RSYNC...\n")
    
    # 1. Creiamo una lista di file da far processare in blocco a rsync
    # (è molto più veloce fare una chiamata unica invece di mille chiamate singole)
    file_list_path = TEXTS_DIR / "rsync_includes.txt"
    include_rules = []
    
    # Mappatura per poi spostare i file nelle cartelle giuste (Autore/Genere)
    doc_mapping = {}

    for _, row in docs.iterrows():
        author = str(row['author']).replace("/", "_")
        genre = row['genres'][0] if isinstance(row['genres'], list) else str(row['genres'])
        doc_id = str(row['id']).replace('PG', "")
        
        # Gutenberg di solito salva i file in vari formati. Chiediamo quelli txt
        rsync_dir = get_gutenberg_rsync_path(doc_id)
        
        # Aggiungiamo i file txt e utf8
        include_rules.append(f"+ {rsync_dir}{doc_id}.txt")
        include_rules.append(f"+ {rsync_dir}{doc_id}-8.txt") # formato utf8 frequente
        include_rules.append(f"+ {rsync_dir}{doc_id}-0.txt") # formato moderno utf8
        
        # Prepariamo le cartelle finali
        out_dir = TEXTS_DIR / author / genre
        out_dir.mkdir(parents=True, exist_ok=True)
        doc_mapping[doc_id] = out_dir
        
    # Escludiamo tutto il resto
    include_rules.append("- *")
    
    with open(file_list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(include_rules))
        
    # 2. Eseguiamo il comando rsync (lo stesso endpoint usato da SPGC)
    mirror_dir = TEXTS_DIR / "raw_mirror"
    mirror_dir.mkdir(exist_ok=True)
    
    rsync_cmd = [
        "rsync", "-avm", 
        "--include-from=" + str(file_list_path),
        "aleph.gutenberg.org::gutenberg",
        str(mirror_dir)
    ]
    
    print("Avvio RSYNC (potrebbe impiegare qualche minuto senza stampare nulla)...")
    subprocess.run(rsync_cmd)
    
    print("\nDownload completato! Spostamento dei file nelle cartelle Autore/Genere...")
    
    # 3. Riorganizziamo i file scaricati nelle tue cartelle specifiche
    for root, dirs, files in os.walk(mirror_dir):
        for file in files:
            if file.endswith(".txt"):
                # estrai l'id dal nome del file (es: 1234-8.txt -> 1234)
                doc_id = file.split("-")[0].replace(".txt", "")
                
                if doc_id in doc_mapping:
                    dest_folder = doc_mapping[doc_id]
                    src_path = Path(root) / file
                    dest_path = dest_folder / f"{doc_id}.txt"
                    
                    # Copia solo se non esiste (magari abbiamo preso sia il -8 che il base)
                    if not dest_path.exists():
                        src_path.replace(dest_path)

    print(f"Finito. I file finali sono in: {TEXTS_DIR.resolve()}")

if __name__ == "__main__":
    main()