import os
import gutenbergpy.textget
import pandas as pd

def scarica_da_metadati(file_metadati, colonna_id, cartella_output="libri_scaricati"):
    """Scarica i libri puliti di Project Gutenberg partendo da un file di metadati.
    
    Supporta file .csv o .xlsx (Excel).
    """
    # 1. Carica il file di metadati in base all'estensione
    print(f"Caricamento del file di metadati: {file_metadati}...")
    if file_metadati.endswith('.csv'):
        df = pd.read_csv(file_metadati)
    elif file_metadati.endswith('.xlsx') or file_metadati.endswith('.xls'):
        df = pd.read_excel(file_metadati)
    else:
        raise ValueError("Il file deve essere un .csv o un .xlsx (Excel)")
    
    # Verifica che la colonna indicata esista
    if colonna_id not in df.columns:
        raise KeyError(f"La colonna '{colonna_id}' non esiste nel file. Colonne disponibili: {list(df.columns)}")
    
    # Estrae gli ID rimuovendo i duplicati e i valori vuoti
    lista_id = df[colonna_id].dropna().unique()
    # Converte in interi (gli ID di Gutenberg sono numeri)
    lista_id = [int(float(id_libro)) for id_libro in lista_id]
    
    print(f"Trovati {len(lista_id)} libri unici da scaricare.")
    
    # Crea la cartella di destinazione se non esiste
    if not os.path.exists(cartella_output):
        os.makedirs(cartella_output)
        
    # 2. Avvia il ciclo di download automatico
    for i, id_libro in enumerate(lista_id, 1):
        percorso_file = os.path.join(cartella_output, f"{id_libro}.txt")
        
        # Salta il download se il libro è già stato scaricato in una sessione precedente
        if os.path.exists(percorso_file):
            print(f"[{i}/{len(lista_id)}] Libro ID {id_libro} già presente. Salto.")
            continue
            
        print(f"[{i}/{len(lista_id)}] Download e pulizia del libro ID {id_libro}...")
        try:
            # gutenbergpy scarica il file compresso in memoria e lo pulisce dai testi legali
            raw_text = gutenbergpy.textget.get_text_by_id(id_libro)
            
            # Converte il testo da byte a stringa (UTF-8)
            clean_text = gutenbergpy.textget.strip_headers(raw_text).decode('utf-8', errors='ignore')
            
            # Salva il file pulito sul PC
            with open(percorso_file, "w", encoding="utf-8") as f:
                f.write(clean_text)
            print(f"  ✅ Salvato!")
            
        except Exception as e:
            print(f"  ❌ Errore durante il download del libro ID {id_libro}: {e}")

if __name__ == "__main__":
    # --- CONFIGURA QUESTI TRE VALORI ---
    NOME_FILE_METADATI = "authors_best_by_era_macrogenres.csv"  # Metti il nome del tuo file (es. "libri.csv" o "dati.xlsx")
    NOME_COLONNA_ID = "id"                      # Sostituisci con il nome esatto della colonna che contiene gli ID numerici
    CARTELLA_DI_DESTINAZIONE = "testi_puliti"   # La cartella dove verranno salvati i file .txt
    # -----------------------------------
    
    scarica_da_metadati(NOME_FILE_METADATI, NOME_COLONNA_ID, CARTELLA_DI_DESTINAZIONE)
    print("\n🎉 Procedura completata!")
