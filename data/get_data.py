import os
import time
import re
import urllib.request
import pandas as pd

def pulisci_testo_gutenberg(testo):
    """Rimuove i lunghi disclaimer legali iniziali e finali di Gutenberg."""
    linee = testo.splitlines()
    inizio_indice = 0
    fine_indice = len(linee)

    for i, linea in enumerate(linee[:2000]):
        if "*** START OF" in linea.upper():
            inizio_indice = i + 1
            break
            
    for i, linea in enumerate(linee[-2000:]):
        reale_i = len(linee) - 2000 + i
        if "*** END OF" in linea.upper():
            fine_indice = reale_i
            break

    return "\n".join(linee[inizio_indice:fine_indice])

def scarica_libri_corretto(file_csv, cartella_output="testi_puliti"):
    print(f"📂 Lettura del file CSV: {file_csv}")
    try:
        df = pd.read_csv(file_csv)
    except Exception as e:
        print(f"❌ Impossibile leggere il file CSV. Controlla il nome. Errore: {e}")
        return

    # Estrae gli ID puliti dalla colonna 'id'
    lista_id = df['id'].dropna().unique()
    lista_id = [int(float(id_libro)) for id_libro in lista_id]
    
    print(f"📋 Trovati {len(lista_id)} libri da scaricare.")

    if not os.path.exists(cartella_output):
        os.makedirs(cartella_output)

    # Configura le intestazioni per simulare un browser reale ed evitare i blocchi dei bot
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

    for i, id_libro in enumerate(lista_id, 1):
        percorso_file = os.path.join(cartella_output, f"{id_libro}.txt")
        
        if os.path.exists(percorso_file):
            print(f"[{i}/{len(lista_id)}] ID {id_libro} già presente. Salto.")
            continue
            
        # L'URL di cache ufficiale stabile approvato da Gutenberg per i testi singoli
        url = f"https://www.gutenberg.org/cache/epub/{id_libro}/pg{id_libro}.txt"
        print(f"[{i}/{len(lista_id)}] Scaricando ID {id_libro}...", end="", flush=True)
        
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as risposta:
                # Legge i byte e decodifica in UTF-8 ignorando errori di caratteri strani
                testo_grezzo = risposta.read().decode('utf-8', errors='ignore')
                
                # Applica la pulizia del testo
                testo_pulito = pulisci_testo_gutenberg(testo_grezzo)
                
                with open(percorso_file, "w", encoding="utf-8") as f:
                    f.write(testo_pulito)
                print(" ✅ SALVATO!")
                
        except Exception as e:
            print(f" ❌ FALLITO (Errore: {e})")
        
        # Pausa di sicurezza di un secondo tra i download
        time.sleep(1.0)

if __name__ == "__main__":
    # IMPOSTA QUI IL NOME DEL TUO FILE CSV REALE
    NOME_FILE_CSV = "documents_export.csv" 
    
    scarica_libri_corretto(NOME_FILE_CSV)
