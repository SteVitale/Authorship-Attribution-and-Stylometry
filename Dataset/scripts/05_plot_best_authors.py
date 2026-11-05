"""Genera grafici a barre in pila per i migliori autori di ogni era letteraria."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = Path("../data/authors_best_by_era_macrogenres.csv")
PLOTS_DIR = Path("../plots")

# Colonne di metadati da ignorare quando cerchiamo le colonne dei generi per il plot
METADATA_COLS = ["author", "era", "rank", "total_documents", "tot", "birth_year", "qualifying_genres_count"]

def main():
    if not DATA_FILE.exists():
        print(f"Errore: Il file {DATA_FILE} non esiste. Esegui prima lo step 03.")
        return

    # Carica i risultati
    df = pd.read_csv(DATA_FILE)
    
    # Identifica dinamicamente le colonne dei generi presenti nel CSV
    genres = [col for col in df.columns if col not in METADATA_COLS]
    
    if not genres:
        print("Errore: Nessuna colonna di genere trovata nel CSV.")
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Trova le ere che hanno effettivamente almeno un autore qualificato
    populated_eras = df["era"].dropna().unique()
    
    print(f"Trovate {len(populated_eras)} ere popolate. Generazione grafici...")

    for era in populated_eras:
        # Filtra gli autori per l'era corrente
        era_df = df[df["era"] == era].copy()
        
        # Ordina in modo decrescente per rank così il Rank 1 appare in alto nel grafico
        era_df = era_df.sort_values("rank", ascending=False)
        
        # Imposta l'indice in modo da avere "Rank. Nome Autore" sulle etichette dell'asse Y
        era_df["author_label"] = era_df["rank"].astype(str) + ". " + era_df["author"]
        era_df.set_index("author_label", inplace=True)
        
        # Crea il grafico
        fig, ax = plt.subplots(figsize=(10, max(5, 0.6 * len(era_df))))
        
        era_df[genres].plot(
            kind="barh", 
            stacked=True, 
            ax=ax, 
            width=0.75,
            cmap="tab10" # Palette di colori leggibile
        )
        
        # Formattazione assi e testi
        ax.set_title(f"Top Authors in {era}", fontsize=14, pad=15)
        ax.set_xlabel("Number of Documents", fontsize=11)
        ax.set_ylabel("Author (Ranked)", fontsize=11)
        
        # Sposta la legenda fuori dal grafico per non coprire le barre
        ax.legend(title="Macro-Genres", bbox_to_anchor=(1.02, 1), loc="upper left")
        
        plt.tight_layout()
        
        # Salva il grafico sanitizzando il nome del file
        safe_era_name = str(era).replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus").replace("<", "pre")
        out_file = PLOTS_DIR / f"top_authors_{safe_era_name}.png"
        
        fig.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        
        print(f"- Salvato grafico: {out_file.name}")

    print("\nTutti i grafici sono stati generati con successo!")

if __name__ == "__main__":
    main()