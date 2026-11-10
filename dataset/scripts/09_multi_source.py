"""
Analisi di fattibilità per l'esperimento Multi-Source Domain Generalization.
Questo script legge l'output 'authors_by_genre.csv' generato da 08_gutemberg.py
e filtra gli autori che possiedono documenti in abbastanza generi.

Uso:
    python 09_multisource_analysis.py
    python 09_multisource_analysis.py --test-genre nonfiction --min-test 2 --min-train 3 --min-genres 2
"""
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser(description="Multi-Source Experiment Feasibility Check")
    ap.add_argument("--input", default="analysis_out/authors_by_genre.csv", help="Path to authors_by_genre.csv")
    ap.add_argument("--test-genre", default="nonfiction", help="Target genre for the Test Set")
    ap.add_argument("--min-test", type=int, default=3, help="Minimum documents required in the Test genre")
    ap.add_argument("--min-train", type=int, default=3, help="Minimum documents required in EACH of the other genres")
    ap.add_argument("--min-genres", type=int, default=2, help="Minimum number of OTHER genres required for Training")
    args = ap.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Errore: Il file {input_path} non esiste. Lancia prima 08_gutemberg.py!")
        return

    print("="*60)
    print(f"MULTI-SOURCE FEASIBILITY ANALYSIS")
    print(f"Test Set: {args.test_genre} (min {args.min_test} docs)")
    print(f"Train/Val: At least {args.min_genres} other genres (min {args.min_train} docs each)")
    print("="*60)

    # 1. Carica il dataframe degli autori per genere
    df_authors = pd.read_csv(input_path)
    
    # 2. Trova i candidati validi per il Test Set
    test_mask = (df_authors["genre"] == args.test_genre) & (df_authors["docs"] >= args.min_test)
    test_candidates = df_authors[test_mask]["author"].unique()
    
    print(f"1) Autori con almeno {args.min_test} libri in '{args.test_genre}': {len(test_candidates)}")
    
    # 3. Analizza i generi restanti per questi candidati
    other_genres_df = df_authors[
        (df_authors["author"].isin(test_candidates)) & 
        (df_authors["genre"] != args.test_genre) &
        (df_authors["docs"] >= args.min_train)
    ]
    
    # 4. Conta quanti altri generi copre ciascun autore
    train_genre_counts = other_genres_df.groupby("author").size()
    
    # 5. Applica il filtro finale
    final_authors = train_genre_counts[train_genre_counts >= args.min_genres].index
    
    print(f"2) Autori che superano il filtro multi-genere: {len(final_authors)}")
    
    if len(final_authors) > 0:
        print(f"\nMatrice dei {len(final_authors)} autori sopravvissuti:")
        print("-" * 60)
        final_stats = df_authors[df_authors["author"].isin(final_authors)]
        # Pivot table per vedere la matrice Autori x Generi
        pivot_stats = final_stats.pivot(index="author", columns="genre", values="docs").fillna(0).astype(int)
        
        # 1. Riordiniamo le colonne mettendo il Test Genre (nonfiction) per primo
        other_cols = [c for c in pivot_stats.columns if c != args.test_genre]
        ordered_cols = [args.test_genre] + other_cols
        pivot_stats = pivot_stats[ordered_cols]
        
        # 2. Calcoliamo il totale dei documenti nei generi di addestramento
        pivot_stats["TR-size"] = pivot_stats[other_cols].sum(axis=1)
        
        # 3. Inseriamo una colonna visiva di separazione subito dopo il Test Genre
        pivot_stats.insert(1, "  |  ", "-->")
        pos_totale = len(pivot_stats.columns) - 1
        pivot_stats.insert(pos_totale, "  ||  ", "= ")        
        
        
        print("\nMatrice finale (Test vs Train/Val):")
        print(pivot_stats.to_string())
    else:
        print("\nNessun autore sopravvive a questo filtro. Il dataset SPGC è troppo sparso per questi parametri.")
        print("Suggerimento: prova ad abbassare --min-train o --min-genres.")

if __name__ == "__main__":
    main()