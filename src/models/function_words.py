import pandas as pd
import spacy
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score, classification_report

# 1. Configurazione percorsi
DATA_DIR = Path("data/processed")
RESULTS_FILE = Path("results_svm_function_words.txt")

def main():
    # 2. Caricamento Dataset
    print("Caricamento dei dataset...")
    try:
        train_df = pd.read_csv(DATA_DIR / "train.csv")
        val_df = pd.read_csv(DATA_DIR / "val.csv")
        test_df = pd.read_csv(DATA_DIR / "test.csv")
    except FileNotFoundError as e:
        print(f"Errore: {e}. Assicurati di aver generato i CSV nello step precedente.")
        return

    # Drop di eventuali righe vuote
    train_df = train_df.dropna(subset=['text'])
    val_df = val_df.dropna(subset=['text'])
    test_df = test_df.dropna(subset=['text'])

    # 3. Estrazione Function Words tramite spaCy
    # Utilizziamo le stop words di default di spaCy in inglese, che coprono
    # esaustivamente pronomi, preposizioni, congiunzioni e verbi ausiliari.
    nlp = spacy.blank("en")
    spacy_function_words = list(nlp.Defaults.stop_words)

    # 4. Definizione della Pipeline
    # - CountVectorizer: conta solo le parole presenti nel set di spaCy
    # - Normalizer(norm='l1'): divide il conteggio di ogni parola per il totale delle parole nel chunk
    # - LinearSVC: SVM lineare, computazionalmente molto più efficiente su feature testuali sparse rispetto a SVC(kernel='linear')
    pipeline = Pipeline([
        ('vectorizer', CountVectorizer(vocabulary=spacy_function_words, lowercase=True)),
        ('normalizer', Normalizer(norm='l1')),
        ('svm', LinearSVC(class_weight='balanced', random_state=42, dual="auto"))
    ])

    # 5. Training
    print("Addestramento del modello SVM (train: fiction)...")
    X_train, y_train = train_df['text'], train_df['target']
    pipeline.fit(X_train, y_train)

    # 6. Valutazione
    print("Valutazione sui set di Validation (nonfiction) e Test (drama)...")
    
    splits = {
        "Validation (Nonfiction)": (val_df['text'], val_df['target']),
        "Test (Drama)": (test_df['text'], test_df['target'])
    }

    # 7. Scrittura dei risultati su file
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write("=== RISULTATI SVM CON FUNCTION WORDS (spaCy) ===\n\n")
        f.write(f"Dimensione Vocabolario Function Words: {len(spacy_function_words)}\n")
        f.write(f"Train samples (Fiction): {len(train_df)}\n\n")

        for split_name, (X, y_true) in splits.items():
            if len(X) == 0:
                f.write(f"--- {split_name} ---\nNessun dato presente nello split.\n\n")
                continue
                
            y_pred = pipeline.predict(X)
            
            # Calcolo della Macro Accuracy (Balanced Accuracy)
            # Rappresenta la media delle recall per ogni classe, ideale per dataset sbilanciati
            macro_acc = balanced_accuracy_score(y_true, y_pred)
            report = classification_report(y_true, y_pred, zero_division=0)
            
            # Output su console e su file
            f.write(f"--- {split_name} ---\n")
            f.write(f"Campioni analizzati: {len(X)}\n")
            f.write(f"MACRO ACCURACY (Balanced Accuracy): {macro_acc:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(report)
            f.write("\n" + "="*50 + "\n\n")

    print(f"\nTraining e inferenza completati. Risultati salvati in: {RESULTS_FILE.resolve()}")

if __name__ == "__main__":
    main()