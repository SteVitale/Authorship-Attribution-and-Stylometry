# Resoconto: first try con BERT frozen + MLP

Progetto HLT, topic 12 (*Authorship Attribution and Stylometry*). Primo tentativo: 12 autori, 3 generi (`drama`, `fiction`, `nonfiction`), 335 documenti Project Gutenberg.

> **Stato:** tutti i numeri sono di **validazione** (cross-validation sui soli documenti di training). Il test set non è stato toccato (`run_test=False`). Le conclusioni sono quindi ipotesi da confermare, non risultati finali.

## 1. Come è fatta la pipeline

```
testi .txt → pulizia → split sui DOCUMENTI → chunking → BERT frozen (cache) → MLP → media delle probabilità per documento
```

| Fase | Cosa fa |
| :-- | :-- |
| Pulizia | Toglie header/footer Gutenberg (marker START/END, riga "Produced by", riga finale "End of ...") e il nome dell'autore dai suoi libri. Nient'altro. |
| Split | Sempre **a livello di documento, prima del chunking**: i chunk di un libro non finiscono mai in due insiemi diversi. |
| Chunking | Token non sovrapposti, `chunk_size` ∈ {128, 256, 510}; una coda corta (< metà chunk) viene scartata. |
| Encoder | `bert-base-cased` frozen, mean pooling (senza `[CLS]`/`[SEP]`/padding), fp16 su GPU. Embedding in cache, un file per chunk size. |
| Features | Standardizzazione dentro il modello; opzionale centratura per genere (`center_by_genre`); `layers` configurabile (default 6-9). |
| Classificatore | MLP su embedding da 768 dim; pesi dei campioni: ogni autore pesa uguale, e dentro l'autore ogni genere. |
| Training | AdamW, early stopping sulla loss di validazione (pazienza 6), dati sulla GPU con batching manuale. |
| Ricerca | Coarse (20 trial casuali) → fine (griglia attorno ai migliori 3, max 30 trial). Selezione sulla val-loss pesata. |
| Predizione | Probabilità dei chunk mediate per documento; metrica principale: macro-F1 a livello documento. |
| Modello finale | (solo con `run_test=True`) ensemble di 5 MLP su tutto il training, per le epoche medie trovate dall'early stopping. |

## 2. Come è gestito il cross-genere

Con `split_mode="cross_genre"` e `test_genre=None` girano 3 esperimenti: a turno un genere è il **test set bloccato**, gli altri due sono training. La validazione dentro il training cambia a seconda di `cv_mode`.

### `cv_mode="logo"` (leave-one-genre-out, 2 fold)

Ogni fold addestra su **un** genere e valida sull'**altro**. Misura quindi direttamente la generalizzazione a un genere mai visto.

| Esperimento | Test (bloccato) | Fold 1 (TR → VL) | Fold 2 (TR → VL) |
| :-- | :-- | :-- | :-- |
| `test_drama` | drama (113 doc) | fiction → nonfiction | nonfiction → fiction |
| `test_fiction` | fiction (174 doc) | drama → nonfiction | nonfiction → drama |
| `test_nonfiction` | nonfiction (48 doc) | drama → fiction | fiction → drama |

### `cv_mode="stratified"` (5 fold casuali)

I due generi di training vengono **mescolati** e divisi in 5 fold, stratificati per autore (sempre a livello di documento). Ogni fold addestra su ~80% dei libri di *entrambi* i generi e valida sul 20% rimanente, anch'esso di entrambi i generi.

**Differenza concettuale.** In `logo` la validazione è cross-genere. In `stratified` no: i libri di validazione sono nuovi, ma i loro generi sono già stati visti in training. Misura quindi la generalizzazione a **libri nuovi dello stesso genere**, non a generi nuovi.

## 3. Risultati (validazione)

Valori del miglior trial per ciascun esperimento. Il caso casuale è 1/12 ≈ 0,08 di accuracy e ln 12 ≈ 2,48 di loss.

| Test genre | CV mode | Val-loss | Doc macro-F1 (± std tra fold) | Doc accuracy | Chunk macro-F1 | Epoche (early stop) |
| :-- | :-- | --: | --: | --: | --: | --: |
| drama | logo | 1,440 | 0,711 ± 0,181 | 0,771 | 0,475 | 17 |
| fiction | logo | 1,950 | 0,509 ± 0,089 | 0,514 | 0,294 | 8 |
| nonfiction | logo | 1,809 | 0,535 ± 0,127 | 0,560 | 0,320 | 10 |
| drama | stratified | 0,551 | 0,971 ± 0,015 | 0,978 | 0,816 | 39 |
| fiction | stratified | 0,742 | 0,979 ± 0,025 | 0,981 | 0,753 | 41 |
| nonfiction | stratified | 0,571 | 0,964 ± 0,034 | 0,972 | 0,816 | 40 |

Iperparametri scelti: in tutti i 6 casi `chunk_size=510`, `dropout=0.5`, `lr=1e-4`, 1-2 strati nascosti da 128-512 unità (`weight_decay` 1e-4 o 1e-2).

## 4. Cosa è andato bene

- **La pipeline funziona end-to-end**, senza crash, con ricerca coarse-to-fine e cache degli embedding.
- **Gli embedding contengono informazione d'autore.** Su libri nuovi dello stesso genere si arriva a doc F1 ≈ 0,96-0,98 contro lo 0,08 del caso.
- **L'aggregazione per documento paga molto.** Passando da chunk a documento la macro-F1 cresce di circa +0,2 (logo) e +0,15/0,2 (stratified).
- **Chunk più lunghi sono sempre meglio** per la val-loss, in tutti e 6 gli esperimenti, e `chunk_size=510` è sempre il migliore.
- **Il risultato è stabile tra i generi:** gli stessi iperparametri vincono quasi ovunque.
- **Lo scarto tra `logo` e `stratified` è il risultato più interessante** per il focus del professore (*style vs content, generalizzazione tra generi*): è già una misura quantitativa del domain shift.

## 5. Cosa è andato male, o è da cambiare

1. **La generalizzazione cross-genere è debole.** Con `logo` la doc F1 è 0,51-0,71 e a livello di chunk 0,29-0,48. In `stratified` è 0,96-0,98. Il modello riconosce bene gli autori dentro un genere, molto meno fuori.
2. **L'ottimo cade sempre sul bordo dello spazio di ricerca.** `lr=1e-4` è il valore più basso provato, `dropout=0.5` il più alto. Con `lr=1e-3` il minimo della val-loss si raggiunge in media già all'epoca 1-2. Significa che più si addestra, più il modello si adatta al genere di training. Lo spazio andrebbe esteso (lr più bassi, dropout più alti, `weight_decay` più grande, MLP più piccoli o lineare).
3. **La ricerca iperparametri non discrimina.** I primi 10 trial hanno loss quasi identica e doc F1 nello stesso intervallo (ad esempio 0,67-0,71 per drama/logo), con std tra fold di 0,09-0,18. La differenza tra configurazioni è dentro il rumore.
4. **Val-loss e doc F1 non sempre concordano in `logo`.** Per drama/logo la correlazione è +0,53 (loss più bassa ⇒ F1 più bassa). Il trial scelto dalla loss perde 0,04-0,09 di F1 rispetto al migliore per F1 (0,711 vs 0,800 in drama). Con pochi documenti la scelta della metrica di selezione conta.
5. **`stratified` non seleziona per l'obiettivo giusto.** Le epoche scelte (39-41) sono ben più alte di quelle di `logo` (8-17). Riaddestrare per 40 epoche e testare su un genere nuovo rischia di aumentare l'overfitting al genere.
6. **Pochi documenti e fold asimmetrici.** Nonfiction ha 48 documenti (~4 per autore); il test su nonfiction ne ha altrettanti, quindi gli intervalli saranno larghi. In `logo` i due fold differiscono molto (circa 0,53 e 0,89 per drama), probabilmente perché le dimensioni dei generi sono diverse.
7. **La configurazione di ogni run non è stata salvata.** Non possiamo sapere dai file se erano attivi `layers=(6,7,8,9)` e `center_by_genre=True` (assumiamo i default), né quali fossero la pulizia e la cache usate.
8. **Il fine search non è omogeneo.** `fiction/stratified` ha solo 33 trial invece di 50, perché i primi 3 trial condividevano molti valori. È innocuo, ma i confronti tra esperimenti non sono a parità di budget.

## 6. Ipotesi (da verificare, non ancora dimostrate)

- **Il modello impara in parte il genere/contenuto, non solo lo stile.** Gli embedding di BERT codificano molto bene argomento e registro. Su libri dello stesso genere questo aiuta, su un genere nuovo no. È coerente con il punto 5.2 (più training ⇒ peggio) e con lo scarto `logo` vs `stratified`.
- **Drama è il genere più "lontano".** Gli esperimenti `test_fiction` e `test_nonfiction` includono entrambi drama nella validazione e danno doc F1 ≈ 0,51-0,54. `test_drama` valida solo su fiction/nonfiction (prosa ↔ prosa) e arriva a 0,71. Ipotesi plausibile: la forma teatrale (battute, nomi dei personaggi in maiuscolo, didascalie) aumenta lo shift. Non l'abbiamo testato.
- **Parte del calo dipende dalla quantità di dati**, non solo dal genere: con `logo` si addestra su un solo genere, quindi con meno dati e meno varietà.
- **Se alcuni autori non hanno documenti in un genere**, non possono essere riconosciuti in quel genere e la macro-F1 si abbassa per costruzione. Va controllato con la tabella autore × genere che `train.py` stampa all'avvio e con gli avvisi "author(s) have no training documents".
- **Nel test finale ci aspettiamo risultati migliori di `logo`** (il modello vedrà due generi invece di uno) **ma molto peggiori di `stratified`**. Il numero `stratified` non va mai presentato come stima di generalizzazione cross-genere.

## 7. Prossimi passi (in ordine di priorità)

1. **Registrare tutto:** salvare `config.json` in ogni cartella di output, più le metriche per fold e per autore del trial scelto. Così le prossime analisi non dipendono da assunzioni.
2. **Controllare i dati:** tabella autore × genere e avvisi sugli autori senza training in un genere.
3. **Ablation sulla rappresentazione**, con solo `logo`: `layers=(12,)` vs `(6,7,8,9)` e `center_by_genre` on/off. Sono i parametri più legati all'ipotesi "contenuto vs stile".
4. **Diagnostica del genere:** quanto bene si riconosce il genere dagli embedding (sonda lineare) rispetto all'autore.
5. **Rivedere la ricerca:** spazio esteso ai bordi (lr 3e-5, dropout 0,7, `weight_decay` fino a 0,1, 0 o 1 strato nascosto, solo chunk 256/510), selezione con una metrica meno rumorosa (ad esempio log-loss a livello di documento) e riportando anche F1 e accuracy.
6. **Poi il confronto tra encoder** (stesso MLP, stessi split): RoBERTa, un embedding di stile come LUAR/StyleDistance, un LLM piccolo.
7. **Solo alla fine, una volta sola:** `run_test=True` con configurazione congelata e dichiarata prima. Se si confrontano `logo` e `stratified` sul test, vanno riportati entrambi senza scegliere il vincitore.

## 8. Limiti da dichiarare nel report finale

- Tutte le stime attuali sono di validazione, con early stopping e selezione fatti sugli stessi fold: sono ottimistiche.
- Pochi documenti (335 in totale, 48 di nonfiction): macro-F1 molto rumorosa e intervalli di confidenza larghi.
- Autori tradotti (es. Strindberg): il modello potrebbe imparare anche lo stile del traduttore.
- Pulizia minima: restano frontespizi, prefazioni, liste di altre opere dell'autore, nomi dei personaggi e didascalie.
- I tre test genre vanno riportati tutti e tre.
