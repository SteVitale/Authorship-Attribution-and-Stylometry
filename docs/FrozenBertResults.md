# Frozen BERT + SVM: riepilogo dell'analisi dei risultati

Progetto: Authorship Attribution and Stylometry (gruppo 12).
Questo documento riassume la pipeline **frozen** (BERT congelato + LinearSVC), i risultati di model selection e model assessment e cosa si può (e non si può) affermare. È pensato come punto di partenza per il confronto con la pipeline **unfrozen**.

---

## 1. Setup in breve

| Aspetto | Scelta |
|---|---|
| Encoder | `bert-base-cased`, mai addestrato |
| Dati | Project Gutenberg, 3 versioni mascherate: `none`, `ner` (entità → `[MASK]`), `content` (NOUN/PROPN/VERB/ADJ/ADV/NUM → placeholder) |
| Placeholder | Ogni placeholder è una parola sola, un token solo (`mask`, `noun`, `name`, `verb`, `quality`, `manner`, `number`), così `ner` e `content` usano il budget dei chunk allo stesso modo |
| Chunking | Finestre non sovrapposte da 256 o 510 token; coda < metà chunk scartata |
| Feature | Mean pooling o `[CLS]`; media dei layer 6–9 (`middle`) o 10–12 (`last`); centering/scaling per genere opzionali |
| Classificatore | `StandardScaler` → (opz. L2) → `LinearSVC(class_weight="balanced")` |
| Aggregazione | Media dei punteggi del classificatore sui chunk → predizione per documento |
| Griglia | 432 configurazioni (mask_mode × chunk_size × pooling × layer_group × center × scale_by_genre × l2_normalize × C) |
| Selezione | TR → VL, per condizione `(mask_mode, center, layer_group)`; ranking per `doc_macro_f1`, poi `doc_acc`, poi `chunk_acc` |
| Test | Valutato **una volta sola**; metriche a livello di documento; McNemar esatto appaiato per `doc_id` |
| Split | Design genre-shift (generi diversi in split diversi) |
| Dimensioni | VL ≈ 67 documenti, TS = 72 documenti. Numero di autori: **[da completare]** |
| Modelli finali | Addestrati su `train` soltanto (default di `run.py`). **[da confermare: nessun `--refit-on-val`]** |

---

## 2. Risultati sul test

Accuracy a livello di documento con intervallo di Wilson al 95% (n = 72; 1 documento = 1.4 pp).

| Condizione (mask/center/layer) | chunk | Doc corretti | Doc acc | IC 95% | Doc macro-F1 | Chunk acc |
|---|---|---|---|---|---|---|
| none / no centering / middle | 510 | 72/72 | **1.000** | [0.949, 1.000] | 1.000 | 0.801 |
| ner / no centering / last | 510 | 71/72 | 0.986 | [0.925, 0.998] | 0.985 | 0.748 |
| ner / no centering / middle | 510 | 71/72 | 0.986 | [0.925, 0.998] | 0.985 | 0.756 |
| ner / centering / middle | 510 | 70/72 | 0.972 | [0.904, 0.992] | 0.951 | 0.725 |
| none / centering / last | 256 | 69/72 | 0.958 | [0.885, 0.986] | 0.944 | 0.674 |
| none / no centering / last | 256 | 68/72 | 0.944 | [0.866, 0.978] | 0.922 | 0.716 |
| ner / centering / last | 510 | 68/72 | 0.944 | [0.866, 0.978] | 0.923 | 0.705 |
| none / centering / middle | 256 | 67/72 | 0.931 | [0.848, 0.970] | 0.914 | 0.665 |
| content / no centering / middle | 510 | 62/72 | 0.861 | [0.763, 0.923] | 0.771 | 0.635 |
| content / no centering / last | 510 | 61/72 | 0.847 | [0.747, 0.912] | 0.734 | 0.596 |
| content / centering / middle | 510 | 61/72 | 0.847 | [0.747, 0.912] | 0.822 | 0.572 |
| content / centering / last | 510 | 59/72 | 0.819 | [0.715, 0.891] | 0.742 | 0.574 |

**Lettura.**
- `none` e `ner` stanno tra 93% e 100%; `content` tra 82% e 86%.
- Gli intervalli di `none` e `ner` si sovrappongono quasi tutti: **con 72 documenti non si distinguono tra loro**.
- Gli intervalli di `content` sono separati dalla fascia alta (per esempio `content` 0.861 [0.763, 0.923] contro `ner` 0.986 [0.925, 0.998]).
- Il soffitto (72/72) limita il potere di discriminazione: non si può dire che `middle` sia meglio di `last` o che `none` sia meglio di `ner`.

---

## 3. McNemar con correzione di Holm

Baseline: `none / no centering / last` (68/72 corretti, chunk 256). 11 confronti, famiglia = mask_mode del confronto.

| Confronto con il baseline | Baseline giusto, altro sbagliato | Baseline sbagliato, altro giusto | p grezzo | p Holm (famiglia) | p Holm (tutti) |
|---|---|---|---|---|---|
| content / no centering / last | 8 | 1 | 0.039 | 0.117 | 0.391 |
| content / no centering / middle | 7 | 1 | 0.070 | 0.117 | 0.563 |
| content / centering / last | 10 | 1 | **0.012** | **0.047** | 0.129 |
| content / centering / middle | 8 | 1 | 0.039 | 0.117 | 0.391 |
| ner / no centering / last | 0 | 3 | 0.250 | 1.000 | 1.000 |
| ner / no centering / middle | 0 | 3 | 0.250 | 1.000 | 1.000 |
| ner / centering / last | 2 | 2 | 1.000 | 1.000 | 1.000 |
| ner / centering / middle | 1 | 3 | 0.625 | 1.000 | 1.000 |
| none / no centering / middle | 0 | 4 | 0.125 | 0.375 | 0.875 |
| none / centering / last | 1 | 2 | 1.000 | 1.000 | 1.000 |
| none / centering / middle | 3 | 2 | 1.000 | 1.000 | 1.000 |

**Significativi a 0.05:** 3 senza correzione; 1 con Holm per famiglia; 0 con Holm su tutti gli 11 test.

**Lettura.** La direzione è coerente (in tutti i confronti con `content` il baseline vince 7–10 volte contro 1), ma il solo McNemar **non basta** per dichiarare l'effetto significativo. L'evidenza migliore viene dal quadro complessivo (sezione 4).

---

## 4. Evidenza dalla model selection (VL, 432 configurazioni)

### 4.1 Effetto marginale degli iperparametri

Media del `doc_macro_f1` su VL, calcolata su tutte le configurazioni con quel valore.

| Iperparametro | Valore | Media F1 | Max F1 |
|---|---|---|---|
| mask_mode | none | **0.540** | 0.742 |
| | ner | 0.485 | **0.758** |
| | content | 0.392 | 0.669 |
| pooling | mean | **0.547** | 0.758 |
| | cls | 0.398 | 0.619 |
| layer_group | middle | **0.493** | 0.758 |
| | last | 0.452 | 0.720 |
| center | True | **0.507** | 0.758 |
| | False | 0.404 | 0.713 |
| l2_normalize | False | **0.502** | 0.758 |
| | True | 0.443 | 0.734 |
| chunk_size | 510 | 0.481 | 0.758 |
| | 256 | 0.464 | 0.742 |
| C | 1 | 0.491 | 0.734 |
| | 0.1 | 0.479 | 0.713 |
| | 0.01 | 0.448 | 0.758 |

`scale_by_genre` non è interpretabile in modo pulito, perché esiste solo con `center=True` (True 0.499, False 0.459, ma confuso con il centering).

**Cautela:** sono medie descrittive sugli stessi ~67 documenti, non campioni indipendenti. Non danno p-value; servono come indicazione di direzione.

### 4.2 Confronto a chunk size fisso (miglior configurazione su VL)

| chunk | none | ner | content |
|---|---|---|---|
| 256 | **0.742** (doc acc 0.657) | 0.708 (0.627) | 0.613 (0.552) |
| 510 | 0.721 (0.672) | **0.758** (0.687) | 0.669 (0.582) |

Valori: `doc_macro_f1` (tra parentesi `doc_acc`).

- `content` è ultimo a entrambi i chunk size, di 5–13 punti di F1.
- `none` e `ner` si **scambiano di posto** al variare del chunk size: non sono distinguibili.
- Il risultato su `content` quindi **non dipende dal chunk size**, nonostante la selezione per condizione abbia scelto 256 per tre condizioni `none` e 510 per le altre.

### 4.3 Stabilità della selezione

Configurazioni entro 1 documento dal massimo `doc_acc` (il miglior incluso, quindi 1 = vincitore isolato):

| Condizione | Configurazioni entro 1 doc |
|---|---|
| content (4 condizioni), ner (4 condizioni), none / no centering (2 condizioni) | 1–2 |
| none / centering / last | **9** |
| none / centering / middle | **7** |

La selezione è stabile quasi ovunque. Fa eccezione `none` con centering, dove molte configurazioni sono equivalenti: la scelta di `chunk_size=256` in quelle condizioni è sostanzialmente arbitraria e non va interpretata.

### 4.4 Configurazioni selezionate (`best_params`) con metriche su VL

| Condizione | chunk | C | scale | doc acc VL | doc macro-F1 VL |
|---|---|---|---|---|---|
| content / no centering / last | 510 | 1 | no | 0.463 | 0.455 |
| content / no centering / middle | 510 | 1 | no | 0.537 | 0.565 |
| content / centering / last | 510 | 0.01 | no | 0.582 | 0.626 |
| content / centering / middle | 510 | 0.01 | sì | 0.582 | 0.669 |
| ner / no centering / last | 510 | 1 | no | 0.597 | 0.652 |
| ner / no centering / middle | 510 | 1 | no | 0.627 | 0.667 |
| ner / centering / last | 510 | 0.01 | no | 0.642 | 0.716 |
| ner / centering / middle | 510 | 0.01 | no | 0.687 | 0.758 |
| none / no centering / last | 256 | 1 | no | 0.657 | 0.709 |
| none / no centering / middle | 510 | 0.1 | no | 0.672 | 0.713 |
| none / centering / last | 256 | 0.01 | no | 0.642 | 0.720 |
| none / centering / middle | 256 | 0.01 | sì | 0.657 | 0.742 |

In tutte le condizioni vince `pooling=mean` e `l2_normalize=False`.

---

## 5. Validazione contro test

| Condizione | Doc acc VL | Doc acc test | Gap | F1 VL | F1 test |
|---|---|---|---|---|---|
| content / no centering / last | 0.463 | 0.847 | +0.385 | 0.455 | 0.734 |
| content / no centering / middle | 0.537 | 0.861 | +0.324 | 0.565 | 0.771 |
| content / centering / last | 0.582 | 0.819 | +0.237 | 0.626 | 0.742 |
| content / centering / middle | 0.582 | 0.847 | +0.265 | 0.669 | 0.822 |
| ner / no centering / last | 0.597 | 0.986 | +0.389 | 0.652 | 0.985 |
| ner / no centering / middle | 0.627 | 0.986 | +0.359 | 0.667 | 0.985 |
| ner / centering / last | 0.642 | 0.944 | +0.303 | 0.716 | 0.923 |
| ner / centering / middle | 0.687 | 0.972 | +0.286 | 0.758 | 0.951 |
| none / no centering / last | 0.657 | 0.944 | +0.288 | 0.709 | 0.922 |
| none / no centering / middle | 0.672 | 1.000 | +0.328 | 0.713 | 1.000 |
| none / centering / last | 0.642 | 0.958 | +0.317 | 0.720 | 0.944 |
| none / centering / middle | 0.657 | 0.931 | +0.274 | 0.742 | 0.914 |

- **Gap medio di doc acc: +0.313** (test − VL), sistematico su tutte le condizioni.
- **Ranking delle mask_mode** (F1 medio): VL `none` (0.721) > `ner` (0.698) > `content` (0.579); test `ner` (0.961) > `none` (0.945) > `content` (0.767). `content` è ultimo in entrambi; l'ordine tra `none` e `ner` cambia.
- **Centering:** su VL aiuta (+10 punti di F1 in media; tutte le migliori configurazioni per modalità lo usano), sul test non dà un vantaggio consistente (per esempio `ner/last` da 0.985 a 0.923).
- **Ipotesi (non verificata):** il genere di VL è più lontano da quello di training rispetto al genere di test; il centering recupera quel salto su VL, mentre sul test serve meno. Per verificarla servono la tabella split × genere e il numero di autori per split.

---

## 6. Cosa si può affermare

| Affermazione | Stato |
|---|---|
| Frozen BERT + SVM attribuisce correttamente ≥ 93% dei documenti con `none`/`ner`, anche con cambio di genere | Difendibile, riportando gli IC |
| Mascherare le entità (`ner`) non peggiora le prestazioni | Difendibile come "nessuna differenza rilevabile con n = 72" |
| Mascherare tutto il contenuto lessicale (`content`) peggiora di circa 10–15 punti sul test ma resta ben sopra il caso | Difendibile come tendenza supportata da test + VL (medie sulla griglia e miglior configurazione a entrambi i chunk size); non come risultato significativo dopo Holm |
| Esiste segnale stilistico che sopravvive senza contenuto lessicale | Difendibile, a condizione di riportare il livello di chance (dipende dal numero di autori) |
| `mean` > `cls`, nessuna normalizzazione L2 | Supportato su VL (0.547 contro 0.398; 0.502 contro 0.443) |
| `middle` > `last` | Tendenza su VL (+4 punti), non distinguibile sul test |
| `none` > `ner`, o viceversa | **Non difendibile** |
| Il centering per genere aiuta (o danneggia) | **Non difendibile**: effetto positivo su VL, assente sul test |

---

## 7. Limiti da dichiarare

1. **Potenza statistica:** 72 documenti, un documento = 1.4 pp; accuracy vicina al soffitto. McNemar assume coppie indipendenti, ma documenti dello stesso autore non lo sono davvero.
2. **Confondente sul chunk size:** `none` seleziona 256 in tre condizioni, `ner` e `content` sempre 510. Il confronto a chunk fisso (sezione 4.2) mostra che la conclusione su `content` regge.
3. **C sul bordo della griglia:** in 11 condizioni su 12 il valore scelto è il minimo (0.01) o il massimo (1) della griglia. L'ottimo potrebbe stare fuori; non è stato riesplorato.
4. **Gap VL → test (+31 punti):** non ancora spiegato con dati; vedi ipotesi in sezione 5.
5. **Centering transduttivo:** sul test la media per genere è calcolata sui chunk di test (nessuna etichetta usata, ma va dichiarato).
6. **Baseline mancante:** nessun baseline stilometrico classico (function words, n-grammi di caratteri) né baseline di chance/maggioranza. Il testo del progetto li richiede esplicitamente.
7. **Un solo seed:** la pipeline frozen è sostanzialmente deterministica (LinearSVC con seed fisso su feature fisse), quindi qui non è un problema; lo diventa per l'unfrozen.
8. **Possibili artefatti di Gutenberg:** non verificato che header/licenza, nomi di traduttori o prefazioni siano stati rimossi, né che libri della stessa serie o edizione non cadano in split diversi.

---
