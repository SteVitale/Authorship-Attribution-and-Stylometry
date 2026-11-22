# 📚 Authorship Attribution & Stylometry — pipeline BERT (frozen vs BertAA)

Progetto HLT (Università di Pisa), topic 12. Attribuzione d'autore cross-genre su Project Gutenberg.
Questa cartella `bert/` contiene i due modelli basati su BERT e il livello dati condiviso.

| Modello | Cosa fa |
|---|---|
| 🧊 **frozen** | BERT congelato → embedding dei chunk → `StandardScaler` → `LinearSVC`. L'SVM usa il 100% dei libri di train. |
| 🔥 **lora (BertAA)** | BERT con LoRA + testa lineare temporanea (cross-entropy) → embedding → stesso SVM del frozen. LoRA usa ~70% dei libri di train, la testa SVM ~30%. |

Gli altri due modelli del progetto (function words, n-gram) sono fuori da questa cartella.

---

## 🗂️ Struttura

```
bert/
├── src/
│   ├── run.py                  # entry point unico (--model frozen | lora)
│   ├── common/                 # livello dati condiviso
│   │   ├── data.py             # lettura manifest e documenti, controlli di coerenza
│   │   ├── chunking.py         # documenti -> chunk di token
│   │   ├── tokenization.py     # placeholder = 1 token
│   │   ├── splits.py           # NUOVO: split per libri (LoRA vs SVM), condiviso
│   │   ├── reporting.py        # NUOVO: confusion, McNemar, CSV di report
│   │   └── bert_interface.py   # interfaccia BertModel (fit/predict/evaluate/save/load)
│   ├── bert_frozen/            # modello frozen (+ config con la griglia)
│   └── bert_lora/              # modello BertAA (config, encoder, features, bertAA)
├── analysis/
│   └── compare_models.py       # NUOVO: confronto frozen vs lora con McNemar
├── frozen_cache/               # embedding del frozen (.npz), NON cancellare
├── frozen_outputs/             # output frozen 100%
├── frozen_outputs_books30/     # output controllo "frozen sugli stessi libri del BertAA"
└── lora_outputs/               # output BertAA (+ runs/ per il resume)
```

---

## ⚙️ Setup

```bash
pip install -r requirements.txt      # ora include `peft` (serve al BertAA)
```

- Python ≥ 3.9. Tutti i file hanno `from __future__ import annotations`, quindi `str | Path` non rompe più su 3.9.
- Consigliata una GPU: il BertAA fa fino a 24 fine-tuning (3 mask_mode × 2 chunk_size × 2 pooling × 2 layer_group).
- Il dataset mascherato va in `dataset/masked_dataset/<mask_mode>/...` (vedi `frozen_config.py`, campo `masked_root`).

---

## ▶️ Come si esegue

Tutti i comandi dalla **root del repo**.

```bash
# 0) Smoke test del BertAA (3 autori, testi corti, 1 epoca): controlla che tutto giri
python bert/src/run.py --model lora --smoke

# 1) Frozen sul 100% dei libri (riferimento)
python bert/src/run.py --model frozen

# 2) CONTROLLO: frozen con SVM solo sugli stessi libri che il BertAA dà alla sua testa SVM
python bert/src/run.py --model frozen --frozen-svm-ratio 0.3

# 3) BertAA (LoRA sul 70% dei libri, SVM sul 30%)
python bert/src/run.py --model lora --svm-ratio 0.3

# 4) Più seed (consigliato 3). Output in <output_dir>/seed_<s> + media/std
python bert/src/run.py --model lora --seeds 42 43 44
python bert/src/run.py --model frozen --frozen-svm-ratio 0.3 --seeds 42 43 44

# 5) Confronto per condizione con McNemar tra due modelli
python bert/analysis/compare_models.py bert/frozen_outputs_books30 bert/lora_outputs --names frozen30 lora
```

### Opzioni di `run.py`

| Opzione | Modello | Significato |
|---|---|---|
| `--model frozen\|lora` | – | modello da eseguire (default frozen) |
| `--cache-only` | frozen | genera solo gli embedding `.npz` |
| `--selection` | entrambi | solo model selection (TR → VL) + salvataggio checkpoint |
| `--assessment` | entrambi | solo valutazione sul test, da checkpoint già salvato |
| senza i due flag sopra | entrambi | fa selection **e** assessment |
| `--refit-on-val` | frozen | rifà gli SVM finali su TR + VL |
| `--svm-ratio R` | lora | quota di libri (per autore) per la testa SVM, default 0.3 |
| `--frozen-svm-ratio R` | frozen | controllo: SVM solo sui libri che il BertAA darebbe all'SVM con ratio R |
| `--seeds S1 S2 ...` | entrambi | ripete tutto per ogni seed e aggrega media/std |
| `--no-resume` | lora | ignora le run di encoder già salvate su disco |
| `--smoke` | lora | test rapido |

---

## 🧪 Protocollo (uguale per i due modelli)

1. **Griglia** (in `frozen_config.py`, letta anche dal BertAA): `mask_mode` × `chunk_size` × `pooling` × `layer_group` × `center` × `scale_by_genre` × `l2_normalize` × `C`.
   - Frozen: ogni configurazione è un SVM sugli embedding in cache.
   - BertAA: **un fine-tuning LoRA per (mask_mode, chunk_size, pooling, layer_group)**; poi tutte le impostazioni di testa (center, scale, l2, C) sono provate su quell'encoder.
2. **Selezione su VL**: per ogni *condizione* `(mask_mode, center, layer_group)` si tiene la migliore, ordinata per `doc_macro_f1`, poi `doc_acc`, poi `chunk_acc`.
3. **Classificatore**: `StandardScaler → [Normalizer L2] → LinearSVC(class_weight="balanced")`. Funzione unica `frozen_svm.build_classifier`.
4. **Metriche** (funzione unica `frozen_svm.evaluate_svm`): accuracy semplice a livello chunk e documento; macro-F1 sui documenti calcolata sugli autori presenti nelle etichette vere. A livello documento si fa la media dei decision score dei chunk.
5. **Report** (`common/reporting.py`): `<tag>_results.csv`, `<tag>_confusion_<cond>.csv`, `<tag>_predictions_<cond>.csv`, `<tag>_mcnemar.csv` (McNemar esatto contro la baseline `none / mean / last / no center`).
6. **Test** solo alla fine, sulle condizioni selezionate.

---

## 🆕 Ultime modifiche (cosa è cambiato e perché)

### Per rendere il confronto frozen vs BertAA corretto
- ✅ **Metriche allineate**: prima `doc_acc` del BertAA era la balanced accuracy e il macro-F1 usava le etichette in true ∪ pred; ora entrambi i modelli usano le stesse funzioni.
- ✅ **12 condizioni anche nel BertAA** (prima solo 1 modello per mask_mode), con confusion matrix, predizioni e McNemar.
- ✅ **SVM identico**: il BertAA ora usa sempre `StandardScaler` (prima `svm_standardize=False`) e sceglie C insieme agli altri parametri sul F1 dei documenti (prima per balanced accuracy sui chunk).
- ✅ **Pooling identico**: il mean pooling del BertAA esclude [CLS] e [SEP], come il frozen. Il pooling avviene in FP32.
- ✅ **Normalizzazione per genere** con gli stessi numeri del frozen (float32, soglia std > 1e-8).
- ✅ **Config condivisa**: griglia, layer group, condition_axes, baseline e impostazioni del solver del BertAA sono lette da `frozen_config.py`. Niente più deriva tra le due.
- ✅ **Autori sconosciuti** in VL/TS non più scartati dal BertAA: contano come errori, come nel frozen.

### Per gestire lo sbilanciamento 100% vs 30/70
- ✅ **Split per libri unico** (`common/splits.py`), con report dei libri e chunk reali per autore (`books_split_<mode>.csv`). La quota reale non è esattamente 30%: con pochi libri per autore è più alta. Gli autori con un solo libro non hanno libri per l'SVM e vengono segnalati con un warning.
- ✅ **Controllo `--frozen-svm-ratio`**: frozen con SVM sugli stessi libri del BertAA. Così si separa l'effetto di LoRA da quello dei dati ridotti.
- ✅ **Più seed** (`--seeds`) con media e std.
- ✅ **Seed per run**: il seed di ogni fine-tuning dipende dalla run, non dall'ordine della griglia.

### Robustezza
- ✅ **Resume** del BertAA: ogni run (encoder + teste SVM + risultati) è salvata in `lora_outputs/runs/<run_key>/`; se interrompi, riparte dalle run mancanti. La run viene riusata solo se il fingerprint (dati, seed, parametri, libri SVM, hash del testo) coincide.
- ✅ `run.py`: niente più fallback silenzioso sul loader dati, REPO_ROOT corretto, nuovi flag.
- ✅ Python 3.9: annotazioni sistemate. `peft` aggiunto a `requirements.txt`.
- ✅ `frozen_bert.py` salva anche le predizioni per condizione e usa gli helper condivisi. La logica di training del frozen è invariata.
- 🗑️ Rimosso `bert_lora/svm_head.py` (sostituito da `frozen_svm.build_classifier`).

---

## 📊 Come leggere i risultati

- **Confronto principale** (sul **test**): `frozen_outputs_books30` vs `lora_outputs`. Differenze qui = effetto di LoRA a parità di libri per l'SVM.
- `frozen_outputs` (100%) vs `frozen_outputs_books30`: effetto della quantità di dati per l'SVM.
- Con più seed: `test_results_mean_std.csv` e `test_results_by_seed.csv` nella cartella base di ogni modello.
- `compare_models.py` scrive `test_compare_<A>_vs_<B>.csv`: accuracy e F1 dei due modelli e p-value McNemar per ogni condizione.

---

## ⚠️ Cose da sapere (limiti e trappole)

- **VL non è neutro per il BertAA**: usa VL anche per l'early stopping di LoRA, quindi i numeri su VL sono ottimistici. Confronta i modelli sul **test**.
- **Distanza di genere**: nel dataset (10 autori, chance 10%) train = fiction + drama + letters, VL = poetry, test = nonfiction. Il calo VL→TS del frozen si spiega in buona parte con la distanza di genere, non con un test "facile".
- **Centering per genere**: nel frozen le statistiche sono sui chunk di tutto il genere; nel BertAA, per il train, sul solo subset SVM. Sul test (un genere per split) coincidono.
- **Griglia ridotta**: `l2_normalize=[False]` → 216 configurazioni frozen. I risultati documentati in `docs/FrozenBertResults.md` (432 configurazioni) non sono riproducibili così: rimetti `[False, True]` in `frozen_config.py` se servono.
- **Cache del frozen**: il fingerprint contiene i `doc_id` ma non l'hash del testo. Se rigeneri i dataset mascherati con gli stessi id, cancella a mano `frozen_cache/`.
- **Single-book authors**: un autore con 1 solo libro nel train non può essere diviso tra LoRA e SVM e non verrebbe mai predetto dal BertAA.
- **Costo**: il BertAA fa 24 fine-tuning (× 3 epoche, × numero di seed). Usa la GPU e sfrutta il resume.
- **Smoke test**: usa chunk da 128 token e il tokenizer/modello di `config.model_name`.
- File duplicati o obsoleti (`frozen_bert_seq.py`, `run-obs.py`) non sono usati da `run.py`.

---

## 🧰 Se qualcosa non va

| Sintomo | Causa probabile | Soluzione |
|---|---|---|
| `ModuleNotFoundError: peft` | dipendenza mancante | `pip install peft` |
| `TypeError: unsupported operand type(s) for |` | Python 3.9 e file non aggiornato | copia i file nuovi o usa Python ≥ 3.10 |
| `Checkpoint not found` con `--assessment` | manca la selection | prima esegui `--selection` (con gli stessi flag) |
| il BertAA rifà run già fatte | cambiati dati, seed, svm-ratio o parametri | normale: il fingerprint è cambiato. Con `--no-resume` si forza il ricalcolo |
| cache frozen "stale" | dataset rigenerato | cancella `frozen_cache/` |
| out of memory (GPU) | batch troppo grandi | riduci `embed_batch_size` (frozen) o `train_batch_size` (`LoraConfig`) |
