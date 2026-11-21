"""Analisi post-hoc dei risultati frozen BERT + SVM. NESSUN training: legge solo i CSV già prodotti.

Input (in --dir, default: cartella corrente):
    test_results.csv     (obbligatorio)  risultati sul test per condizione
    test_mcnemar.csv     (obbligatorio)  McNemar baseline vs altre condizioni
    best_params.csv      (obbligatorio)  migliore configurazione per condizione, con metriche su VL
    search_results.csv   (opzionale)     tutte le 432 configurazioni su VL

Output: tabelle stampate a schermo + CSV in --out (default: analysis_out/).

Uso:
    python analyze_results.py --dir bert/frozen_outputs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

Z95 = 1.959964
PARAM_KEYS = ["mask_mode", "chunk_size", "pooling", "layer_group", "center", "scale_by_genre", "l2_normalize", "C"]
CONDITION_AXES = ["mask_mode", "center", "layer_group"]


# ----------------------------------------------------------------------------- helpers
def wilson(k: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Intervallo di Wilson al 95% per una proporzione k/n."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def holm(p: np.ndarray) -> np.ndarray:
    """Correzione di Holm-Bonferroni (p-value aggiustati, nello stesso ordine dell'input)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def infer_n_docs(values: pd.Series, max_n: int = 400) -> int | None:
    """Ricava il numero di documenti dalla granularità delle accuracy (k/n)."""
    v = values.dropna().to_numpy(dtype=float)
    for n in range(5, max_n):
        if np.all(np.abs(v * n - np.round(v * n)) < 1e-6):
            return n
    return None


def condition_name(row) -> str:
    return f"mask_mode-{row['mask_mode']}__center-{int(row['center'])}__layer_group-{row['layer_group']}"


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def short(name: str) -> str:
    """mask_mode-none__center-0__layer_group-last -> none/c0/last"""
    parts = dict(p.split("-", 1) for p in name.split("__"))
    return f"{parts['mask_mode']}/c{parts['center']}/{parts['layer_group']}"


# ----------------------------------------------------------------------------- sezioni
def test_with_ci(test: pd.DataFrame, n_test: int, out: Path) -> pd.DataFrame:
    section(f"1. TEST: accuracy a livello di documento con intervallo di Wilson 95%  (n = {n_test} documenti)")
    df = test.copy()
    df["n_correct"] = (df["doc_acc"] * n_test).round().astype(int)
    ci = df["n_correct"].apply(lambda k: wilson(k, n_test))
    df["acc_ci_low"] = [c[0] for c in ci]
    df["acc_ci_high"] = [c[1] for c in ci]
    df["cond"] = df["condition"].map(short)
    view = df[["cond", "chunk_size", "n_correct", "doc_acc", "acc_ci_low", "acc_ci_high", "doc_macro_f1", "chunk_acc"]]
    print(view.round(3).to_string(index=False))
    print(f"\nNota: 1 documento = {100 / n_test:.1f} punti percentuali. Gli intervalli che si sovrappongono "
          f"NON permettono di dire che due condizioni differiscono.")
    df.drop(columns="cond").to_csv(out / "test_results_with_ci.csv", index=False)
    return df


def mcnemar_holm(mc: pd.DataFrame, out: Path) -> pd.DataFrame:
    section("2. McNEMAR con correzione di Holm")
    df = mc.copy()
    df["B_mode"] = df["B"].str.extract(r"mask_mode-(\w+?)__")[0]
    df["p_holm_all"] = holm(df["p_value"].to_numpy())
    df["p_holm_family"] = np.nan
    for mode, idx in df.groupby("B_mode").groups.items():
        df.loc[idx, "p_holm_family"] = holm(df.loc[idx, "p_value"].to_numpy())
    df["A"] = df["A"].map(short)
    df["B"] = df["B"].map(short)
    cols = ["A", "B", "A_right_B_wrong", "A_wrong_B_right", "p_value", "p_holm_family", "p_holm_all"]
    print(df[cols].round(4).to_string(index=False))
    n_raw = int((df["p_value"] < 0.05).sum())
    n_fam = int((df["p_holm_family"] < 0.05).sum())
    n_all = int((df["p_holm_all"] < 0.05).sum())
    print(f"\nSignificativi a 0.05: {n_raw} senza correzione | {n_fam} con Holm per famiglia (mask_mode di B) "
          f"| {n_all} con Holm su tutti i {len(df)} test.")
    df.drop(columns="B_mode").to_csv(out / "mcnemar_holm.csv", index=False)
    return df


def vl_vs_test(best: pd.DataFrame, test: pd.DataFrame, n_test: int, out: Path) -> None:
    section("3. VALIDAZIONE vs TEST (stessa configurazione selezionata)")
    b = best.copy()
    b["cond"] = b.apply(condition_name, axis=1)
    t = test.copy()
    t["cond"] = t["condition"]
    m = b.merge(t, on="cond", suffixes=("_vl", "_test"))
    n_vl = infer_n_docs(best["doc_acc"])
    m["gap_doc_acc"] = m["doc_acc_test"] - m["doc_acc_vl"]
    m["gap_f1"] = m["doc_macro_f1_test"] - m["doc_macro_f1_vl"]
    m["cond"] = m["cond"].map(short)
    cols = ["cond", "chunk_size_vl", "doc_acc_vl", "doc_acc_test", "gap_doc_acc",
            "doc_macro_f1_vl", "doc_macro_f1_test", "gap_f1"]
    print(m[cols].round(3).to_string(index=False))
    print(f"\nn documenti: VL ≈ {n_vl} (inferito), TEST = {n_test}.")
    print(f"Gap medio doc_acc (test - VL): {m['gap_doc_acc'].mean():+.3f}. "
          f"Un gap così grande e sistematico va spiegato con la differenza di genere/autori tra VL e TS "
          f"(controlla la tabella split x genere di check_split_design) e con final_train_splits.")
    print("\nRanking delle mask_mode (doc_macro_f1), migliore -> peggiore:")
    for col, label in (("doc_macro_f1_vl", "VL  "), ("doc_macro_f1_test", "TEST")):
        order = m.groupby(m["cond"].str.split("/").str[0])[col].mean().sort_values(ascending=False)
        print(f"  {label}: " + " > ".join(f"{k} ({v:.3f})" for k, v in order.items()))
    m.to_csv(out / "vl_vs_test.csv", index=False)


def grid_edges(best: pd.DataFrame, search: pd.DataFrame | None) -> None:
    section("4. VALORI SUL BORDO DELLA GRIGLIA (best_params)")
    ref = search if search is not None else best
    for key in ("C", "chunk_size"):
        lo, hi = ref[key].min(), ref[key].max()
        counts = best[key].value_counts().sort_index()
        at_lo, at_hi = int((best[key] == lo).sum()), int((best[key] == hi).sum())
        print(f"{key:<10} griglia [{lo} ... {hi}] | scelto: " + ", ".join(f"{k}: {v}x" for k, v in counts.items()))
        print(f"{'':<10} -> {at_lo}/{len(best)} sul minimo, {at_hi}/{len(best)} sul massimo")
    print("\nSe molte condizioni scelgono il minimo/massimo di C, l'ottimo potrebbe stare fuori griglia: "
          "estendere (es. 0.001 e 10) o dichiararlo come limite.")


def search_analysis(search: pd.DataFrame, out: Path) -> None:
    n_vl = infer_n_docs(search["doc_acc"])
    section(f"5. SEARCH su VL ({len(search)} configurazioni, n documenti VL ≈ {n_vl})")

    print("\n5a. Effetto marginale di ogni iperparametro (media e massimo di doc_macro_f1 su VL)")
    rows = []
    for key in PARAM_KEYS:
        g = search.groupby(key)["doc_macro_f1"].agg(["mean", "max", "count"]).reset_index()
        g.insert(0, "param", key)
        g = g.rename(columns={key: "value"})
        rows.append(g)
    marg = pd.concat(rows, ignore_index=True)
    print(marg.round(3).to_string(index=False))
    marg.to_csv(out / "search_marginals.csv", index=False)

    print("\n5b. Miglior configurazione su VL per (mask_mode, chunk_size)  ->  confronto a chunk_size fisso")
    best_cs = (search.sort_values(["doc_macro_f1", "doc_acc", "chunk_acc"], ascending=False)
               .groupby(["mask_mode", "chunk_size"]).head(1)
               .sort_values(["chunk_size", "mask_mode"]))
    print(best_cs[["mask_mode", "chunk_size", "layer_group", "center", "scale_by_genre", "C",
                   "doc_acc", "doc_macro_f1"]].round(3).to_string(index=False))
    best_cs.to_csv(out / "search_best_per_mode_chunksize.csv", index=False)

    if n_vl:
        print(f"\n5c. Quasi-pareggi: configurazioni entro 1 documento ({100 / n_vl:.1f} pp) dal massimo di doc_acc, per condizione")
        tol = 1.0 / n_vl + 1e-9
        rows = []
        for keys, g in search.groupby(CONDITION_AXES):
            near = int((g["doc_acc"] >= g["doc_acc"].max() - tol).sum())
            rows.append({**dict(zip(CONDITION_AXES, keys)), "n_configs": len(g),
                         "best_doc_acc": g["doc_acc"].max(), "n_within_1_doc": near})
        ties = pd.DataFrame(rows)
        print(ties.round(3).to_string(index=False))
        print("\nSe molte configurazioni sono a ≤1 documento dal migliore, la scelta della 'migliore' è in gran parte "
              "rumore: va bene, ma non vanno interpretate le differenze di iperparametri tra condizioni.")
        ties.to_csv(out / "search_near_ties.csv", index=False)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".", help="cartella con i CSV")
    ap.add_argument("--out", default="analysis_out", help="cartella di output")
    ap.add_argument("--n-test-docs", type=int, default=None,
                    help="numero di documenti del test (default: letto da test_mcnemar.csv)")
    args = ap.parse_args()

    d, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(d / "test_results.csv")
    mc = pd.read_csv(d / "test_mcnemar.csv")
    best = pd.read_csv(d / "best_params.csv", keep_default_na=False)
    for k in ("center", "scale_by_genre", "l2_normalize"):
        best[k] = best[k].astype(str).str.lower().isin(("true", "1"))
    search_path = d / "search_results.csv"
    search = None
    if search_path.exists():
        search = pd.read_csv(search_path)
        for k in ("center", "scale_by_genre", "l2_normalize"):
            if search[k].dtype != bool:
                search[k] = search[k].astype(str).str.lower().isin(("true", "1"))

    n_test = args.n_test_docs or int(mc["n_docs"].iloc[0])

    test_with_ci(test, n_test, out)
    mcnemar_holm(mc, out)
    vl_vs_test(best, test, n_test, out)
    grid_edges(best, search)
    if search is not None:
        search_analysis(search, out)
    else:
        print("\n(search_results.csv non trovato: sezione 5 saltata)")
    print(f"\nCSV salvati in '{out}/'.")


if __name__ == "__main__":
    main()