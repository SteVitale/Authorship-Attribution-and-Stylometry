"""Analisi di Gutenberg (SPGC): imbuto fino al raggruppamento per genere + distribuzione per genere e per era.
Nessuna soglia minima/massima: contiene TUTTI gli autori e i documenti.

Stessi filtri e stesse funzioni di 07_build_clean_dataset.py / common.py.

Uso (dalla cartella Dataset/scripts, dove stanno 07_build_clean_dataset.py e common.py):
    python dataset_analysis.py
    python dataset_analysis.py --diagnose      # in più: perché "nessun genere"?

Output in --out (default analysis_out/):
    funnel.csv / funnel.png               imbuto a step
    genre_stats.csv / genre_distribution.png   documenti e autori per macro-genere
    genre_by_era.csv / genre_by_era.png        macro-genere x era
    authors_by_genre.csv                       tutti gli autori per genere, con n. documenti
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

GENRE_COLORS = {"fiction": "#3b6ea5", "nonfiction": "#c0504d", "poetry": "#9bbb59",
                "drama": "#8064a2", "letters": "#f79646"}
ERA_LABELS = {"Romantic (1750-1830)": "Romantic\n(1750-1830)",
              "Early Victorian (1830-1880)": "Early Victorian\n(1830-1880)",
              "Late Victorian/Edwardian (1880-1930)": "Late Victorian/\nEdwardian\n(1880-1930)",
              "Modernist (1930+)": "Modernist\n(1930+)", "n/a": "n/a"}
ERA_ORDER = ["Romantic (1750-1830)", "Early Victorian (1830-1880)",
             "Late Victorian/Edwardian (1880-1930)", "Modernist (1930+)", "n/a"]


def load_07(scripts_dir):
    sys.path.insert(0, str(scripts_dir))
    spec = importlib.util.spec_from_file_location("build07", Path(scripts_dir) / "07_build_clean_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ plot
def plot_funnel(t, path):
    p = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 5.05))          # 2200x1010 px a 200 dpi: stesso rapporto della slide
    bars = ax.barh(p["step"], p["docs"], color="#156082")
    for bar, n, a in zip(bars, p["docs"], p["authors"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {n:,} docs | {a:,} authors",
                va="center", fontsize=11)
    ax.set_xlim(0, p["docs"].max() * 1.55)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.tick_params(axis="y", labelsize=11)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("Documents", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("From the Project Gutenberg archive to genre-classified documents", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_genres(gstats, n_docs, n_authors, path):
    g = gstats.drop(columns="% docs")
    cols = [GENRE_COLORS.get(i, "#bfbfbf") for i in g.index]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)   # 2400x900 px
    for ax, col, title, tot in zip(axes, ["docs", "authors"], ["Documents", "Distinct authors"],
                                   [n_docs, n_authors]):
        vals = g[col].iloc[::-1]
        bars = ax.barh(vals.index, vals.values, color=cols[::-1])
        for bar, v in zip(bars, vals.values):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    f" {v:,} ({100 * v / tot:.1f}%)", va="center", fontsize=11)
        ax.set_title(title, fontsize=13)
        ax.tick_params(labelsize=11)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.set_xlim(right=vals.max() * 1.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Macro-genre distribution (English SPGC, after metadata cleaning)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_genre_by_era(ct, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))        # 2600x1000 px
    pct = ct.div(ct.sum(axis=1).replace(0, 1), axis=0) * 100
    for ax, data, ylabel in ((axes[0], ct, "Documents"), (axes[1], pct, "% of era")):
        bottom = pd.Series(0.0, index=data.index)
        for gname in ct.columns:
            ax.bar(range(len(data)), data[gname], bottom=bottom, label=gname, color=GENRE_COLORS[gname])
            bottom += data[gname]
        ax.set_ylim(0, data.sum(axis=1).max() * 1.08)      # un po' di margine sopra le barre
        ax.set_xticks(range(len(data)))
        ax.set_xticklabels([ERA_LABELS[e] for e in data.index], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(axis="y", labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=11)
    fig.suptitle("Genre distribution across periods (single-genre documents)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="../data/SPGC-metadata-raw.csv")
    ap.add_argument("--scripts-dir", default=".")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--diagnose", action="store_true", help="stampa i subject dei documenti 'senza genere'")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    b = load_07(Path(args.scripts_dir).resolve())
    import common as c

    rows = []

    def step(label, d):
        rows.append({"step": label, "docs": len(d), "authors": d["author"].nunique()})

    # ============ 1. Dal totale SPGC ai metadati puliti
    df = b.split_namesakes(b.load_metadata(local_path=args.metadata))
    step("Total SPGC", df)

    df["lang"] = df["language"].apply(c.parse_metadata)
    df["subjects_list"] = df["subjects"].apply(c.parse_metadata)
    df["downloads"] = pd.to_numeric(df["downloads"], errors="coerce").fillna(0)

    df = df[df["lang"].apply(lambda l: l == ["en"])];            step("English only", df)
    df = df[df["type"].eq("Text")];                               step("Type = Text", df)
    df = df[df["author"].notna() & df["title"].notna()].copy();   step("Author and title not null", df)
    df["author"] = df["author"].str.strip()
    df = df[~df["author"].str.contains(c.UNKNOWN_AUTHOR_PATTERN, case=False, na=False, regex=True)]
    step("No Various / Unknown / Anonymous authors", df)
    df = df[~df["title"].str.contains(c.COLLECTION_PATTERN, case=False, na=False, regex=True)]
    step("No collections (complete works, anthology...)", df)
    df = df.drop_duplicates(subset="id", keep="first").copy()
    step("No duplicate Gutenberg IDs", df)
    df["normalized_title"] = df["title"].apply(c.normalize_title)
    df = df.sort_values("downloads", ascending=False)
    df = df.drop_duplicates(subset=["author", "normalized_title"], keep="first").reset_index(drop=True)
    step("No duplicate author + title", df)

    # ============ 2. Genere ed era
    df = c.assign_author_era(c.add_genre_labels(df))

    # ---- statistiche per macro-genere (PRIMA del filtro single-genre)
    n_g = df["genres"].str.len()
    single_g = df[n_g.eq(1)].assign(genre=lambda d: d["genres"].str[0])
    gstats = (single_g.groupby("genre").agg(docs=("id", "size"), authors=("author", "nunique"))
              .reindex(c.GENRE_COLUMNS, fill_value=0).astype(int))
    gstats.loc["(multiple genres)"] = [int(n_g.ge(2).sum()), df.loc[n_g.ge(2), "author"].nunique()]
    gstats.loc["(no genre)"] = [int(n_g.eq(0).sum()), df.loc[n_g.eq(0), "author"].nunique()]
    gstats["% docs"] = (100 * gstats["docs"] / len(df)).round(1)
    print("\nDocuments and authors per macro-genre:")
    print(gstats.to_string())
    gstats.to_csv(out / "genre_stats.csv")
    plot_genres(gstats, len(df), df["author"].nunique(), out / "genre_distribution.png")

    # ---- genere x era
    s = single_g.copy()
    s["era_str"] = s["era"].astype(object).fillna("n/a")
    ct = pd.crosstab(s["era_str"], s["genre"]).reindex(index=ERA_ORDER, columns=c.GENRE_COLUMNS, fill_value=0)
    print("\nDocuments per era x genre (single-genre documents):")
    print(ct.to_string())
    ct.to_csv(out / "genre_by_era.csv")
    plot_genre_by_era(ct, out / "genre_by_era.png")

    # ---- diagnostica opzionale sui "senza genere"
    if args.diagnose:
        nog = df[n_g.eq(0)]
        for nome, d in (("ALL SPGC", nog), ("EARLY+LATE ONLY", nog[nog["era"].isin([b.ERAS["early"], b.ERAS["late"]])])):
            vuoti = int(d["subjects_list"].str.len().eq(0).sum())
            print(f"\n[{nome}] no genre: {len(d):,} docs, {d['author'].nunique():,} authors; no subject at all: {vuoti:,}")
            subj = d["subjects_list"].explode().dropna().astype(str)
            print(subj.value_counts().head(25).to_string())

    # ---- elenco completo autori per genere (nessuna soglia): file CSV, non stampato
    (single_g.groupby(["genre", "author"]).size().rename("docs").reset_index()
     .sort_values(["genre", "docs"], ascending=[True, False])
     .to_csv(out / "authors_by_genre.csv", index=False))

    # ---- ultimo step dell'imbuto: documenti con UN solo macro-genere
    step("Exactly one macro-genre", single_g)

    # ============ Output imbuto
    t = pd.DataFrame(rows)
    t["removed"] = (-t["docs"].diff()).fillna(0).astype(int)
    t["% of SPGC"] = (100 * t["docs"] / t["docs"].iloc[0]).round(2)
    print("\n" + t.to_string(index=False))
    t.to_csv(out / "funnel.csv", index=False)
    plot_funnel(t, out / "funnel.png")
    print(f"\nSaved in {out.resolve()}")


if __name__ == "__main__":
    main()