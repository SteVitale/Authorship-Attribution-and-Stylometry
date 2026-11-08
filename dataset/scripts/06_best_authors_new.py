"""Find the final fiction+nonfiction authors, counting WORKS (not files).

Steps: split namesakes by birth year -> keep Late Victorian/Edwardian single-genre
documents -> one document per work -> count works per author and genre.

Run (from the scripts folder):
    python 05_find_authors_by_work.py --era late    # Late Victorian/Edwardian (default)
    python 05_find_authors_by_work.py --era early   # Early Victorian
"""
import argparse
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from common import add_genre_labels, assign_author_era, load_metadata, preprocess_metadata

OUT_DIR = Path("../data")
ERAS = {"late": "Late Victorian/Edwardian (1880-1930)",
        "early": "Early Victorian (1830-1880)"}
GENRES = ["fiction", "nonfiction"]
THRESHOLDS = [3, 4, 5, 6, 8]       # min works per author in BOTH genres
REVIEW_MIN = 5                     # authors shown in detail below
SAVE_MIN = 4                       # authors saved to the csv files
TITLES_SHOWN = 5                   # titles printed per author and genre

OLD_12 = [
    "London, Jack", "Galsworthy, John", "Shaw, Bernard", "Bangs, John Kendrick",
    "Bennett, Arnold", "Jerome, Jerome K. (Jerome Klapka)",
    "Maugham, W. Somerset (William Somerset)", "Strindberg, August",
    "Yeats, W. B. (William Butler)", "Wilde, Oscar", "Tagore, Rabindranath",
    "Milne, A. A. (Alan Alexander)",
]

# Titles that often are NOT the author's own writing (collections, retellings, translations)
SUSPECT = re.compile(r"fairy|fables?|arabian nights|translat|anthology|selections|"
                     r"for children|boys'|girls'|reader|dictionary|primer", re.I)


def split_namesakes(df):
    """Authors with several different birth years become different authors: 'Name (year)'."""
    df = df.copy()
    df["authoryearofbirth"] = pd.to_numeric(df["authoryearofbirth"], errors="coerce")
    n_years = df.groupby("author")["authoryearofbirth"].transform("nunique")
    year = df["authoryearofbirth"].map(lambda y: "?" if pd.isna(y) else str(int(y)))
    df.loc[n_years > 1, "author"] = df["author"] + " (" + year + ")"
    return df


def work_key(title):
    t = str(title).split("\n")[0].lower()
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = t.split("\u2014")[0]                     # "Title — Complete"
    t = t.split(":")[0]                          # drop subtitle
    t = re.sub(r"\b(complete|volumes?|vol|parts?)\b.*$", "", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def add_work_id(df, thr=0.9):
    """Same work_id for volumes/parts/'Complete' and near-identical titles of the same author."""
    df = df.copy()
    df["work_key"] = df["title"].apply(work_key)
    reps, ids = {}, []
    for author, key in zip(df["author"], df["work_key"]):
        r = reps.setdefault(author, [])
        for k in r:
            same_numbers = re.findall(r"\d+", key) == re.findall(r"\d+", k)   # "Book 1" != "Book 2"
            if same_numbers and SequenceMatcher(None, key, k).ratio() >= thr:
                key = k
                break
        else:
            r.append(key)
        ids.append(f"{author}|{key}")
    df["work_id"] = ids
    return df


def one_per_work(df):
    """One document per work: the 'Complete' edition if present, else the most downloaded."""
    df = df.copy()
    df["is_complete"] = df["title"].str.contains("complete", case=False)
    df = df.sort_values(["is_complete", "downloads"], ascending=False)
    return df.drop_duplicates("work_id").drop(columns="is_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--era", choices=list(ERAS), default="late")
    args = parser.parse_args()
    ERA = ERAS[args.era]
    print(f"\nEra: {ERA}")

    raw = split_namesakes(load_metadata())
    df = add_genre_labels(preprocess_metadata(raw, verbose=False))
    single = df[df["genres"].str.len().eq(1)].copy()
    single["genre"] = single["genres"].str[0]

    # ---- A. namesakes ----
    ns = sorted(a for a in single["author"].unique() if re.search(r"\((\d{4}|\?)\)$", a))
    print(f"\n[A] Namesake authors split by birth year: {len(ns)}")
    print("    e.g.:", ns[:8])

    # ---- B. how many duplicates were in the old 12-author dataset? ----
    old = add_work_id(single[single["author"].isin(OLD_12)
                             & single["genre"].isin(["fiction", "drama", "nonfiction"])])
    print(f"\n[B] OLD 12-author dataset: {len(old)} files -> {old['work_id'].nunique()} distinct works")
    sizes = old.groupby("work_id").size()
    print("    works with more than one file (top 12):")
    print(sizes[sizes > 1].sort_values(ascending=False).head(12).to_string())

    # ---- C. counts of WORKS, Late Victorian/Edwardian, fiction + nonfiction ----
    era = assign_author_era(single)
    era = era[(era["era"] == ERA) & era["genre"].isin(GENRES)]
    era_ids = add_work_id(era)
    works = one_per_work(era_ids)
    print(f"\n[C] {ERA}, fiction+nonfiction: {len(era)} files -> {len(works)} works")

    table = (works.pivot_table(index="author", columns="genre", values="id",
                               aggfunc="nunique", fill_value=0)
             .reindex(columns=GENRES, fill_value=0))
    rows = []
    for m in THRESHOLDS:
        ok = table[(table >= m).all(axis=1)]
        rows.append({"min_works": m, "authors": len(ok),
                     "fiction": int(ok["fiction"].sum()), "nonfiction": int(ok["nonfiction"].sum()),
                     "min_nonfiction_per_author": int(ok["nonfiction"].min()) if len(ok) else 0})
    print("\n    Authors with >= min_works in BOTH genres:")
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- D. review of the candidates ----
    works["suspect"] = works["title"].str.contains(SUSPECT)
    flags = works.groupby("author")["suspect"].sum()
    cand = table[(table >= SAVE_MIN).all(axis=1)].copy()
    cand["suspect_titles"] = flags.reindex(cand.index).fillna(0).astype(int)
    birth = works.drop_duplicates("author").set_index("author")["birth_year"]
    cand["birth_year"] = birth.reindex(cand.index).astype(int)

    print(f"\n[D] Candidates with >= {REVIEW_MIN} works in both genres (top-download titles):")
    for author in cand[(cand[GENRES] >= REVIEW_MIN).all(axis=1)].index:
        r = cand.loc[author]
        print(f"\n--- {author} | b.{r['birth_year']} | fiction {r['fiction']}, "
              f"nonfiction {r['nonfiction']}, suspect titles {r['suspect_titles']}")
        for g in GENRES:
            sub = works[(works["author"] == author) & (works["genre"] == g)]
            sub = sub.sort_values("downloads", ascending=False).head(TITLES_SHOWN)
            for t in sub["title"]:
                print(f"    {g[:4]}: {str(t)[:90]}")

    sus = works[works["suspect"] & works["author"].isin(cand.index)]
    print(f"\n[E] Suspect titles of the candidates ({len(sus)}):")
    for _, r in sus.head(40).iterrows():
        print(f"    {r['author'][:28]:<28} {r['genre'][:4]}: {str(r['title'])[:80]}")

    # ---- F. files merged into one work (check there are no wrong merges) ----
    grp = era_ids[era_ids["author"].isin(cand.index)].groupby("work_id")["title"].apply(list)
    grp = grp[grp.str.len() > 1]
    print(f"\n[F] Works made of several files, candidates only ({len(grp)}):")
    for wid, titles in grp.head(30).items():
        print(f"    {wid[:60]:<60} <- {' | '.join(t[:35] for t in titles[:3])}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cand.to_csv(OUT_DIR / f"candidates_{args.era}.csv")
    works[works["author"].isin(cand.index)][
        ["author", "genre", "id", "title", "work_id", "downloads", "birth_year"]
    ].to_csv(OUT_DIR / f"candidate_works_{args.era}.csv", index=False)
    print(f"\nSaved {len(cand)} candidate authors (>= {SAVE_MIN} works in both genres) to {OUT_DIR}/*_{args.era}.csv")


if __name__ == "__main__":
    main()