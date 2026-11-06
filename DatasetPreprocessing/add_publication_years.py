"""
Add the first publication year of each book, using the Open Library search API.

Input : data/selected_books.csv   (made by select_authors.py; needs id, title, author,
        authoryearofbirth, authoryearofdeath, downloads)
Output: data/selected_books_dated.csv  (same columns + year, ol_title, ol_key,
        match_score, year_flags, year_source)

Only the books that are queried end up in the output file, so use --genre / --top_n
to choose them. Recommended for the temporal experiment:

    python add_publication_years.py --genre fiction --top_n 15

Every answer is cached in data/openlibrary_cache.json, so re-running does not query
again (you can interrupt and resume). Dates from Open Library are NOT reliable:
check every row with a non-empty year_flags, and fix them in a CSV with columns
id,year (e.g. data/year_overrides.csv) passed with --overrides.

year_flags:
  no_match         no Open Library result with the author's surname
  low_match        best title similarity < 0.85
  ambiguous_years  equally good candidates with years more than 5 apart
  year_missing     the best match has no first_publish_year
  before_age_15    year < author's birth year + 15
  after_death      year > author's death year (can be legitimate: posthumous works)
"""
import argparse
import difflib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

USER_AGENT = "hlt-authorship-project/0.1 (university course project)"
FIELDS = "key,title,author_name,first_publish_year"


# ----------------------------------------------------------------- text helpers
def norm(text):
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def clean_title(title):
    """Gutenberg title -> short title usable as a search query."""
    t = str(title).split("\n")[0]
    t = re.sub(r"\s*\((?:of|vol|volume)\b[^)]*\)", "", t, flags=re.I)      # "(of 2)"
    t = re.sub(r",?\s*\bvol(?:ume)?\.?\s+[0-9IVXL]+\b.*$", "", t, flags=re.I)  # ", Volume 1 ..."
    t = re.split(r"[:;]", t)[0]                                              # subtitle
    t = re.sub(r"\s+", " ", t).strip(" ,.-–—")
    return t or str(title).split("\n")[0]


def surname(author):
    """'Yeats, W. B. (William Butler)' -> 'Yeats'."""
    return str(author).split(",")[0].strip()


def similarity(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    score = difflib.SequenceMatcher(None, a, b).ratio()
    if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)):
        score = max(score, 0.88)          # "A Christmas Carol" vs "A Christmas Carol in Prose"
    return score


# ----------------------------------------------------------------- Open Library
def query_openlibrary(title, last_name, base_url, limit, retries=3):
    params = urllib.parse.urlencode(
        {"title": title, "author": last_name, "fields": FIELDS, "limit": limit})
    url = f"{base_url.rstrip('/')}/search.json?{params}"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8")).get("docs", [])
        except urllib.error.HTTPError as e:
            wait = 15 * attempt if e.code == 429 else 2 ** attempt
            print(f"  HTTP {e.code} for '{title}' (attempt {attempt}/{retries})", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            wait = 2 ** attempt
            print(f"  {type(e).__name__}: {e} for '{title}' (attempt {attempt}/{retries})",
                  file=sys.stderr)
        if attempt < retries:
            time.sleep(wait)
    return None                            # failed: not cached, will be retried next run


def best_match(docs, title, last_name):
    """Pick the Open Library work that best matches; return a dict of results."""
    cands = []
    for d in docs or []:
        authors = " ".join(norm(a) for a in d.get("author_name", []))
        if norm(last_name) not in authors:
            continue
        cands.append((similarity(title, d.get("title", "")), d))
    if not cands:
        return {"flags": ["no_match"]}
    best = max(s for s, _ in cands)
    top = [(s, d) for s, d in cands if s >= best - 0.02]
    dated = [(s, d) for s, d in top if d.get("first_publish_year")]
    flags = []
    if best < 0.85:
        flags.append("low_match")
    if not dated:
        flags.append("year_missing")
        s, d = top[0]
        return {"flags": flags, "score": s, "ol_title": d.get("title"), "ol_key": d.get("key")}
    years = [d["first_publish_year"] for _, d in dated]
    if max(years) - min(years) > 5:
        flags.append("ambiguous_years")
    s, d = min(dated, key=lambda sd: sd[1]["first_publish_year"])   # earliest = first publication
    return {"flags": flags, "score": s, "year": int(d["first_publish_year"]),
            "ol_title": d.get("title"), "ol_key": d.get("key")}


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", default="data/selected_books.csv")
    ap.add_argument("-o", "--output", default="data/selected_books_dated.csv")
    ap.add_argument("--genre", default=None, help="keep only this genre (e.g. fiction)")
    ap.add_argument("--top_n", type=int, default=0,
                    help="per author, keep the N most downloaded books (0 = all)")
    ap.add_argument("--cache", default="data/openlibrary_cache.json")
    ap.add_argument("--overrides", default="data/year_overrides.csv",
                    help="optional CSV with columns id,year to correct dates by hand")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between queries")
    ap.add_argument("--limit", type=int, default=10, help="results requested per query")
    ap.add_argument("--base_url", default="https://openlibrary.org")
    args = ap.parse_args()

    books = pd.read_csv(args.input)
    if args.genre:
        books = books[books["genre"] == args.genre]
    if args.top_n > 0:
        books = (books.sort_values("downloads", ascending=False)
                      .groupby("author", sort=False).head(args.top_n))
    books = books.sort_values(["period", "author", "title"]).reset_index(drop=True)
    print(f"{len(books)} books to date")

    cache = {}
    if os.path.isfile(args.cache):
        with open(args.cache, encoding="utf-8") as f:
            cache = json.load(f)

    rows = []
    for i, b in books.iterrows():
        title, last = clean_title(b["title"]), surname(b["author"])
        key = f"{title}|{last}"
        if key not in cache:
            docs = query_openlibrary(title, last, args.base_url, args.limit)
            if docs is not None:
                cache[key] = docs
                os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
                with open(args.cache, "w", encoding="utf-8") as f:
                    json.dump(cache, f)
            time.sleep(args.sleep)
            print(f"  [{i + 1}/{len(books)}] {last}: {title}", end="\r")
        res = best_match(cache.get(key), title, last) if key in cache else {"flags": ["no_match"]}
        flags = list(res["flags"])
        year = res.get("year")
        if year is not None:
            if pd.notna(b["authoryearofbirth"]) and year < b["authoryearofbirth"] + 15:
                flags.append("before_age_15")
            if pd.notna(b["authoryearofdeath"]) and year > b["authoryearofdeath"]:
                flags.append("after_death")
        rows.append({"year": year, "ol_title": res.get("ol_title"), "ol_key": res.get("ol_key"),
                     "match_score": round(res["score"], 2) if "score" in res else None,
                     "year_flags": ";".join(flags), "year_source": "openlibrary"})
    print()

    out = pd.concat([books, pd.DataFrame(rows)], axis=1)

    if os.path.isfile(args.overrides):
        ov = pd.read_csv(args.overrides).set_index("id")["year"]
        hit = out["id"].isin(ov.index)
        out.loc[hit, "year"] = out.loc[hit, "id"].map(ov)
        out.loc[hit, ["year_flags", "year_source"]] = ["", "manual"]
        print(f"{int(hit.sum())} years overridden from {args.overrides}")

    out["year"] = out["year"].astype("Int64")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out.to_csv(args.output, index=False)

    # ---- summary
    dated = out["year"].notna()
    flagged = out["year_flags"].fillna("") != ""
    print(f"With a year: {int(dated.sum())}/{len(out)} | to check by hand: {int(flagged.sum())}")
    summary = out.groupby("author", sort=False).agg(
        n=("id", "size"), dated=("year", "count"), flagged=("year_flags", lambda s: int((s != "").sum())),
        min_year=("year", "min"), median_year=("year", "median"), max_year=("year", "max"))
    print(summary.to_string())
    if flagged.any():
        print("\nRows to check (author | title | year | flags):")
        for _, r in out[flagged].iterrows():
            print(f"  {surname(r['author'])} | {clean_title(r['title'])[:45]} | {r['year']} | {r['year_flags']}")
    print("Saved in", args.output)


if __name__ == "__main__":
    main()