import pandas as pd
from common import load_metadata, preprocess_metadata, add_genre_labels, assign_author_era, add_work_id

GENRES = ["fiction", "drama", "nonfiction"]
df = assign_author_era(add_genre_labels(preprocess_metadata(load_metadata(), verbose=False)))
df = df[df["era"] == "Late Victorian/Edwardian (1880-1930)"]

single = df[df["genres"].str.len().eq(1)].copy()
single["genre"] = single["genres"].str[0]
table = (single[single["genre"].isin(GENRES)]
         .pivot_table(index="author", columns="genre", values="id",
                      aggfunc="nunique", fill_value=0)
         .reindex(columns=GENRES, fill_value=0))

rows = []
for min_docs in [2, 3, 4, 5, 6]:
    for min_genres in [2, 3]:
        ok = table[(table >= min_docs).sum(axis=1) >= min_genres]
        rows.append({"min_docs": min_docs, "min_genres": min_genres,
                     "authors": len(ok), "docs": int(ok.sum().sum()),
                     **{f"docs_{g}": int(ok[g].sum()) for g in GENRES}})
print(pd.DataFrame(rows).to_string(index=False))
min_docs = 5
ok = table[(table >= min_docs).sum(axis=1) >= 2]
pattern = ok.apply(lambda r: "+".join(g for g in GENRES if r[g] >= min_docs), axis=1)
print(pattern.value_counts())
print(ok.assign(pattern=pattern).sort_values("pattern").to_string())
for m in [4, 5, 6, 8]:
    ok = table[(table["fiction"] >= m) & (table["nonfiction"] >= m)]
    print(m, "authors:", len(ok), "fiction:", int(ok["fiction"].sum()),
          "nonfiction:", int(ok["nonfiction"].sum()),
          "min nonfiction per author:", int(ok["nonfiction"].min()))


for a in ["Churchill, Winston", "James, Henry", "Lang, Andrew", "Paine, Albert Bigelow"]:
    print("\n", a)
    print(single[single["author"] == a].groupby("genre").head(8)[["genre", "title"]].to_string(index=False))

b = df.groupby("author")["authoryearofbirth"].nunique()
print(b[b > 1])
