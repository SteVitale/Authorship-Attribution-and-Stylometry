import ast, pandas as pd

meta = pd.read_csv("../Dataset/data/metadata_preprocessed.csv")

def parse_set(s):
    try: return ast.literal_eval(s)
    except Exception: return set()

meta["subj"] = meta["subjects"].apply(parse_set)
meta["lang"] = meta["language"].apply(
    lambda s: (ast.literal_eval(s) or [None])[0] if isinstance(s, str) else None)

AUTHORS = ["Dickens, Charles"] # esattamente come scritti nella colonna author

# parole chiave dei vostri 3 generi: controllate prima con un conteggio dei subjects veri
GENRE_KEYS = {
    "genere_1": ["detective", "mystery"],
    "genere_2": ["science fiction"],
    "genere_3": ["love stories", "humorous"],
}
def genre_of(subj):
    text = " | ".join(subj).lower()
    for g, keys in GENRE_KEYS.items():
        if any(k in text for k in keys):
            return g
    return None

meta["genre"] = meta["subj"].apply(genre_of)
sel = meta[(meta.type == "Text") & (meta.lang == "en") & meta.author.isin(AUTHORS) & meta.genre.notna()]
sel = sel.drop_duplicates(subset=["author", "title"]) # deduplica PRIMA di scaricare

def mirror_paths(n):
    s = str(n)
    d = ("/".join(s[:-1]) or "0") + f"/{s}"
    return [f"{d}/{s}-0.txt", f"cache/epub/{s}/pg{s}.txt.utf8"]

ids = sel["id"].str[2:].astype(int)
with open("data/files_to_get.txt", "w") as f:
    for n in ids:
        f.write("\n".join(mirror_paths(n)) + "\n")
sel.to_csv("data/selected_books.csv", index=False)
print(len(sel), "libri,", sel.genre.value_counts().to_dict())


from src.utils import populate_raw_from_mirror, list_duplicates_in_mirror

dups = list_duplicates_in_mirror(mirror_dir="data/.mirror/")
populate_raw_from_mirror(mirror_dir="data/.mirror/", raw_dir="data/raw/", dups_list=dups)