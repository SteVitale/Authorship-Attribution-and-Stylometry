from pathlib import Path
import pandas as pd

df = pd.read_parquet("dataset/en-00000-of-00052-7cda8f63c262acf8.parquet")

# Lunghezza di ogni libro in numero di parole
df["length"] = df["text"].str.split().str.len()

# Estrai l'autore dall'header Gutenberg
df["author"] = df["text"].str.slice(0, 5000).str.extract(
    r'(?im)^.*?\bby\s+([^\r\n]+)'
)

# Lunghezza media dei libri per autore
result = df.groupby("author")["length"].mean().sort_values(ascending=False)
result = df.groupby("author").agg(
    num_books=("id", "count"),
    avg_length=("length", "mean")
).sort_values("avg_length", ascending=False)

print(df[["id", "author", "length"]].head(20))
print(df["author"].isna().sum())