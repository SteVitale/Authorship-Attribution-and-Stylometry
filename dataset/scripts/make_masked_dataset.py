#!/usr/bin/env python3
"""make_masked_dataset.py - build masked versions of the authorship dataset, .txt -> .txt.

Standalone: it depends on nothing but the Python standard library (+ spaCy and its English
model, only when a masking version is requested).

    python make_masked_dataset.py --input  <dataset_splits> --output <masked_dataset>
    python make_masked_dataset.py --describe          # print the exact definition of every version
    python make_masked_dataset.py --verify <masked_dataset>/ner    # re-check a finished version

INPUT  = the folder written by `10_optimize_genre_split.py --download`:
             dataset_manifest.csv   (needs: split, author, gutenberg_id, status)
             <split>/<author>/<gutenberg_id>.txt
OUTPUT = one complete copy of the dataset per version, same layout, same manifest:
             <output>/none/      <output>/ner/      <output>/content/
             each with: dataset_manifest.csv, masking_report.csv, masking_info.json, <split>/<author>/<id>.txt
         Every folder can be used on its own as a dataset_splits folder.

GUARANTEES
  * The input folder is only ever READ.
  * Each version is built in a hidden `.<version>.partial` folder, verified, and only then moved
    into place. If anything fails there is no `dataset_manifest.csv`, so an incomplete dataset can
    never be mistaken for a valid one (and an existing good version is never damaged).
  * Deterministic: same input + same spaCy model => byte-identical output. `masking_info.json`
    stores a `dataset_fingerprint`: if two people get the same fingerprint they have the same dataset.
  * Line endings are normalized to "\\n" (and a leading BOM is dropped); nothing else about the
    text layout is touched. Files are read/written as strict UTF-8.
  * Placeholders already present in a book are counted and reported (they would be ambiguous).
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ALL_VERSIONS = ("none", "ner", "content")

# --------------------------------------------------------------------------
# Exact definitions (everything that defines a version is in this block)
# --------------------------------------------------------------------------
# Named-entity labels masked by "ner" (spaCy OntoNotes label set).
ENTITY_LABELS = frozenset({
    "PERSON", "GPE", "LOC", "ORG", "NORP", "FAC", "EVENT", "WORK_OF_ART", "LAW", "PRODUCT",
    "DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "MONEY", "PERCENT",
})
# Extra part-of-speech tags masked by "ner" (the token "I" is never masked).
NAME_POS = frozenset({"PROPN", "NUM"})
# Part-of-speech tags masked by "content" as [<POS>] (the token "I" is never masked).
CONTENT_POS = ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")
MASK = "[MASK]"
PLACEHOLDER_TAGS = ("MASK", "NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")
PLACEHOLDER_RE = re.compile(r"\[(?:" + "|".join(PLACEHOLDER_TAGS) + r")\]")
COLLAPSE_RE = re.compile(r"\[MASK\](?:[ \t]*\[MASK\])+")     # same-line runs only; line breaks are kept
SPACY_DISABLE = ["parser", "lemmatizer"]                    # tagger + attribute ruler + NER are kept
PIECE_CHARS = 100_000                                       # spaCy is run on pieces of <= 100,000 chars

DEFINITIONS = f"""\
CLEANING (default; disable with --no-clean) - applied to every version, before masking
  1. drop the Project Gutenberg header (everything up to the START line) and the footer
     (from the END line on, and the final "End of the Project Gutenberg ..." line);
  2. drop the transcriber credit paragraph ("Produced by ...") if it is in the first 2000 characters;
  3. unwrap Project Gutenberg underscore italics (_word_ -> word) so the tagger/NER are not misled;
  4. delete the author's own name (surname, optionally preceded by forenames/initials, optional
     possessive 's) wherever it appears in his/her books, case-insensitive, avoiding double spaces.
  This is a leakage guard: without it the file would say "by <author>".

VERSION none
  The cleaned text, otherwise untouched.

VERSION ner     (entity + proper/numeric masking)
  A token is replaced by {MASK} if
    (a) it is inside a spaCy named entity whose label is one of:
        {", ".join(sorted(ENTITY_LABELS))}
        -> persons, places, organizations, groups, events, works, laws, products AND dates,
           times, quantities, money, percentages, cardinal/ordinal numbers. The WHOLE entity
           span is masked, so function words inside it ("the", "of", "in") disappear too
           (e.g. "in the morning" -> "in [MASK]" when spaCy tags "the morning" as TIME);
    or (b) its part of speech is PROPN (proper noun) or NUM (number), except the word "I".
  Everything else is left as it is. Consecutive {MASK} on the same line (with or without spaces)
  collapse into one {MASK}; line breaks are never removed. Whitespace is preserved.

VERSION content  (pure content-POS masking)
  Every token whose part of speech is one of {", ".join(CONTENT_POS)} (except "I") is replaced by
  [NOUN], [PROPN], [VERB], [ADJ], [ADV], or [NUM], regardless of spaCy's stop-word list.
  What survives: pure function-word POS tags (DET, ADP, PRON, CCONJ, SCONJ, AUX, PART, INTJ),
  "I", punctuation, and all whitespace. POS placeholders never collapse.

SPACY
  Model: en_core_web_sm, components disabled: {", ".join(SPACY_DISABLE)}. Tags depend on the spaCy
  and model versions (recorded in masking_info.json). spaCy is run on pieces of at most
  {PIECE_CHARS:,} characters (cut at a blank line, a line break or a space).
  The tagger makes mistakes, especially on archaic English: masking is approximate.
"""


# --------------------------------------------------------------------------
# Gutenberg cleaning
# --------------------------------------------------------------------------
START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", re.I)
START_OLD = re.compile(r"\*END\*?\s*THE SMALL PRINT[^\n]*\n", re.I)
END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
CREDIT = re.compile(r"^[ \t*]*(?:Produced by|E-?text prepared by|Etext produced|Transcribed)"
                    r"[^\n]*(?:\n(?![ \t]*\n)[^\n]*)*", re.I | re.M)
FOOTER = re.compile(r"^[ \t]*End of (?:the )?Project Gutenberg", re.I | re.M)
ITALICS = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")


def strip_gutenberg(text: str):
    """Drop header, credits, footer and Gutenberg underscore italics. Returns (text, header_found, footer_found)."""
    header = footer = False
    m = START.search(text) or START_OLD.search(text)
    if m:
        text, header = text[m.end():], True
    m = END.search(text)
    if m:
        text, footer = text[:m.start()], True
    m = CREDIT.search(text)
    if m and m.start() < 2000:
        text = text[:m.start()] + text[m.end():]
    m = FOOTER.search(text)
    if m:
        text = text[:m.start()]
    text = ITALICS.sub(r"\1", text)
    return text, header, footer


def _clean_removed_match(m: re.Match) -> str:
    """Keep a single space only when horizontal spaces bordered both sides of the deleted name."""
    lead, trail = m.group(1), m.group(2)
    return " " if (lead and trail) else ""


def remove_author_name(text: str, author: str):
    """Delete the author's name ("Bennett", "Arnold Bennett", "A. Bennett's"...). Returns (text, n_removed)."""
    name = re.sub(r"^\d+_", "", author)                       # drop numeric prefix
    if "," in name:
        surname, fore = [p.strip() for p in name.split(",", 1)]
    else:
        *fore_parts, surname = name.split() or [""]
        fore = " ".join(fore_parts)
    if not surname:
        return text, 0
    forenames = re.sub(r"[()]", " ", fore).split()

    prefix = r"(?:(?-i:[A-Z])\.\s*)*"                         # initials: "G. B. "
    if forenames:
        names = "|".join(re.escape(f) for f in sorted(forenames, key=len, reverse=True))
        prefix += rf"(?:(?:{names})\s+)*"
    pattern = re.compile(rf"([ \t]*)\b{prefix}{re.escape(surname)}\b(?:['’]s)?([ \t]*)", re.I)
    return pattern.subn(_clean_removed_match, text)


def normalize_text(text: str) -> str:
    """Line endings -> "\\n"; drop a leading BOM. Nothing else."""
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


# --------------------------------------------------------------------------
# Masking
# --------------------------------------------------------------------------
def split_text(text: str, limit: int) -> list:
    """Cut a text into contiguous pieces of <= `limit` chars (at a blank line / line break / space if possible)."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start:
                end = cut
        pieces.append(text[start:end])
        start = end
    return pieces


def render(doc, version: str):
    """Text of a spaCy Doc with the replacements of `version` ("ner" or "content").

    Returns (text, number_of_replaced_tokens). Collapsing of [MASK] runs is done later, on the whole book.
    """
    if version not in ("ner", "content"):
        raise ValueError(f"unknown masking version: {version}")

    in_entity = set()
    if version == "ner":
        for ent in doc.ents:
            if ent.label_ in ENTITY_LABELS:
                in_entity.update(range(ent.start, ent.end))

    out, replaced = [], 0
    for tok in doc:
        if version == "ner" and (tok.i in in_entity or (tok.pos_ in NAME_POS and tok.text != "I")):
            new = MASK
        elif version == "content" and tok.pos_ in CONTENT_POS and tok.text != "I":
            new = f"[{tok.pos_}]"
        else:
            out.append(tok.text_with_ws)
            continue
        out.append(new + tok.whitespace_)
        replaced += 1
    return "".join(out), replaced


def mask_book(nlp, text: str, versions: list):
    """Mask one cleaned book in every requested masking version with ONE spaCy pass.

    Returns ({version: text}, stats) where stats holds word_tokens and replaced_<version>.
    """
    pieces = split_text(text, PIECE_CHARS)
    if "".join(pieces) != text:
        raise RuntimeError("internal error: text pieces do not rebuild the book")
    parts = {v: [] for v in versions}
    replaced = {v: 0 for v in versions}
    word_tokens = 0
    for piece, doc in zip(pieces, nlp.pipe(pieces, batch_size=4)):
        if "".join(t.text_with_ws for t in doc) != piece:
            raise RuntimeError("spaCy tokens do not rebuild the text (refusing to write a corrupted book)")
        word_tokens += sum(1 for t in doc if not (t.is_space or t.is_punct))
        for v in versions:
            piece_text, n = render(doc, v)
            parts[v].append(piece_text)
            replaced[v] += n
    texts = {
        v: (COLLAPSE_RE.sub(MASK, "".join(parts[v])) if v == "ner" else "".join(parts[v]))
        for v in versions
    }
    return texts, {"word_tokens": word_tokens, **{f"replaced_{v}": replaced[v] for v in versions}}


# --------------------------------------------------------------------------
# Files, manifest, fingerprint
# --------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_author_directory(author) -> str:
    """Same rule used by the dataset script to turn an author name into a folder name."""
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def fingerprint(entries) -> str:
    """Hash of the whole dataset: sorted (relative path, sha256 of the file) pairs."""
    blob = "\n".join(f"{rel}\t{sha}" for rel, sha in sorted(entries))
    return sha256_bytes(blob.encode("utf-8"))


def load_manifest(root: Path):
    """Read the input manifest. Returns (fieldnames, rows sorted by split/author/id, n_failed_skipped)."""
    path = root / "dataset_manifest.csv"
    if not path.is_file():
        raise SystemExit(f"ERROR: manifest not found: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    missing = {"split", "author", "gutenberg_id", "status"} - set(fields)
    if missing:
        raise SystemExit(f"ERROR: manifest lacks columns {sorted(missing)}")
    kept = [r for r in rows if r["status"] != "failed"]
    keys = set()
    for r in kept:
        for field in ("split", "author", "gutenberg_id"):
            if not r[field].strip():
                raise SystemExit(f"ERROR: empty '{field}' in manifest row {r}")
        if Path(r["split"]).name != r["split"] or Path(r["gutenberg_id"]).name != r["gutenberg_id"]:
            raise SystemExit(f"ERROR: unsafe path component in manifest row {r}")
        key = (r["split"], safe_author_directory(r["author"]), r["gutenberg_id"])
        if key in keys:
            raise SystemExit(f"ERROR: duplicated document in manifest: {key}")
        keys.add(key)
    kept.sort(key=lambda r: (r["split"], r["author"], r["gutenberg_id"]))
    return fields, kept, len(rows) - len(kept)


REPORT_FIELDS = [
    "split", "author", "gutenberg_id", "path", "chars_raw", "chars_clean", "header_found",
    "footer_found", "author_name_removed", "preexisting_placeholders", "word_tokens",
    "replaced_tokens", "replaced_share",
    *[f"n_{p}" for p in PLACEHOLDER_TAGS],
    "sha256_input", "sha256_output",
]


def manifest_name(info_or_limit) -> str:
    limited = info_or_limit if isinstance(info_or_limit, bool) else bool(info_or_limit.get("limit"))
    return "dataset_manifest.SAMPLE.csv" if limited else "dataset_manifest.csv"


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def verify_version_dir(folder: Path) -> list:
    """Re-check a finished version folder from disk. Returns the list of problems (empty = OK)."""
    problems = []
    info_path = folder / "masking_info.json"
    if not info_path.is_file():
        return [f"{info_path} not found"]
    info = json.loads(info_path.read_text(encoding="utf-8"))
    mpath, rpath = folder / info["manifest_file"], folder / "masking_report.csv"
    for p in (mpath, rpath):
        if not p.is_file():
            problems.append(f"missing {p.name}")
    if problems:
        return problems
    with open(rpath, newline="", encoding="utf-8") as f:
        report = list(csv.DictReader(f))
    with open(mpath, newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    if len(report) != len(manifest) or len(report) != info["n_documents"]:
        problems.append(f"document counts differ: report {len(report)}, manifest {len(manifest)}, info {info['n_documents']}")
    entries = []
    for r in report:
        p = folder / r["path"]
        if not p.is_file():
            problems.append(f"missing file {r['path']}")
            continue
        sha = sha256_bytes(p.read_bytes())
        if sha != r["sha256_output"]:
            problems.append(f"content changed: {r['path']}")
        entries.append((r["path"], sha))
    on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*.txt")}
    extra = on_disk - {r["path"] for r in report}
    if extra:
        problems.append(f"{len(extra)} unexpected .txt file(s), e.g. {sorted(extra)[0]}")
    if fingerprint(entries) != info["dataset_fingerprint"]:
        problems.append("dataset_fingerprint does not match the files")
    return problems


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
def fmt_time(seconds: float) -> str:
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"


def inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def load_spacy(model: str):
    try:
        import spacy
    except ImportError:
        raise SystemExit("ERROR: spaCy is not installed (needed for the 'ner' and 'content' versions).\n"
                         "       pip install spacy && python -m spacy download en_core_web_sm")
    try:
        nlp = spacy.load(model, disable=SPACY_DISABLE)
    except OSError:
        raise SystemExit(f"ERROR: spaCy model '{model}' not found.  python -m spacy download {model}")
    return spacy, nlp


def generate(args):
    in_root, out_root = Path(args.input).resolve(), Path(args.output).resolve()
    if not in_root.is_dir():
        raise SystemExit(f"ERROR: input folder not found: {in_root}")
    if inside(out_root, in_root) or inside(in_root, out_root):
        raise SystemExit("ERROR: input and output folders must be separate (neither inside the other).")
    versions = list(dict.fromkeys(args.versions))
    mask_versions = [v for v in versions if v != "none"]

    # Refuse to touch an existing version unless it is ours and --overwrite was given
    for v in versions:
        final = out_root / v
        if final.exists() and any(final.iterdir()):
            if not args.overwrite:
                raise SystemExit(f"ERROR: {final} already exists. Use --overwrite to rebuild it.")
            if not (final / "masking_info.json").is_file():
                raise SystemExit(f"ERROR: {final} exists but was not created by this tool: refusing to delete it.")

    fields, rows, n_failed_skipped = load_manifest(in_root)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("ERROR: no documents to process.")

    spacy_mod, nlp = (load_spacy(args.spacy_model) if mask_versions else (None, None))
    clean = not args.no_clean

    out_root.mkdir(parents=True, exist_ok=True)
    partial = {v: out_root / f".{v}.partial" for v in versions}
    for d in partial.values():
        if d.exists():
            shutil.rmtree(d)                              # stale folder of a crashed run (name is ours)
        d.mkdir()
    reports = {v: [] for v in versions}
    out_entries = {v: [] for v in versions}
    failures, t0 = [], time.time()

    for k, row in enumerate(rows, 1):
        author, doc_id = row["author"], row["gutenberg_id"]
        rel = f"{row['split']}/{safe_author_directory(author)}/{doc_id}.txt"
        src = in_root / rel
        try:
            if not src.is_file():
                raise FileNotFoundError(f"input file not found: {src}")
            raw_bytes = src.read_bytes()
            raw = normalize_text(raw_bytes.decode("utf-8"))        # strict UTF-8: fail loudly, never guess
            header = footer = False
            removed = 0
            text = raw
            if clean:
                text, header, footer = strip_gutenberg(text)
                text, removed = remove_author_name(text, author)
            pre = len(PLACEHOLDER_RE.findall(text))
            texts, stats = ({"none": text}, {})
            if mask_versions:
                masked, stats = mask_book(nlp, text, mask_versions)
                texts.update(masked)

            for v in versions:
                data = texts[v].encode("utf-8")
                dest = partial[v] / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                sha_out = sha256_bytes(data)
                replaced = stats.get(f"replaced_{v}", "")
                words = stats.get("word_tokens", "")
                reports[v].append({
                    "split": row["split"], "author": author, "gutenberg_id": doc_id, "path": rel,
                    "chars_raw": len(raw), "chars_clean": len(text),
                    "header_found": int(header), "footer_found": int(footer),
                    "author_name_removed": removed, "preexisting_placeholders": pre,
                    "word_tokens": words, "replaced_tokens": replaced,
                    "replaced_share": f"{replaced / words:.4f}" if words and replaced != "" else "",
                    **{f"n_{p}": texts[v].count(f"[{p}]") for p in PLACEHOLDER_TAGS},
                    "sha256_input": sha256_bytes(raw_bytes), "sha256_output": sha_out,
                })
                out_entries[v].append((rel, sha_out))
        except Exception as exc:                          # collect, keep going, fail at the end
            failures.append((rel, f"{type(exc).__name__}: {exc}"))
        if k == 1 or k % 10 == 0 or k == len(rows):
            elapsed = time.time() - t0
            print(f"[{k}/{len(rows)} | {fmt_time(elapsed)} | ETA {fmt_time(elapsed / k * (len(rows) - k))}] {rel}",
                  flush=True)

    def cleanup():
        for d in partial.values():
            shutil.rmtree(d, ignore_errors=True)

    if failures:
        cleanup()
        print(f"\nERROR: {len(failures)} document(s) failed, NOTHING was written:", file=sys.stderr)
        for rel, msg in failures[:20]:
            print(f"  {rel}: {msg}", file=sys.stderr)
        raise SystemExit(1)

    definition_lines = DEFINITIONS
    for v in versions:
        d = partial[v]
        out_fields = fields
        with open(d / manifest_name(bool(args.limit)), "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                new = dict(row)
                if "local_path" in new:                   # the original is an absolute, non-portable path
                    new["local_path"] = f"{row['split']}/{safe_author_directory(row['author'])}/{row['gutenberg_id']}.txt"
                writer.writerow(new)
        with open(d / "masking_report.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(reports[v])
        info = {
            "version": v, "cleaning": clean,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "spacy": spacy_mod.__version__ if spacy_mod else None,
            "spacy_model": (f"{args.spacy_model} {nlp.meta.get('version')}" if nlp else None),
            "spacy_disabled_components": SPACY_DISABLE if nlp else None,
            "input_folder_name": in_root.name, "n_documents": len(rows), "limit": args.limit or None,
            "manifest_file": manifest_name(bool(args.limit)),
            "n_failed_skipped_from_input_manifest": n_failed_skipped,
            "dataset_fingerprint": fingerprint(out_entries[v]),
            "definitions": definition_lines,
        }
        (d / "masking_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

        problems = verify_version_dir(d)                  # re-read everything from disk before committing
        if problems:
            cleanup()
            raise SystemExit("ERROR: self-check failed, nothing was written:\n  " + "\n  ".join(problems[:10]))

    for v in versions:                                    # commit: only now the real folders appear
        final = out_root / v
        if final.exists():
            shutil.rmtree(final)
        os.replace(partial[v], final)

    print("\nDONE. Output:", out_root)
    for v in versions:
        rep = reports[v]
        no_header = sum(1 for r in rep if clean and not r["header_found"])
        short = sum(1 for r in rep if r["chars_clean"] < 1000)
        pre = sum(1 for r in rep if r["preexisting_placeholders"])
        shares = [float(r["replaced_share"]) for r in rep if r["replaced_share"] != ""]
        line = f"  {v:8} {len(rep)} books | fingerprint {fingerprint(out_entries[v])[:16]}"
        if shares:
            line += f" | masked tokens: mean {100 * sum(shares) / len(shares):.1f}% of the words"
        print(line)
        if no_header:
            print(f"    WARNING: {no_header} book(s) with no Gutenberg header found (see masking_report.csv, header_found=0): "
                  "check them by hand, the header may still be there.")
        if short:
            print(f"    WARNING: {short} book(s) shorter than 1000 characters after cleaning (see chars_clean).")
        if pre:
            print(f"    WARNING: {pre} book(s) already contain placeholders in the original text (see preexisting_placeholders).")
    if args.limit:
        print(f"\nNOTE: --limit {args.limit}: this is a SAMPLE. The manifest is named dataset_manifest.SAMPLE.csv "
              "on purpose, so that pipelines cannot read it as a full dataset.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build masked versions of the dataset (.txt -> .txt).",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="dataset_splits folder (with dataset_manifest.csv)")
    parser.add_argument("--output", help="folder where the versions are created (one sub-folder per version)")
    parser.add_argument("--versions", nargs="+", choices=ALL_VERSIONS, default=list(ALL_VERSIONS),
                        help="default: none ner content")
    parser.add_argument("--no-clean", action="store_true",
                        help="do NOT remove Gutenberg header/footer and the author's name (not recommended)")
    parser.add_argument("--overwrite", action="store_true", help="rebuild versions created by this tool")
    parser.add_argument("--limit", type=int, help="process only the first N books (SAMPLE, for quick manual checks)")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--describe", action="store_true", help="print the exact definition of every version and exit")
    parser.add_argument("--verify", metavar="VERSION_DIR", help="re-check a finished version folder and exit")
    args = parser.parse_args(argv)

    if args.describe:
        print(DEFINITIONS)
        return 0
    if args.verify:
        problems = verify_version_dir(Path(args.verify))
        if problems:
            print("VERIFY FAILED:\n  " + "\n  ".join(problems))
            return 1
        print("VERIFY OK")
        return 0
    if not args.input or not args.output:
        parser.error("--input and --output are required")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    generate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())