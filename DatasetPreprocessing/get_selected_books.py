"""
Download only a chosen subset of Project Gutenberg books.

Use this instead of get_data.py: get_data.py mirrors ALL of Project Gutenberg,
this script asks rsync only for the files of the books listed in a CSV
(column "id", values like PG1342 or 1342, e.g. data/selected_books.csv).

Each book ends up in

    data/books/PG<id>_raw.txt

which is the naming process_data.py expects, so afterwards:

    python process_data.py -r data/books/

Files are COPIED, not hard-linked (hard links fail on exFAT/FAT32 drives).
If a book exists both as <id>-0.txt and as pg<id>.txt.utf8, the -0.txt one is
kept (same rule as the original pipeline).

Examples
--------
    python get_selected_books.py --dry_run        # only lists what rsync would fetch
    python get_selected_books.py                  # real download
    python get_selected_books.py -s my_ids.txt    # plain text file, one id per line
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys

RSYNC_SOURCE = "gutenberg.pglaf.org::gutenberg/"
# rsync exit codes 23 and 24 mean "some requested files do not exist / vanished":
# expected here, because we ask for both possible file names of every book.
OK_RSYNC_CODES = (0, 23, 24)


def mirror_candidates(pg_number):
    """Paths (relative to the PG mirror root) where the UTF-8 text of a book
    can be, in order of preference."""
    s = str(pg_number)
    folder = "/".join(s[:-1]) or "0"          # 11871 -> 1/1/8/7 ; 5 -> 0
    return [f"{folder}/{s}/{s}-0.txt",
            f"cache/epub/{s}/pg{s}.txt.utf8"]


def read_ids(path):
    """Read PG numbers from a CSV with an 'id' column, or from a text file."""
    raw_ids = []
    with open(path, newline="", encoding="utf-8") as f:
        if path.lower().endswith(".csv"):
            reader = csv.DictReader(f)
            if "id" not in (reader.fieldnames or []):
                sys.exit("The CSV '%s' has no 'id' column (columns: %s)"
                         % (path, reader.fieldnames))
            raw_ids = [row["id"] for row in reader]
        else:
            raw_ids = f.read().split()

    ids = set()
    for raw in raw_ids:
        raw = raw.strip()
        if raw.upper().startswith("PG"):
            raw = raw[2:]
        if raw.isdigit():
            ids.add(int(raw))
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser(
        description="Download only the selected Project Gutenberg books.")
    ap.add_argument("-s", "--selected", default="data/selected_books.csv",
                    help="CSV with an 'id' column (PG1342) or a text file with one id per line.")
    ap.add_argument("-o", "--books_dir", default="data/books/",
                    help="Where PG<id>_raw.txt files are written.")
    ap.add_argument("-m", "--mirror", default="data/.mirror_selected/",
                    help="Temporary folder for rsync (deleted at the end).")
    ap.add_argument("--keep_mirror", action="store_true",
                    help="Do not delete the temporary rsync folder.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Download again books already present in books_dir.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Ask rsync what it would transfer, without copying into books_dir.")
    args = ap.parse_args()

    # folders needed here and by process_data.py
    for d in (args.books_dir, args.mirror, "data/text", "data/tokens",
              "data/counts", "metadata"):
        os.makedirs(d, exist_ok=True)

    ids = read_ids(args.selected)
    if not ids:
        sys.exit("No valid ids found in '%s'." % args.selected)

    todo = [n for n in ids
            if args.overwrite
            or not os.path.isfile(os.path.join(args.books_dir, "PG%d_raw.txt" % n))]
    print("%d books selected, %d already in %s, %d to download"
          % (len(ids), len(ids) - len(todo), args.books_dir, len(todo)))

    found, missing = [], []
    if todo:
        # 1) exact list of files for rsync (both possible names of each book)
        list_path = os.path.join(args.mirror, "files_to_get.txt")
        with open(list_path, "w") as f:
            for n in todo:
                f.write("\n".join(mirror_candidates(n)) + "\n")

        # 2) download only those files. No -a: it tries to keep permissions and
        #    owners, which exFAT/FAT32 do not support.
        cmd = ["rsync", "-Rtv", "--modify-window=1", "--partial",
               "--files-from=" + list_path]
        if args.dry_run:
            cmd.append("--dry-run")
        cmd += [RSYNC_SOURCE, args.mirror]
        rc = subprocess.call(cmd)
        if rc not in OK_RSYNC_CODES:
            sys.exit("rsync failed with exit code %d (network, firewall on "
                     "port 873, or disk problem). Nothing was copied." % rc)
        if args.dry_run:
            print("Dry run: nothing copied into %s" % args.books_dir)
            return

        # 3) flatten: copy one file per book into books_dir with the PG name
        for n in todo:
            source = next((p for p in (os.path.join(args.mirror, c)
                                       for c in mirror_candidates(n))
                           if os.path.isfile(p)), None)
            if source is None:
                missing.append(n)
                continue
            shutil.copyfile(source,
                            os.path.join(args.books_dir, "PG%d_raw.txt" % n))
            found.append(n)

        if not args.keep_mirror:
            shutil.rmtree(args.mirror, ignore_errors=True)

    print("Downloaded: %d | not found on the mirror: %d" % (len(found), len(missing)))
    if missing:
        miss_path = os.path.join(args.books_dir, "_missing.txt")
        with open(miss_path, "w") as f:
            f.write("\n".join("PG%d" % n for n in missing) + "\n")
        print("Missing ids (no <id>-0.txt or pg<id>.txt.utf8 on the server), "
              "saved in %s:" % miss_path)
        print(", ".join("PG%d" % n for n in missing))


if __name__ == "__main__":
    main()