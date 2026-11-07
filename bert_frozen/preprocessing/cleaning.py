"""Remove the Project Gutenberg header/footer and the author's name."""
import re

START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", re.I)
START_OLD = re.compile(r"\*END\*?\s*THE SMALL PRINT[^\n]*\n", re.I)

END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
# Credit paragraph right after the start marker: "Produced by David Widger ..."
CREDIT = re.compile(r"^[ \t*]*(?:Produced by|E-?text prepared by|Etext produced|Transcribed)"
                    r"[^\n]*(?:\n(?![ \t]*\n)[^\n]*)*", re.I | re.M)
# Last line of the book: "End of the Project Gutenberg EBook of X, by Y"
FOOTER = re.compile(r"^[ \t]*End of (?:the )?Project Gutenberg", re.I | re.M)


def strip_gutenberg(text: str):
    """Keep only the book, without Gutenberg header, credits and footer.

    Returns (text, found_start, found_end).
    """
    m = START.search(text) or START_OLD.search(text)
    if m:
        text = text[m.end():]
    found_start = m is not None

    m = END.search(text)
    found_end = m is not None
    if m:
        text = text[:m.start()]

    m = CREDIT.search(text)
    if m and m.start() < 2000:                       # only near the beginning
        text = text[:m.start()] + text[m.end():]


    m = FOOTER.search(text)
    if m:
        text, found_end = text[:m.start()], True
    return text, found_start, found_end


def parse_author(folder: str):
    """Folder "05_Bennett, Arnold" -> ("Bennett", ["Arnold"]).

    A numeric prefix ("05_") and parentheses are ignored; "Name Surname"
    (no comma) is accepted too.
    """
    name = re.sub(r"^\d+_", "", folder)
    if "," in name:
        surname, fore = [p.strip() for p in name.split(",", 1)]
    else:
        *fore_parts, surname = name.split()
        fore = " ".join(fore_parts)
    return surname, re.sub(r"[()]", " ", fore).split()


def author_pattern(folder: str):
    """Regex for the author's name: "Bennett", "Bennett's", "Arnold Bennett", "A. Bennett"."""
    surname, forenames = parse_author(folder)
    prefix = r"(?:(?-i:[A-Z])\.\s*)*"                       # initials: "G. B. "
    if forenames:
        names = "|".join(re.escape(f) for f in sorted(forenames, key=len, reverse=True))
        prefix += rf"(?:(?:{names})\s+)*"                   # forenames from the folder name
    return re.compile(rf"\b{prefix}{re.escape(surname)}\b(?:['’]s)?", re.I)


def remove_author_name(text: str, folder: str):
    """Delete the name of the author from his/her own document.

    Returns (text, number of occurrences removed).
    """
    return author_pattern(folder).subn("", text)