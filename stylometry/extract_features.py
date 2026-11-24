#!/usr/bin/env python3
"""Extract hand-crafted stylometric features from a UTF-8 text file.

The default output is valid JSON and contains:
- character n-gram counts for lengths 3, 4 and 5;
- function-word counts;
- word unigram and bigram counts;
- surface, lexical and punctuation features.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Iterable


FUNCTION_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "almost",
    "also", "although", "am", "among", "an", "and", "another", "any",
    "anyone", "anything", "are", "around", "as", "at", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "could", "did", "do", "does", "doing", "down", "during", "each",
    "either", "enough", "even", "ever", "every", "everyone", "everything",
    "few", "for", "from", "further", "had", "has", "have", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "however",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "less",
    "like", "little", "many", "may", "me", "might", "mine", "more", "most",
    "much", "must", "my", "myself", "neither", "no", "nobody", "nor", "not",
    "nothing", "of", "off", "often", "on", "once", "only", "or", "other",
    "others", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "rather", "she", "should", "so", "some", "someone", "something",
    "still", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "therefore", "these", "they", "this",
    "those", "though", "through", "throughout", "thus", "to", "too",
    "under", "until", "up", "upon", "us", "very", "was", "we", "well",
    "were", "what", "whatever", "when", "whenever", "where", "whereas",
    "wherever", "whether", "which", "while", "who", "whoever", "whom",
    "whose", "why", "will", "with", "within", "without", "would", "yet",
    "you", "your", "yours", "yourself", "yourselves",
}

PUNCTUATION = ". , ; : ? ! \" ' ( ) [ ] { } - — _ / \\ @ # $ % & *"

PLACEHOLDER_RE = re.compile(r"\[(?:MASK|NOUN|PROPN|VERB|ADJ|ADV|NUM)\]")
WORD_RE = re.compile(
    r"\[(?:MASK|NOUN|PROPN|VERB|ADJ|ADV|NUM)\]|[^\W\d_]+(?:['-][^\W\d_]+)*",
    re.UNICODE,
)
SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)")


def normalized_char_text(text: str) -> str:
    """Lowercase text and collapse whitespace for character n-grams."""
    return re.sub(r"\s+", " ", text.lower())


def char_ngram_counts(text: str, orders: Iterable[int]) -> dict[str, dict[str, int]]:
    normalized = normalized_char_text(text)
    result: dict[str, dict[str, int]] = {}
    for n in orders:
        if n < 1:
            raise ValueError("Character n-gram lengths must be positive")
        counts = Counter(normalized[i:i + n] for i in range(len(normalized) - n + 1))
        result[str(n)] = dict(sorted(counts.items()))
    return result


def limit_ngram_counts(
    counts: dict[str, dict[str, int]],
    min_count: int,
    max_features: int | None,
) -> dict[str, dict[str, int]]:
    """Remove rare n-grams and keep only the most frequent ones."""
    limited: dict[str, dict[str, int]] = {}
    for n, ngram_counts in counts.items():
        ranked = sorted(
            (
                (ngram, count)
                for ngram, count in ngram_counts.items()
                if count >= min_count
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if max_features is not None:
            ranked = ranked[:max_features]
        limited[n] = dict(ranked)
    return limited


def limit_feature_counts(
    counts: dict[str, int],
    min_count: int,
    max_features: int | None,
) -> dict[str, int]:
    """Filter and rank a flat feature count dictionary."""
    ranked = sorted(
        (
            (feature, count)
            for feature, count in counts.items()
            if count >= min_count
        ),
        key=lambda item: (-item[1], item[0]),
    )
    if max_features is not None:
        ranked = ranked[:max_features]
    return dict(ranked)


def word_ngram_counts(words: list[str], orders: Iterable[int]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for n in orders:
        if n < 1:
            raise ValueError("Word n-gram lengths must be positive")
        counts = Counter(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
        result[str(n)] = dict(sorted(counts.items()))
    return result


def count_punctuation(
    text: str,
    min_count: int,
    max_features: int | None,
) -> dict[str, int]:
    counters = Counter(text)
    counts = {mark: counters[mark] for mark in PUNCTUATION.split() if counters[mark]}
    return limit_feature_counts(counts, min_count=min_count, max_features=max_features)


def limited_char_ngram_counts(
    text: str,
    orders: Iterable[int],
    min_count: int,
    max_features: int | None,
) -> dict[str, dict[str, int]]:
    normalized = normalized_char_text(text)
    result = {}
    for n in orders:
        if n < 1:
            raise ValueError("Character n-gram lengths must be positive")
        counts = Counter(normalized[i:i + n] for i in range(len(normalized) - n + 1))
        result[str(n)] = limit_ngram_counts(
            {str(n): counts},
            min_count=min_count,
            max_features=max_features,
        )[str(n)]
    return result


def extract_none_features(
    text: str,
    char_orders: Iterable[int],
    word_orders: Iterable[int],
    min_count: int,
    max_features: int | None,
) -> dict:
    word_counts: Counter[str] = Counter()
    word_ngram_counters = {
        n: Counter() for n in word_orders if n > 1
    }
    recent_words: list[str] = []
    word_count = 0
    word_length_sum = 0
    word_length_square_sum = 0
    for match in WORD_RE.finditer(text):
        word = match.group(0).lower()
        word_counts[word] += 1
        recent_words.append(word)
        for n, counts in word_ngram_counters.items():
            if len(recent_words) >= n:
                counts[" ".join(recent_words[-n:])] += 1
        max_order = max(word_ngram_counters, default=1)
        if len(recent_words) > max_order:
            del recent_words[:-max_order]
        word_count += 1
        word_length = len(word)
        word_length_sum += word_length
        word_length_square_sum += word_length * word_length

    sentence_count = 0
    sentence_length_sum = 0
    sentence_length_square_sum = 0
    for match in SENTENCE_RE.finditer(text):
        sentence = match.group(0).strip()
        if not sentence:
            continue
        sentence_length = len(WORD_RE.findall(sentence))
        sentence_count += 1
        sentence_length_sum += sentence_length
        sentence_length_square_sum += sentence_length * sentence_length

    avg_word_length = word_length_sum / word_count if word_count else 0.0
    word_length_variance = (
        max(0.0, word_length_square_sum / word_count - avg_word_length**2)
        if word_count else 0.0
    )
    avg_sentence_length = (
        sentence_length_sum / sentence_count if sentence_count else 0.0
    )
    sentence_length_variance = (
        max(
            0.0,
            sentence_length_square_sum / sentence_count - avg_sentence_length**2,
        )
        if sentence_count else 0.0
    )

    punctuation_counts = count_punctuation(text, min_count, max_features)
    punctuation_total = sum(Counter(text)[mark] for mark in PUNCTUATION.split())
    vocabulary_size = len(word_counts)
    hapax = sum(count == 1 for count in word_counts.values())
    lexical = {
        "vocabulary_size": vocabulary_size,
        "type_token_ratio": vocabulary_size / word_count if word_count else 0.0,
        "hapax_legomena": hapax,
        "hapax_legomena_ratio": hapax / word_count if word_count else 0.0,
        "word_length_std": math.sqrt(word_length_variance),
        "function_word_counts": limit_feature_counts(
            {
                word: word_counts[word]
                for word in FUNCTION_WORDS
                if word_counts[word] > 0
            },
            min_count=min_count,
            max_features=max_features,
        ),
    }

    return {
        "surface": {
            "characters": len(text),
            "words": word_count,
            "sentences": sentence_count,
            "average_word_length": avg_word_length,
            "average_sentence_length_words": avg_sentence_length,
            "sentence_length_std": math.sqrt(sentence_length_variance),
            "punctuation_counts": punctuation_counts,
            "punctuation_per_word": (
                punctuation_total / word_count if word_count else 0.0
            ),
        },
        "lexical": lexical,
        "word_ngrams": limit_ngram_counts(
            {
                str(n): dict(counts)
                for n, counts in word_ngram_counters.items()
            },
            min_count=min_count,
            max_features=max_features,
        ),
        "character_ngrams": limited_char_ngram_counts(
            text,
            char_orders,
            min_count=min_count,
            max_features=max_features,
        ),
    }


def extract_features(
    text: str,
    char_orders: Iterable[int] = (3, 4, 5),
    word_orders: Iterable[int] = (1, 2),
    min_count: int = 2,
    max_features: int | None = 100,
    mode: str | None = None,
) -> dict:
    if mode == "none":
        return extract_none_features(
            text,
            char_orders=char_orders,
            word_orders=word_orders,
            min_count=min_count,
            max_features=max_features,
        )

    if mode == "ner":
        placeholders = Counter(PLACEHOLDER_RE.findall(text))
        return {
            "surface": {},
            "lexical": {
                "mask_placeholder_counts": limit_feature_counts(
                    dict(placeholders),
                    min_count=min_count,
                    max_features=max_features,
                )
            },
            "word_ngrams": {},
            "character_ngrams": {},
        }

    if mode == "content":
        words = [
            match.group(0).lower()
            if not PLACEHOLDER_RE.fullmatch(match.group(0))
            else match.group(0)
            for match in WORD_RE.finditer(text)
        ]
        placeholders = Counter(
            word for word in words if PLACEHOLDER_RE.fullmatch(word)
        )
        return {
            "surface": {},
            "lexical": {
                "mask_placeholder_counts": limit_feature_counts(
                    dict(placeholders),
                    min_count=min_count,
                    max_features=max_features,
                )
            },
            "word_ngrams": limit_ngram_counts(
                word_ngram_counts(words, (2,)),
                min_count=min_count,
                max_features=max_features,
            ),
            "character_ngrams": {},
        }

    char_orders = tuple(char_orders)
    word_orders = tuple(word_orders)

    words = [
        match.group(0).lower()
        if not PLACEHOLDER_RE.fullmatch(match.group(0))
        else match.group(0)
        for match in WORD_RE.finditer(text)
    ]
    word_count = len(words)
    sentence_matches = [
        match.group(0).strip()
        for match in SENTENCE_RE.finditer(text)
        if match.group(0).strip()
    ]
    sentence_lengths = [
        len(WORD_RE.findall(sentence))
        for sentence in sentence_matches
    ]
    vocabulary = set(words)
    frequency = Counter(words)
    hapax = sum(1 for count in frequency.values() if count == 1)

    raw_punctuation_counts = Counter(text)
    raw_punctuation_total = sum(
        raw_punctuation_counts[mark]
        for mark in PUNCTUATION.split()
    )
    punctuation_counts = count_punctuation(
        text,
        min_count=min_count,
        max_features=max_features,
    )
    surface = {
        "characters": len(text),
        "words": word_count,
        "sentences": len(sentence_matches),
        "average_word_length": (
            sum(len(word) for word in words) / word_count if word_count else 0.0
        ),
        "average_sentence_length_words": (
            sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0.0
        ),
        "sentence_length_std": (
            statistics.pstdev(sentence_lengths) if len(sentence_lengths) > 1 else 0.0
        ),
        "punctuation_counts": punctuation_counts,
        "punctuation_per_word": (
            raw_punctuation_total / word_count if word_count else 0.0
        ),
    }
    lexical = {
        "vocabulary_size": len(vocabulary),
        "type_token_ratio": len(vocabulary) / word_count if word_count else 0.0,
        "hapax_legomena": hapax,
        "hapax_legomena_ratio": hapax / word_count if word_count else 0.0,
        "word_length_std": (
            statistics.pstdev(len(word) for word in words)
            if len(words) > 1 else 0.0
        ),
        "function_word_counts": limit_feature_counts(
            {
                word: frequency[word]
                for word in FUNCTION_WORDS
                if frequency[word] > 0
            },
            min_count=min_count,
            max_features=max_features,
        ),
        "mask_placeholder_counts": limit_feature_counts(
            {
                placeholder: frequency[placeholder]
                for placeholder in (
                    "[MASK]", "[NOUN]", "[PROPN]", "[VERB]",
                    "[ADJ]", "[ADV]", "[NUM]",
                )
                if frequency[placeholder] > 0
            },
            min_count=min_count,
            max_features=max_features,
        ),
    }

    return {
        "surface": surface,
        "lexical": lexical,
        "word_ngrams": limit_ngram_counts(
            word_ngram_counts(words, word_orders),
            min_count=min_count,
            max_features=max_features,
        ),
        "character_ngrams": limit_ngram_counts(
            char_ngram_counts(text, char_orders),
            min_count=min_count,
            max_features=max_features,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract stylometric features from one text file."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One to three UTF-8 text files",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("none", "ner", "content"),
        help="Dataset mode for each input, in the same order (default: none)",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Write JSON to this file instead of stdout",
    )
    parser.add_argument(
        "--char-ngram", nargs="+", type=int, default=[3, 4, 5],
        metavar="N",
        help="Character n-gram lengths (default: 3 4 5)",
    )
    parser.add_argument(
        "--word-ngram", nargs="+", type=int, default=[1, 2],
        metavar="N",
        help="Word n-gram lengths (default: 1 2)",
    )
    parser.add_argument(
        "--min-count", type=int, default=2,
        help="Keep only n-grams seen at least this many times (default: 2)",
    )
    parser.add_argument(
        "--max-features", type=int, default=100,
        help="Maximum n-grams kept for each n-gram length (default: 100)",
    )
    parser.add_argument(
        "--no-feature-limit",
        action="store_true",
        help="Disable the maximum-feature cap while retaining --min-count",
    )
    parser.add_argument(
        "--source-name",
        help="Source label in the output (default: input file name)",
    )
    return parser.parse_args()


FEATURE_POLICIES = {
    "none": {
        "surface": True,
        "lexical": "non_placeholder",
        "word_ngrams": ("2",),
        "character_ngrams": True,
    },
    "ner": {
        "surface": False,
        "lexical": "[MASK]",
        "word_ngrams": False,
        "character_ngrams": False,
    },
    "content": {
        "surface": False,
        "lexical": "pos_placeholders",
        "word_ngrams": ("2",),
        "character_ngrams": False,
    },
}


def apply_feature_policy(
    result: dict,
    mode: str,
    min_count: int,
    max_features: int | None,
) -> dict:
    policy = FEATURE_POLICIES[mode]
    filtered = {}

    if policy["surface"]:
        filtered["surface"] = result["surface"]

    lexical_policy = policy["lexical"]
    if lexical_policy is True:
        filtered["lexical"] = result["lexical"]
    elif lexical_policy == "non_placeholder":
        filtered["lexical"] = {
            key: value
            for key, value in result["lexical"].items()
            if key != "mask_placeholder_counts"
        }
    elif lexical_policy == "[MASK]":
        mask_counts = result["lexical"]["mask_placeholder_counts"]
        filtered["lexical"] = {
            "mask_placeholder_counts": {
                "[MASK]": mask_counts["[MASK]"]
            } if "[MASK]" in mask_counts else {}
        }
    elif lexical_policy == "pos_placeholders":
        mask_counts = result["lexical"]["mask_placeholder_counts"]
        filtered["lexical"] = {
            "mask_placeholder_counts": {
                key: value
                for key, value in mask_counts.items()
                if key != "[MASK]"
            }
        }
    elif lexical_policy:
        filtered["lexical"] = {
            key: result["lexical"][key]
            for key in lexical_policy
        }

    word_policy = policy["word_ngrams"]
    if word_policy:
        filtered["word_ngrams"] = {
            n: grams
            for n, grams in result["word_ngrams"].items()
            if n in word_policy
        }

    if policy["character_ngrams"]:
        character_ngrams = result["character_ngrams"]
        if policy.get("exclude_placeholder_character_ngrams"):
            character_ngrams = {
                n: {
                    gram: count
                    for gram, count in grams.items()
                    if "[" not in gram and "]" not in gram
                }
                for n, grams in character_ngrams.items()
            }
            character_ngrams = limit_ngram_counts(
                character_ngrams,
                min_count=min_count,
                max_features=max_features,
            )
        filtered["character_ngrams"] = character_ngrams

    return filtered


def prefix_feature_names(features: dict, mode: str) -> dict:
    """Prefix top-level feature-group names with their dataset mode."""
    return {
        f"{mode}.{feature_name}": value
        for feature_name, value in features.items()
    }




def main() -> int:
    args = parse_args()
    if len(args.inputs) > 3:
        raise SystemExit("At most 3 input files are supported")
    modes = args.modes or ["none"] * len(args.inputs)
    if len(modes) != len(args.inputs):
        raise SystemExit(
            f"--modes requires {len(args.inputs)} value(s), got {len(modes)}"
        )
    for input_path in args.inputs:
        if not input_path.is_file():
            raise SystemExit(f"Input file does not exist: {input_path}")
    if args.min_count < 1:
        raise SystemExit("--min-count must be at least 1")
    if args.max_features < 1:
        raise SystemExit("--max-features must be at least 1")

    documents = []
    try:
        for input_path, mode in zip(args.inputs, modes):
            text = input_path.read_text(encoding="utf-8")
            extracted = extract_features(
                text,
                char_orders=args.char_ngram,
                word_orders=args.word_ngram,
                min_count=args.min_count,
                max_features=None if args.no_feature_limit else args.max_features,
                mode=mode,
            )
            features = apply_feature_policy(
                extracted,
                mode,
                min_count=args.min_count,
                max_features=None if args.no_feature_limit else args.max_features,
            )
            documents.append({
                "source": args.source_name or input_path.name,
                "mode": mode,
                "features": prefix_feature_names(features, mode),
            })
    except UnicodeDecodeError as exc:
        raise SystemExit(f"Input is not valid UTF-8: {input_path}") from exc
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    result = {
        "extraction_limits": {
            "min_count": args.min_count,
            "max_features": None if args.no_feature_limit else args.max_features,
            "ranking": "frequency descending, then feature name ascending",
        },
        "feature_policies": {
            "none": {
                "description": "Original cleaned text.",
                "extracted_features": [
                    "Surface and lexical statistics",
                    "Function-word counts",
                    "Character 3-, 4- and 5-grams",
                ],
            },
            "ner": {
                "description": "Entity and proper/numeric masking; content spans are represented as [MASK].",
                "extracted_features": [
                    "[MASK] placeholder count",
                ],
            },
            "content": {
                "description": "Content-POS masking; nouns, verbs, adjectives, adverbs, proper nouns and numbers are represented as POS placeholders.",
                "extracted_features": [
                    "POS-placeholder counts",
                    "Word 2-grams",
                ],
            },
        },
        "documents": documents,
    }

    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
