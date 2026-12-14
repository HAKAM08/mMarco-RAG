"""Reference-based OCR metrics shared by offline studies and the laboratory."""
from collections import Counter
import re
import unicodedata


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def ocr_metrics(expected, actual):
    expected, actual = normalized(expected), normalized(actual)
    if not expected:
        raise ValueError("Empty reference")

    def recall(reference, observed):
        total = sum(reference.values())
        return sum((reference & observed).values()) / total if total else None

    def numbers(text):
        return Counter(re.findall(r"\d+(?::\d+)?", text))

    def accents(text):
        return Counter(c for c in text if c.isalpha() and not c.isascii())

    return {"cer": edit_distance(expected, actual) / len(expected),
            "wer": edit_distance(expected.split(), actual.split()) / len(expected.split()),
            "numerical_token_recall": recall(numbers(expected), numbers(actual)),
            "accent_character_recall": recall(accents(expected), accents(actual))}
