"""Audit token limits and prepare draft review sheets from pinned splits."""
import argparse
import csv
import random
import re
from pathlib import Path

from scripts.benchmark_retrieval_phase1a import write_result
from scripts.train_embedding_v5 import describe
from scripts.v5_common import FIELDS, Tokens, data, label_map, normalize
from scripts.v5b_common import protocol
from src.document_agent.bm25 import LexicalCache, tokenize

LIMITS = (128, 192, 256, 384)
STOP = set("un une de des du le la les est en et ou pour dans quel quelle que qui quand comment combien a au".split())


def encode_all(tokenizer, texts):
    for start in range(0, len(texts), 512):
        yield from tokenizer.encode_batch(texts[start:start + 512], add_special_tokens=False)


def count_lengths(lengths):
    count, total = len(lengths), sum(lengths)
    return {"count": count, "length_quantiles": describe(lengths),
            "caps": {cap: {"truncated_count": sum(n > cap for n in lengths),
                           "truncated_fraction": sum(n > cap for n in lengths) / count,
                           "fully_retained_fraction": sum(n <= cap for n in lengths) / count,
                           "discarded_token_fraction": sum(max(0, n - cap) for n in lengths) / total}
                     for cap in LIMITS}}


def lexemes(text):
    return set(tokenize(text)) - STOP


def triage(positive, candidate):
    a, b = lexemes(positive), lexemes(candidate)
    jaccard = len(a & b) / max(1, len(a | b))
    a_numbers, b_numbers = (set(re.findall(r"\b\d+(?:[.,]\d+)?\b", text)) for text in (positive, candidate))
    signs = ["topical_similarity_review"]
    if jaccard >= .70:
        signs.append("possible_false_negative_near_gold")
    if a_numbers and b_numbers and a_numbers.isdisjoint(b_numbers):
        signs.append("potential_numeric_answer_mismatch")
    return {"word_set_jaccard_to_positive": jaccard, "draft_triage": "|".join(signs)}


def candidate_spans(query, passage, offsets):
    terms = lexemes(query)
    candidates = []
    for match in re.finditer(r"[^.!?;]+(?:[.!?;]+|$)", passage):
        score = len(terms & lexemes(match.group()))
        if not score:
            continue
        indexes = [i for i, (start, end) in enumerate(offsets)
                   if end > start and start < match.end() and end > match.start()]
        if indexes:
            candidates.append({"character_start": match.start(), "character_end": match.end(),
                               "first_token_1_based": indexes[0] + 1, "last_token_1_based": indexes[-1] + 1,
                               "text": match.group(), "overlapping_query_terms": score,
                               "status": "heuristic_candidate_unreviewed"})
    return sorted(candidates, key=lambda row: (-row["overlapping_query_terms"], row["character_start"]))[:3]


def span_rows(rows, tokenizer, split):
    positives = [row["positive"] for row in rows]
    lengths = [len(seq.ids) for seq in encode_all(tokenizer, positives)]
    randomizer = random.Random(42)
    for low, high in ((193, 224), (225, 256), (257, 384), (385, float("inf"))):
        eligible = [i for i, length in enumerate(lengths) if low <= length <= high]
        for index in sorted(randomizer.sample(eligible, min(len(eligible), 6))):
            row = rows[index]
            text = row["positive"]
            encoded = tokenizer.encode(text, add_special_tokens=False)
            pieces = []
            for lo, hi in ((0, 192), (192, 256), (256, len(encoded.ids))):
                offsets = encoded.offsets[lo:hi]
                if offsets:
                    left, right = min(start for start, _ in offsets), max(end for _, end in offsets)
                    pieces.append({"first_token_1_based": lo + 1, "last_token_1_based": lo + len(offsets),
                                   "character_start": left, "character_end": right, "text": text[left:right],
                                   "token_ids": encoded.ids[lo:hi], "token_character_offsets": offsets})
                else:
                    pieces.append(None)
            yield {"split": split, "source_row_1_based": index + 1, "query": row["query"], "positive": text,
                   "length": len(encoded.ids), "gold_status": "passage_relevant",
                   "head_1_to_192": pieces[0], "band_193_to_256": pieces[1], "tail_beyond_256": pieces[2],
                   "candidate_spans": candidate_spans(row["query"], text, encoded.offsets),
                   "review_status": "unreviewed", "reviewed_spans": [], "review_notes": ""}


def negatives(rows):
    labels = label_map(rows)
    explicit = {}
    for row in rows:
        key = normalize(row["query"])
        explicit.setdefault(key, set()).add(normalize(row["negative"]))
    pool = [{"chunk_id": f"{i:07d}", "text": passage}
            for i, passage in enumerate(sorted({r[k] for r in rows for k in FIELDS[1:]}))]
    bm25 = LexicalCache().index(pool)
    signals = [(len(lexemes(row["query"]) & lexemes(row["negative"]))
                / max(1, len(lexemes(row["query"]) | lexemes(row["negative"]))), i)
               for i, row in enumerate(rows)]
    seen = set()
    for score, index in sorted(signals, key=lambda item: (-item[0], item[1])):
        row = rows[index]
        key = normalize(row["query"])
        if key in seen:
            continue
        seen.add(key)
        base = {"train_row_1_based": index + 1, "query": row["query"], "annotated_positive": row["positive"],
                "review_status": "unreviewed", "review_class": "", "review_notes": ""}
        yield base | {"candidate_status": "annotated_negative", "candidate": row["negative"],
                      "selection_signal": "high_query_term_jaccard", "selection_score": score} | triage(
                          row["positive"], row["negative"])
        for candidate, similarity in bm25.search(row["query"], pool, 25):
            if normalize(candidate["text"]) not in labels[key] | explicit[key]:
                yield base | {"candidate_status": "unjudged", "candidate": candidate["text"],
                              "selection_signal": "high_bm25_training_neighbor", "selection_score": similarity} | triage(
                                  row["positive"], candidate["text"])
                break
        if len(seen) >= 24:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol()
    train, validation = data()
    tok = Tokens(384).tokenizer
    args.directory.mkdir(parents=True, exist_ok=False)
    span_review = list(span_rows(train, tok, "train")) + list(span_rows(validation, tok, "validation"))
    negative_review = list(negatives(train))
    counts = {name: {field: count_lengths([len(item.ids) for item in encode_all(tok, [row[field] for row in rows])])
                     for field in FIELDS}
              for name, rows in (("train", train), ("validation", validation))}
    corpus = sorted({row[k] for row in validation for k in FIELDS[1:]})
    write_result(args.directory / "truncation.json", {
        "candidate_corpus": count_lengths([len(item.ids) for item in encode_all(tok, corpus)]),
        "splits": counts, "draft_span_rows": len(span_review), "negative_review_rows": len(negative_review),
        "offset_convention": "Original Python string character indexes, zero-based half-open. Byte pieces may share offsets.",
    })
    write_result(args.directory / "span-review.json", span_review)
    with (args.directory / "negative-review.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(negative_review[0]))
        writer.writeheader()
        writer.writerows(negative_review)


if __name__ == "__main__":
    main()
