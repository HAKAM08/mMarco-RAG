"""Measure authorized split quality and historical first-epoch masking exposure."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from scripts.benchmark_retrieval_phase1a import DEFAULT, TOKENIZER, environment, file_digest, write_result
from scripts.train_embedding_v5 import describe
from scripts.v5_common import FIELDS, TRAIN, VALIDATION, data, label_map, load_model, masks, normalize, split_overlap
from src.document_agent.bm25 import tokenize
from tokenizers import Tokenizer


def profile(rows, tokenizer, max_length):
    columns = {field: [row[field] for row in rows] for field in FIELDS}
    encodings = {}
    for field, texts in columns.items():
        encoded = []
        for start in range(0, len(texts), 1024):
            encoded.extend(item.ids for item in tokenizer.encode_batch(texts[start:start + 1024],
                                                                       add_special_tokens=False))
        encodings[field] = encoded
    queries = label_map(rows)
    negatives = {key: set() for key in queries}
    overlap = {"positive": [], "negative": []}
    for row in rows:
        negatives[normalize(row["query"])].add(normalize(row["negative"]))
        q = set(tokenize(row["query"]))
        for field, samples in overlap.items():
            passage = set(tokenize(row[field]))
            samples.append(len(q & passage) / max(1, len(q | passage)))
    type_frequency = Counter(token for sequences in encodings.values() for sequence in sequences for token in sequence)
    truncated_pairs = [(positive, negative) for positive, negative in
                       zip(encodings["positive"], encodings["negative"])]
    signatures = {field: set(map(normalize, texts)) for field, texts in columns.items()}
    return {
        "rows": len(rows), "unique_exact": {field: len(set(texts)) for field, texts in columns.items()},
        "unique_normalized": {field: len(texts) for field, texts in signatures.items()},
        "repeated_rows_by_field": {field: len(rows) - len(texts) for field, texts in signatures.items()},
        "exact_duplicate_triplets": len(rows) - len({tuple(row[field] for field in FIELDS) for row in rows}),
        "normalized_duplicate_triplets": len(rows) - len({tuple(normalize(row[field]) for field in FIELDS) for row in rows}),
        "queries_with_multiple_positives": sum(len(texts) > 1 for texts in queries.values()),
        "queries_with_positive_negative_label_conflicts": sum(bool(queries[key] & negatives[key]) for key in queries),
        "passages_in_both_roles_across_queries": len(signatures["positive"] & signatures["negative"]),
        "empty_fields": sum(not text.strip() for texts in columns.values() for text in texts),
        "fields_with_replacement_character": sum("\ufffd" in text for texts in columns.values() for text in texts),
        "characters": {field: describe([len(text) for text in texts]) for field, texts in columns.items()},
        "token_lengths": {field: describe([len(sequence) for sequence in sequences]) for field, sequences in encodings.items()},
        "truncated_count": {field: sum(len(sequence) > max_length for sequence in sequences)
                            for field, sequences in encodings.items()},
        "jaccard_query_passage": {field: describe(samples) for field, samples in overlap.items()},
        "positive_overlap_above_negative": mean(p > n for p, n in zip(overlap["positive"], overlap["negative"])),
        "seen_bpe_types": len(type_frequency), "single_occurrence_types": sum(v == 1 for v in type_frequency.values()),
        "types_seen_at_most_five_times": sum(v <= 5 for v in type_frequency.values()),
        "unknown_tokens": type_frequency[tokenizer.token_to_id("[UNK]")],
        "distinct_text_own_positive_negative_same_prefix": sum(p[:max_length] == n[:max_length]
                                                              for p, n in truncated_pairs),
    }


def historical_batches(rows):
    # Historical DataLoader uses global RNG after model construction, with no worker RNG.
    torch.manual_seed(44)
    load_model()
    return DataLoader(rows, shuffle=True, batch_size=16, num_workers=0, collate_fn=list)


def collisions(rows):
    labels = label_map(rows)
    counts = Counter()
    for batch in historical_batches(rows):
        positive, allowed, signatures = masks(batch, labels)
        size = len(batch)
        counts["batches"] += 1
        counts["anchors"] += size
        counts["candidate_pairs"] += allowed.numel()
        counts["known_positive_offdiagonal_p_columns"] += int(positive.sum()) - size
        counts["known_positive_n_columns_masked"] += int((~allowed).sum())
        positive_rows, allowed_rows = positive.tolist(), allowed.tolist()
        counts["known_positive_columns_left_as_negative"] += sum(
            allowed_rows[i][j] and not positive_rows[i][j] and text in labels[normalize(row["query"])]
            for i, row in enumerate(batch) for j, text in enumerate(signatures))
        counts["batches_with_duplicate_candidate_text"] += len(set(signatures)) < len(signatures)
        counts["duplicate_candidate_columns"] += len(signatures) - len(set(signatures))
        for i in range(size):
            negatives = [text for j, text in enumerate(signatures)
                         if allowed_rows[i][j] and not positive_rows[i][j]]
            counts["anchors_with_repeated_eligible_negative"] += len(negatives) != len(set(negatives))
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, validation = data()
    _, checkpoint = load_model()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    checkpoint_meta = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    report = {"software": environment(), "train_sha256": file_digest(TRAIN),
              "validation_sha256": file_digest(VALIDATION), "tokenizer_sha256": file_digest(TOKENIZER),
              "initialization_sha256": file_digest(DEFAULT), "checkpoint_metadata": checkpoint_meta,
              "split_overlap": split_overlap(train, validation),
              "training": profile(train, tokenizer, checkpoint["max_length"]),
              "validation": profile(validation, tokenizer, checkpoint["max_length"]),
              "historical_epoch1_masking": collisions(train)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_result(args.output, report)
    print(json.dumps(report["historical_epoch1_masking"], indent=2))


if __name__ == "__main__":
    main()
