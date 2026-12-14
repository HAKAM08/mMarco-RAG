"""Stream tokenizer, lexical and translation indicators for frozen datasets."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from time import perf_counter

from scripts.acquire_mmarco_v5c import publish_json, research_file, sha, workdir
from scripts.prepare_mmarco_v2 import FIELDS
from scripts.train_embedding_v5 import describe
from scripts.verify_mmarco_v5c import records
from scripts.v5_common import Tokens
from src.document_agent.bm25 import tokenize

COMMON = set("le la les un une des de du dans est sont avec pour par que qui au aux en et ou cette ce ces".split())


def profile(path, tokenizer):
    counts = Counter()
    lengths = {key: [] for key in FIELDS}
    frequency = Counter()
    overlaps = {"positive": [], "negative": []}
    source = records(path)
    while batch := list(itertools.islice(source, 512)):
        encoded = tokenizer.tokenizer.encode_batch([row[key] for row in batch for key in FIELDS],
                                                   add_special_tokens=False)
        for i, row in enumerate(batch):
            counts["rows"] += 1
            terms = set(tokenize(row["query"]))
            counts["queries_with_common_french_function_word"] += bool(terms & COMMON)
            for j, key in enumerate(FIELDS):
                text = row[key]
                ids = encoded[3*i+j].ids
                counts["empty_fields"] += not bool(text.strip())
                counts["replacement_character_fields"] += "\ufffd" in text
                counts[f"truncated_{key}_at_192"] += len(ids) > 192
                frequency.update(ids)
                lengths[key].append(len(ids))
                if key != "query":
                    tokens = set(tokenize(text))
                    overlaps[key].append(len(tokens & terms) / max(1, len(tokens | terms)))
    return {"counts": dict(counts), "token_lengths": {k: describe(v) for k, v in lengths.items()},
            "jaccard_overlap": {k: describe(v) for k, v in overlaps.items()},
            "vocab_types_observed": len(frequency), "unknown_tokens": frequency[tokenizer.unk],
            "rare_types_at_most_five": sum(v <= 5 for v in frequency.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = workdir(args.dataset)
    declared = json.loads((directory / "manifest.json").read_text())
    tokenizer = Tokens(192)
    start = perf_counter()
    results = {}
    for name in ("D16", "D50", "D100", "development"):
        source = research_file(directory, name + ".jsonl")
        if sha(source) != declared["datasets"][name]["sha256"]:
            raise ValueError("Dataset fingerprint mismatch")
        results[name] = {"inventory": declared["datasets"][name], **profile(source, tokenizer)}
    publish_json(args.output, {"scope": "expansion-development only; lexical language proxy",
                               "datasets": results, "seconds": perf_counter()-start})


if __name__ == "__main__":
    main()
