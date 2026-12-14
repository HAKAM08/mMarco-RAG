"""Prepare unadjudicated Phase 4 cases where the Phase 6C models disagree."""
import argparse
import json
from pathlib import Path

from scripts.acquire_mmarco_v5c import publish_json
from scripts.evaluate_embedding_v5 import study_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    descriptors = evaluation["primary"]["descriptors"]
    passages, questions, _ = study_fixture()
    arms = ("bigru endpoint", "transformer-compact endpoint", "transformer endpoint")
    cases = {name: {row["question_id"]: row for row in descriptors[name]["synthetic"]["cases"]} for name in arms}
    candidates = []
    for question in questions:
        key = question["question_id"]
        coverage = {name: cases[name][key]["coverage"]["5"] for name in arms}
        if None in coverage.values() or len(set(coverage.values())) < 2:
            continue
        candidates.append({
            "question_id": key, "question": question["question"], "expected_evidence": question["evidence"],
            "evidence_group_recall_at_5": coverage,
            "retrieval": {name: [{"rank": i, "passage": passages[index], "relevance_judgment": None}
                                 for i, index in enumerate(cases[name][key]["ranks"][:5], 1)]
                          for name in arms},
            "human_review": {"status": "pending", "reviewer": None, "notes": None},
        })
    candidates.sort(key=lambda item: max(item["evidence_group_recall_at_5"].values())
                    - min(item["evidence_group_recall_at_5"].values()), reverse=True)
    publish_json(args.output, {"source": "Phase 4 synthetic/draft", "status": "unadjudicated",
                               "seed": evaluation["configuration"]["init_seed"], "cases": candidates[:9]})


if __name__ == "__main__":
    main()
