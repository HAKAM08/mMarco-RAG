"""Read-only migration inventory for an explicitly selected local storage file."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_agent.embedding import CustomEmbedder
from src.document_agent.store import LocalStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--local-json", type=Path, required=True,
                        help="Existing application JSON file or offline export of legacy chunks")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.local_json.suffix.lower() != ".json" or not args.local_json.is_file():
        parser.error("Supply an existing .json application store or offline legacy export")
    manifest = CustomEmbedder(ROOT, args.checkpoint).manifest
    rows = LocalStore(args.local_json).inventory(manifest)
    print(json.dumps({
        "dry_run": True,
        "embedding_manifest": manifest.record(),
        "documents": [
            {**row, "proposed_action": "retain" if row["dense_compatibility"] == "compatible"
             else "re-embed stored text into a new generation"} for row in rows
        ],
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
