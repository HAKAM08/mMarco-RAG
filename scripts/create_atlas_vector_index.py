"""Print the proposed Atlas index definition. This planner never opens a connection."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_agent.store import atlas_index_definition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--legacy-collection", required=True)
    parser.add_argument("--index-name", default="pfa_vectors_v1")
    parser.add_argument("--dimensions", type=int, default=128)
    args = parser.parse_args()
    if args.dimensions < 1:
        parser.error("Dimensions must be positive")
    print(json.dumps({
        "dry_run": True,
        "database": args.database,
        "collection": f"{args.legacy_collection}__versioned",
        "name": args.index_name,
        "type": "vectorSearch",
        "definition": atlas_index_definition(args.dimensions),
    }, indent=2))


if __name__ == "__main__":
    main()
