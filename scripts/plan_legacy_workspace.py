"""Offline legacy ownership inventory and selected-user migration plan."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_agent.indexing import owned_document_id
from src.document_agent.store import LocalStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--legacy-json", type=Path, required=True)
    parser.add_argument("--accounts-json", type=Path, required=True)
    parser.add_argument("--target-user", required=True)
    parser.add_argument("--document", action="append", required=True)
    args = parser.parse_args()
    if (not args.legacy_json.is_file() or not args.accounts_json.is_file()
            or not re.fullmatch("[0-9a-f]{32}", args.target_user)):
        parser.error("Existing offline files and a valid target user ID are required")
    users = json.loads(args.accounts_json.read_bytes())["users"]
    if not any(user["user_id"] == args.target_user and user["is_active"] for user in users.values()):
        parser.error("Target account is absent or inactive")
    source = LocalStore(args.legacy_json)
    destination = LocalStore(args.accounts_json.parent / "chunks.json").owned(args.target_user)
    groups = defaultdict(list)
    for row in source.all_chunks():
        groups[row["document_id"]].append(row)
    planned = []
    for doc in dict.fromkeys(args.document):
        if doc not in groups or not re.fullmatch("[0-9a-f]{64}", doc):
            parser.error("Selected legacy document is missing or lacks a verified source fingerprint")
        rows = groups[doc]
        fingerprint = rows[0].get("content_fingerprint", doc)
        if (not re.fullmatch("[0-9a-f]{64}", fingerprint)
                or any(row.get("content_fingerprint", doc) != fingerprint for row in rows)):
            parser.error("Selected legacy document has inconsistent source fingerprints")
        target = owned_document_id(args.target_user, fingerprint)
        planned.append({
            "legacy_document_id": doc, "content_fingerprint": fingerprint, "new_document_id": target,
            "chunks": len(rows), "pages": sorted({row["page"] for row in rows}),
            "embedding_space_ids": sorted({row["embedding_space_id"] for row in rows if row.get("embedding_space_id")}),
            "destination_exists": bool(destination._document(target)),
            "missing_provenance": sum(not row.get("embedding_space_id") for row in rows),
        })
    print(json.dumps({"dry_run": True, "target_user": args.target_user,
                      "legacy_inventory": source.list_documents(), "planned": planned}, indent=2))


if __name__ == "__main__":
    main()
