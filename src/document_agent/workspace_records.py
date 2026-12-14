"""Owner-scoped extension records with compare-and-swap publication."""
from .store import LocalStore


class WorkspaceRecords:
    def __init__(self, workspace, kind):
        if workspace.owner_id is None or kind not in {"conversations", "embedding_sets", "research_reviews"}:
            raise ValueError("Invalid private record collection")
        self.owner = workspace.owner_id
        if isinstance(workspace, LocalStore):
            self.local = LocalStore(workspace.filepath.with_name(kind + ".json"))
            self.mongo = None
        else:
            self.local = None
            self.mongo = workspace.collection.database[f"{workspace.collection.name}__{kind}"]

    def selector(self, key, **criteria):
        return {"_id": f"{self.owner}:{key}", "owner_id": self.owner, **criteria}

    def get(self, key):
        if self.local:
            with self.local._locked():
                record = self.local._read().get("records", {}).get(key)
            return record if record and record["owner_id"] == self.owner else None
        return self.mongo.find_one(self.selector(key), {"_id": 0})

    def list(self, limit=100):
        if self.local:
            with self.local._locked():
                rows = self.local._read().get("records", {}).values()
            return sorted((r for r in rows if r["owner_id"] == self.owner),
                          key=lambda r: r["updated_at"], reverse=True)[:limit]
        return list(self.mongo.find({"owner_id": self.owner}, {"_id": 0})
                    .sort("updated_at", -1).limit(limit))

    def get_many(self, keys):
        if not keys:
            return {}
        if self.local:
            with self.local._locked():
                records = self.local._read().get("records", {})
            return {key: records[key] for key in keys if key in records and records[key]["owner_id"] == self.owner}
        cursor = self.mongo.find(
            {"_id": {"$in": [f"{self.owner}:{key}" for key in keys]}, "owner_id": self.owner}, {"_id": 0},
        )
        return {row["id"]: row for row in cursor}

    def put(self, key, value, previous=None):
        value = dict(value, id=key, owner_id=self.owner, revision=(previous or 0) + 1)
        if self.local:
            with self.local._edit() as state:
                records = state.setdefault("records", {})
                current = records.get(key)
                if ((current or {}).get("revision") != previous
                        or current and current["owner_id"] != self.owner):
                    return False
                records[key] = value
            return True
        if previous is None:
            from pymongo.errors import DuplicateKeyError

            try:
                self.mongo.insert_one(self.selector(key) | value)
                return True
            except DuplicateKeyError:
                return False
        return bool(self.mongo.replace_one(self.selector(key, revision=previous),
                                          self.selector(key) | value).matched_count)

    def delete(self, key, revision):
        if self.local:
            with self.local._edit() as state:
                records = state.setdefault("records", {})
                current = records.get(key)
                if not current or current["owner_id"] != self.owner or current["revision"] != revision:
                    return False
                del records[key]
            return True
        return bool(self.mongo.delete_one(self.selector(key, revision=revision)).deleted_count)
