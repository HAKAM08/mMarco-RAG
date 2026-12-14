"""Content-derived identity and numerical validation for embedding spaces."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import re


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EmbeddingManifest:
    architecture: str
    model_version: str
    checkpoint_sha256: str
    tokenizer_sha256: str
    vocabulary_size: int
    max_sequence_length: int
    dimensions: int
    token_embedding_width: int
    hidden_width: int
    dropout: float
    pad_id: int
    unk_id: int
    schema_version: int = 1
    pooling: str = "length-masked mean"
    normalization: str = "L2"
    similarity: str = "cosine"
    preprocessing_version: str = "byte-bpe-nfc-case-preserved-prefix-right-pad-v1"
    numeric_representation: str = "float32"

    def __post_init__(self):
        if any(not re.fullmatch("[0-9a-f]{64}", value)
               for value in (self.checkpoint_sha256, self.tokenizer_sha256)):
            raise ValueError("Manifest requires lowercase SHA-256 fingerprints")
        sizes = (self.schema_version, self.vocabulary_size, self.max_sequence_length,
                 self.dimensions, self.token_embedding_width, self.hidden_width)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError("Manifest sizes must be positive integers")
        if (any(type(value) is not int or not 0 <= value < self.vocabulary_size
                for value in (self.pad_id, self.unk_id))
                or self.pad_id == self.unk_id or not 0 <= self.dropout < 1):
            raise ValueError("Invalid embedding model configuration")

    @property
    def embedding_space_id(self) -> str:
        return digest(asdict(self))

    def record(self) -> dict:
        return {"embedding_space_id": self.embedding_space_id, **asdict(self)}

    def validate(self, vector) -> None:
        if not isinstance(vector, (list, tuple)) or len(vector) != self.dimensions:
            raise ValueError("Invalid embedding dimensions")
        if not set(map(type, vector)).issubset((int, float)):
            raise ValueError("Invalid embedding values")
        try:
            norm = math.hypot(*vector)
        except OverflowError as exc:
            raise ValueError("Invalid or non-finite embedding values") from exc
        if not math.isfinite(norm):
            raise ValueError("Invalid or non-finite embedding values")
        # Phase 1A's largest float32 norm error was 1.2e-7.
        if abs(norm - 1.0) > 1e-4:
            raise ValueError("Embedding must have unit L2 norm")
