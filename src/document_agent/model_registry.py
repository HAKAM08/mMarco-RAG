"""Allowlisted CPU encoders and a single-slot research inference cache."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from threading import RLock

from .embedding import CustomEmbedder
from .provenance import EmbeddingManifest

TOKENIZER_SHA = "613bbaef4682ee7a6c25e90953ee6dddb260694bc3a932b333625f2388ecc2bd"


@dataclass(frozen=True)
class ModelSpec:
    path: str
    file_sha: str
    weights_sha: str
    architecture: str
    width: int
    count: int
    version: str = "v6-research-weights-v1"

    @property
    def manifest(self):
        return EmbeddingManifest(
            self.architecture, self.version, self.weights_sha, TOKENIZER_SHA,
            8000, 192, 128, self.width, self.width, .2, 0, 1,
        )


V3_SHA = "4392d79c9f93997313bc5c3a7f17a6492f5be41dfc106f2981a18caf8372182a"
MODELS = {
    "v3-control": ModelSpec("v3/control_best.pt", V3_SHA, V3_SHA, "BiGRUEncoderV2", 64, 578432, "1"),
    "v7-bigru": ModelSpec(
        "v7/bigru-s45-control/endpoint.pt",
        "698dedc62ef553e0b3aff0a613ca101f92d64b0b48cccb9c4819616af6f18d28",
        "49e3be72dbdafbe735a6a8f565280956b5397ecb97c8db929f3ffdc360e34a30",
        "BiGRUEncoderV2", 64, 578432,
    ),
    "v7-compact": ModelSpec(
        "v7/transformer-compact-s44-control/endpoint.pt",
        "4728b5d15906031a83df24595b29c593b1cde5679ae7d883c745a90504099e07",
        "cfdac9512e3bd2370fc19efe85fef77a7e2d7e9369f1b714911fd4519bb3bccc",
        "TransformerEncoderV6", 64, 599552,
    ),
    "v6-full": ModelSpec(
        "v6/full-transformer-d100/endpoint.pt",
        "57b2e39ec6995a336bc72ec36cda1256fa4975dfbe2e6a267d7e113906a1264c",
        "792ef1d771f128e1e90b34fdda43f40f30aa03bfcf87bbddb1c915db1a2289a6",
        "TransformerEncoderV6", 128, 1330048,
    ),
}


class ResearchEmbedder(CustomEmbedder):
    def __init__(self, root, spec, model_id):
        import torch
        from tokenizers import Tokenizer
        from src.model.encoder_v2 import BiGRUEncoderV2
        from src.model.transformer_v6 import TransformerEncoderV6

        checkpoint = (root / "checkpoints" / spec.path).read_bytes()
        tokenizer = (root / "models/v2/tokenizer.json").read_bytes()
        if sha256(checkpoint).hexdigest() != spec.file_sha or sha256(tokenizer).hexdigest() != TOKENIZER_SHA:
            raise ValueError("Invalid model fingerprint")
        saved = torch.load(BytesIO(checkpoint), weights_only=True, map_location="cpu")
        self.manifest = spec.manifest
        if (saved["embedding"] != self.manifest.record() or saved["max_length"] != 192
                or saved["tokenizer_sha256"] != TOKENIZER_SHA or saved["parameter_count"] != spec.count
                or (model_id.startswith("v7") and (
                    saved["initialization"] != "continuation" or saved["config"]["alpha"] != 0
                ))):
            raise ValueError("Model metadata mismatch")
        factory = BiGRUEncoderV2 if spec.architecture == "BiGRUEncoderV2" else TransformerEncoderV6
        self.model = factory(**saved["model_args"])
        self.model.load_state_dict(saved["state_dict"], strict=True)
        self.model.eval()
        self.tokenizer = Tokenizer.from_str(tokenizer.decode("utf-8"))
        self.torch = torch
        self.max_length = self.manifest.max_sequence_length
        self.pad_id = self.manifest.pad_id
        self.unk_id = self.manifest.unk_id
        torch.set_num_threads(min(4, torch.get_num_threads()))


class ModelRegistry:
    def __init__(self, root, get_v3):
        self.root = root
        self.get_v3 = get_v3
        self._lock = RLock()
        self._loaded = None

    def metadata(self):
        tokenizer_present = (self.root / "models/v2/tokenizer.json").is_file()
        return [
            spec.manifest.record() | {
                "id": model_id, "checkpoint_file_sha256": spec.file_sha,
                "parameters": spec.count,
                "available": tokenizer_present and (self.root / "checkpoints" / spec.path).is_file(),
                "status": "serving" if model_id == "v3-control" else "experimental",
            }
            for model_id, spec in MODELS.items()
        ]

    def encode(self, model_id, texts):
        spec = MODELS[model_id]
        with self._lock:
            if model_id == "v3-control":
                model = self.get_v3()
            else:
                if self._loaded is None or self._loaded[0] != model_id:
                    self._loaded = None
                    self._loaded = model_id, ResearchEmbedder(self.root, spec, model_id)
                model = self._loaded[1]
            if model.manifest != spec.manifest:
                raise ValueError("Unexpected embedding space")
            vectors = model.encode(texts)
            if len(vectors) != len(texts):
                raise ValueError("Incomplete encoder output")
            for vector in vectors:
                spec.manifest.validate(vector)
            return vectors
