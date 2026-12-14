"""Use the user's own V3 encoder with the BPE vocabulary trained from scratch."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

from .provenance import EmbeddingManifest


class CustomEmbedder:
    def __init__(self, root: Path, checkpoint: Path | None = None):
        import torch
        from tokenizers import Tokenizer
        from src.model.encoder_v2 import BiGRUEncoderV2

        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        root = Path(root)
        ckpt_path = checkpoint or root / "checkpoints" / "v3" / "control_best.pt"
        tok_path = root / "models" / "v2" / "tokenizer.json"
        if not ckpt_path.is_file() or not tok_path.is_file():
            raise FileNotFoundError(f"Need custom checkpoint at {ckpt_path} and tokenizer at {tok_path}")
        checkpoint_bytes = ckpt_path.read_bytes()
        tokenizer_bytes = tok_path.read_bytes()
        saved = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        digest = hashlib.sha256(tokenizer_bytes).hexdigest()
        if saved.get("tokenizer_sha256") != digest:
            raise ValueError("Tokenizer SHA-256 does not match the trained checkpoint")
        self.tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
        self.model = BiGRUEncoderV2(**saved["model_args"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.max_length = saved["max_length"]
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.unk_id = self.tokenizer.token_to_id("[UNK]")
        if self.pad_id is None or self.unk_id is None:
            raise ValueError("Missing PAD/UNK special tokens")
        if (self.model.embedding.num_embeddings != self.tokenizer.get_vocab_size()
                or self.model.embedding.padding_idx != self.pad_id):
            raise ValueError("Loaded model and tokenizer configuration disagree")
        self.manifest = EmbeddingManifest(
            architecture="BiGRUEncoderV2", model_version="1",
            checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
            tokenizer_sha256=digest, vocabulary_size=self.tokenizer.get_vocab_size(),
            max_sequence_length=self.max_length, dimensions=self.model.projection.out_features,
            token_embedding_width=self.model.embedding.embedding_dim,
            hidden_width=self.model.gru.hidden_size, dropout=self.model.dropout.p,
            pad_id=self.pad_id, unk_id=self.unk_id,
        )

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        torch = self.torch
        vectors: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                seqs = [e.ids[:self.max_length] or [self.unk_id]
                        for e in self.tokenizer.encode_batch(texts[start:start + batch_size], add_special_tokens=False)]
                lengths = torch.tensor([len(seq) for seq in seqs], dtype=torch.long)
                ids = torch.full((len(seqs), max(len(seq) for seq in seqs)), self.pad_id, dtype=torch.long)
                for i, seq in enumerate(seqs):
                    ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                vectors.extend(self.model(ids, lengths).cpu().tolist())
        return vectors
