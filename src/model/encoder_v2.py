"""From-scratch French text encoder: byte-BPE IDs -> BiGRU -> masked mean -> 128-D vector.

No pretrained weights, pretrained embeddings or Hugging Face model are used here.
"""

import torch
from torch import nn
from torch.nn import functional as F


class BiGRUEncoderV2(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        output_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if vocab_size <= 2 or not (0 <= pad_id < vocab_size):
            raise ValueError("Invalid vocab_size/pad_id")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.projection = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or lengths.ndim != 1 or lengths.shape[0] != ids.shape[0]:
            raise ValueError("ids must be [batch,seq] and lengths must be [batch]")
        if (lengths < 1).any() or (lengths > ids.shape[1]).any():
            raise ValueError("Each sequence length must be between 1 and sequence width")
        embedded = self.dropout(self.embedding(ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_outputs, _ = self.gru(packed)
        states, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=ids.shape[1]
        )
        mask = (torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        pooled = (states * mask).sum(dim=1) / lengths.unsqueeze(1).to(states.dtype)
        projected = self.projection(self.dropout(pooled))
        return F.normalize(projected, p=2, dim=-1)
