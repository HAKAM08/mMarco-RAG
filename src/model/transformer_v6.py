"""Research-only bidirectional encoder trained from random weights."""
import torch
from torch import nn
from torch.nn import functional as F


class TransformerEncoderV6(nn.Module):
    def __init__(self, vocab_size=8000, pad_id=0, max_length=192, width=128,
                 layers=2, heads=4, feedforward=256, output_dim=128, dropout=.2):
        super().__init__()
        sizes = (vocab_size, max_length, width, layers, heads, feedforward, output_dim)
        if (any(type(size) is not int or size < 1 for size in sizes)
                or vocab_size < 3 or not 0 <= pad_id < vocab_size or width % heads
                or not 0 <= dropout < 1):
            raise ValueError("Invalid Transformer architecture")
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=pad_id)
        self.position = nn.Embedding(max_length, width)
        nn.init.normal_(self.position.weight, std=.02)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, feedforward, dropout=dropout,
                                       activation="gelu", batch_first=True)
            for _ in range(layers)
        ])
        self.projection = nn.Linear(width, output_dim)

    def forward(self, ids, lengths):
        if (ids.ndim != 2 or not ids.shape[0] or ids.shape[1] > self.max_length
                or lengths.ndim != 1 or len(lengths) != len(ids)
                or lengths.dtype != torch.long
                or ((lengths < 1) | (lengths > ids.shape[1])).any()):
            raise ValueError("Lengths must describe nonempty sequences within the position table")
        positions = torch.arange(ids.shape[1], device=ids.device)
        padding = positions[None, :] >= lengths[:, None]
        hidden = self.dropout(self.embedding(ids) + self.position(positions))
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=padding)
        pooled = hidden.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1) / lengths[:, None]
        return F.normalize(self.projection(pooled), dim=-1)
