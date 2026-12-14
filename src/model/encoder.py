"""Small text embedding network: randomly initialized word embeddings + BiGRU."""

import torch
from torch import nn
from torch.nn import functional as F


class BiGRUEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        output_dim: int = 128,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.bigru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.projection = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.bigru(packed)
        # Both directions of the final recurrent layer (padding was ignored).
        combined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        projected = self.projection(combined)
        return F.normalize(projected, p=2, dim=-1)
