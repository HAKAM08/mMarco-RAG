"""Research-only scalar pooling on the unchanged BiGRU contextual states."""
import torch
from torch import nn
from torch.nn import functional as F

from src.model.encoder_v2 import BiGRUEncoderV2


class AttentionBiGRU(BiGRUEncoderV2):
    def __init__(self, **config):
        super().__init__(**config)
        self.scorer = nn.Linear(2 * self.gru.hidden_size, 1)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)

    def encode_with_attention(self, ids, lengths):
        if (ids.ndim != 2 or not ids.shape[0] or lengths.ndim != 1 or len(lengths) != len(ids)
                or ((lengths < 1) | (lengths > ids.shape[1])).any()):
            raise ValueError("Each row needs a valid, nonempty token sequence")
        states = self.dropout(self.embedding(ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            states, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.gru(packed)
        states, _ = nn.utils.rnn.pad_packed_sequence(
            packed, batch_first=True, total_length=ids.shape[1])
        valid = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
        logits = self.scorer(states).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.softmax(dim=1)
        pooled = (states * weights.unsqueeze(-1)).sum(dim=1)
        return F.normalize(self.projection(self.dropout(pooled)), dim=-1), weights

    def forward(self, ids, lengths):
        return self.encode_with_attention(ids, lengths)[0]
