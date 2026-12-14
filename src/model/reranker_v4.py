"""CPU-friendly joint query/passage neural reranker (no external model weights).

The embedding and BiGRU layers can be initialized from the user's own V3
BiGRU encoder (which was trained from scratch), then fine-tuned jointly.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class JointBiGRUReranker(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int = 0,
                 embedding_dim: int = 64, hidden_dim: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        if vocab_size < 3 or pad_id < 0 or pad_id >= vocab_size:
            raise ValueError('Invalid tokenizer configuration')
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers=1,
                          batch_first=True, bidirectional=True)
        d = 2 * hidden_dim
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d * 4), nn.Linear(d * 4, 64),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def init_from_encoder_state(self, pretrained_state: dict[str, torch.Tensor]):
        """Copy ONLY embedding and BiGRU weights from our own encoder."""
        desired = self.state_dict()
        keys = [k for k in desired if k.startswith('embedding.') or k.startswith('gru.')]
        for key in keys:
            if key not in pretrained_state or desired[key].shape != pretrained_state[key].shape:
                raise ValueError(f'Missing or mismatched source tensor: {key}')
        with torch.no_grad():
            for key in keys:
                desired[key].copy_(pretrained_state[key])
        return len(keys)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor,
                question_lengths: torch.Tensor) -> torch.Tensor:
        """Return one relevance logit per concatenated [query, SEP, passage].

        question_lengths is the position of SEP (number of query tokens).
        """
        if ids.ndim != 2 or lengths.ndim != 1 or question_lengths.ndim != 1:
            raise ValueError('Invalid tensor dimensions')
        if len(ids) != len(lengths) or len(ids) != len(question_lengths):
            raise ValueError('Batch lengths do not match')
        if (question_lengths < 1).any() or (lengths < question_lengths + 2).any() or (lengths > ids.shape[1]).any():
            raise ValueError('Expected nonempty question and passage separated by one SEP token')
        x = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded_packed, _ = self.gru(packed)
        encoded, _ = pad_packed_sequence(encoded_packed, batch_first=True,
                                         total_length=ids.shape[1])
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        q_mask = (positions < question_lengths.unsqueeze(1)).unsqueeze(-1)
        p_mask = ((positions > question_lengths.unsqueeze(1)) &
                  (positions < lengths.unsqueeze(1))).unsqueeze(-1)
        q_vec = (encoded * q_mask).sum(1) / question_lengths.unsqueeze(1).to(encoded.dtype)
        p_len = lengths - question_lengths - 1
        p_vec = (encoded * p_mask).sum(1) / p_len.unsqueeze(1).to(encoded.dtype)
        features = torch.cat([q_vec, p_vec, (q_vec - p_vec).abs(), q_vec * p_vec], dim=1)
        return self.head(self.dropout(features)).squeeze(-1)


def pair_ids(q: list[int], p: list[int], separator_id: int,
             max_query_tokens: int = 48, max_pair_tokens: int = 192) -> tuple[list[int], int]:
    """Truncate query first, then passage, retaining at least one token each."""
    if not q or not p or max_query_tokens < 1 or max_pair_tokens < 3:
        raise ValueError('Empty input or invalid sequence limits')
    qt = q[:min(max_query_tokens, max_pair_tokens - 2)]
    pt = p[:max_pair_tokens - len(qt) - 1]
    if not pt:
        raise ValueError('No room for a passage token')
    return qt + [separator_id] + pt, len(qt)


def pad_pairs(pairs: list[tuple[list[int], int]], pad_id: int):
    if not pairs:
        raise ValueError('Empty batch')
    lengths = torch.tensor([len(ids) for ids, _ in pairs], dtype=torch.long)
    question_lengths = torch.tensor([qlen for _, qlen in pairs], dtype=torch.long)
    ids = torch.full((len(pairs), int(lengths.max())), pad_id, dtype=torch.long)
    for i, (seq, _) in enumerate(pairs):
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    return ids, lengths, question_lengths
