"""Diagnose the custom BiGRU retriever before increasing dataset size.

Copy to scripts/diagnose_retrieval.py and run from project root:
    python scripts/diagnose_retrieval.py
No files are changed, no downloads are performed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_retrieval import encode_texts, load_rows  # noqa: E402
from src.model.encoder import BiGRUEncoder  # noqa: E402
from src.training.train import tokenize  # noqa: E402

DATA = ROOT / 'data' / 'processed'
CHECKPOINT = ROOT / 'checkpoints' / 'best_encoder.pt'


def token_stats(rows, vocab, max_length):
    total = unknown = truncated = 0
    text_count = 0
    for row in rows:
        for field in ('query', 'positive', 'negative'):
            tokens = tokenize(row[field])
            total += len(tokens)
            unknown += sum(t not in vocab for t in tokens)
            truncated += max(0, len(tokens) - max_length)
            text_count += 1
    return (100.0 * unknown / max(total, 1),
            100.0 * truncated / max(total, 1),
            total / max(text_count, 1))


def main():
    train = load_rows(DATA / 'train.jsonl')
    validation = load_rows(DATA / 'validation.jsonl')
    vocab = json.loads((DATA / 'vocab.json').read_text(encoding='utf-8'))
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if ckpt['vocab_size'] != len(vocab):
        raise ValueError('Checkpoint and vocabulary mismatch.')
    model = BiGRUEncoder(
        vocab_size=len(vocab),
        embedding_dim=ckpt.get('embedding_dim', 64),
        hidden_dim=ckpt.get('hidden_dim', 64),
        output_dim=ckpt.get('output_dim', 128),
    )
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    max_length = ckpt['max_length']

    print('=== TOKEN COVERAGE ===')
    for name, rows in [('TRAIN', train), ('VALIDATION', validation)]:
        unk, cut, avg = token_stats(rows, vocab, max_length)
        print(f'{name}: unknown tokens={unk:.1f}% | truncated tokens={cut:.1f}% | avg tokens/text={avg:.1f}')

    print('\n=== CHECKPOINT / PAIRWISE SANITY CHECK ===')
    q = encode_texts([r['query'] for r in validation], model, vocab, max_length)
    p = encode_texts([r['positive'] for r in validation], model, vocab, max_length)
    n = encode_texts([r['negative'] for r in validation], model, vocab, max_length)
    positive_sim = (q * p).sum(dim=1)
    negative_sim = (q * n).sum(dim=1)
    accuracy = (positive_sim > negative_sim).float().mean().item()
    print(f'Calculated validation pairwise accuracy: {accuracy:.3f}')
    print(f'Saved checkpoint pairwise accuracy: {ckpt.get("best_val_pairwise_accuracy", "not stored")}')
    print(f'Mean similarity: query-positive={positive_sim.mean().item():.3f} | query-negative={negative_sim.mean().item():.3f}')

    print('\n=== FULL CANDIDATE RANKING ===')
    by_query = {}
    passages = set()
    for row in validation:
        by_query.setdefault(row['query'], set()).add(row['positive'])
        passages.update((row['positive'], row['negative']))
    queries = sorted(by_query)
    corpus = sorted(passages)
    candidates = encode_texts(corpus, model, vocab, max_length)
    query_vectors = encode_texts(queries, model, vocab, max_length)
    scores = query_vectors @ candidates.T
    ordering = scores.argsort(dim=1, descending=True)
    corpus_index = {passage: i for i, passage in enumerate(corpus)}
    ranks = []
    for i, query in enumerate(queries):
        positions = {j: rank + 1 for rank, j in enumerate(ordering[i].tolist())}
        ranks.append(min(positions[corpus_index[p]] for p in by_query[query]))
    print(f'Queries={len(queries)}, candidate passages={len(corpus)}')
    print(f'Top-1 positive passage for {sum(r <= 1 for r in ranks)}/{len(ranks)} queries')
    print(f'Top-5 positive passage for {sum(r <= 5 for r in ranks)}/{len(ranks)} queries')
    print(f'Median rank of first relevant passage: {sorted(ranks)[len(ranks)//2]}')

    if len(corpus) > 1:
        cosine_matrix = candidates @ candidates.T
        off_diagonal = cosine_matrix[~torch.eye(len(corpus), dtype=torch.bool)]
        print(f'Mean passage-to-passage cosine similarity: {off_diagonal.mean().item():.3f}')

    print('\n=== THREE QUALITATIVE EXAMPLES ===')
    for i in range(min(3, len(queries))):
        query = queries[i]
        best_gold = sorted(by_query[query])[0]
        print(f'\nQuestion: {query[:160]}')
        print(f'First relevant passage rank: {ranks[i]}')
        print(f'Annotated relevant passage: {best_gold[:180]}')
        for rank, idx in enumerate(ordering[i, :3].tolist(), start=1):
            print(f'  Predicted {rank} (score {scores[i, idx].item():.3f}): {corpus[idx][:180]}')

    print('\nThis is diagnostic output, not a final test-set evaluation.')


if __name__ == '__main__':
    main()
