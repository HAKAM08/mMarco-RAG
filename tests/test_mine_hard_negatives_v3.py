"""Run: python -m pytest tests/test_mine_hard_negatives_v3.py -q"""
from scripts.mine_hard_negatives_v3 import (
    BM25Index, is_too_similar, mine_query, normalize, prepare_candidates,
)


def test_global_positives_never_mined():
    rows = [
        {"query": "chat noir", "positive": "Un chat noir dort sur le canapé", "negative": "Une voiture rouge est rapide"},
        {"query": "voiture rouge", "positive": "Une voiture rouge est rapide", "negative": "Des chats aiment la nourriture"},
        {"query": "nourriture pour chat", "positive": "Le chat mange de la nourriture", "negative": "Le chat mange une pomme verte"},
    ]
    passages, sigs, qs, positives, negatives, global_pos = prepare_candidates(rows)
    assert normalize("Une voiture rouge est rapide") in global_pos
    assert normalize("Une voiture rouge est rapide") not in sigs
    assert len(passages) == 2
    ix = BM25Index(passages)
    ranked = ix.top_ranked("chat nourriture", 10)
    mined = mine_query("chat nourriture", ranked, passages, sigs, set(), set(), 2, .75)
    assert all(normalize(x["text"]) not in global_pos for x in mined)
    assert all(x["relevance_for_this_question"] == "UNJUDGED" for x in mined)


def test_near_duplicate_and_explicit_negative_exclusion():
    gold = "Le chien court dans le grand jardin avec ses amis"
    assert is_too_similar(normalize(gold), [normalize(gold)], 0.75)
    passages = ["Le chat mange de la nourriture", "Le chat est un mammifère domestique"]
    ranked = BM25Index(passages).top_ranked("chat mange nourriture", 10)
    result = mine_query("chat mange nourriture", ranked, passages,
                        [normalize(x) for x in passages],
                        {normalize(passages[0])},
                        {normalize(passages[1])}, 1, .75)
    assert result == []


def test_reproducible_bm25_order():
    passages = ["La capitale de la France est Paris", "Les capitales sont des villes", "La ville de Londres"]
    index = BM25Index(passages)
    assert index.top_ranked("capitale France", 3) == index.top_ranked("capitale France", 3)
    assert index.top_ranked("mot totalement introuvable", 3) == []
