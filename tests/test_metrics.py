# -*- coding: utf-8 -*-
from src.metrics import hit_rate_at_k, keyword_coverage, mrr, recall_at_k


def test_hit_rate_at_k():
    assert hit_rate_at_k(["a", "b"], ["b"], 2) == 1.0
    assert hit_rate_at_k(["a", "b"], ["c"], 2) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "x", "c"], ["a", "b"], 2) == 0.5


def test_mrr():
    assert mrr(["a", "b"], ["b"]) == 0.5
    assert mrr(["a", "b"], ["c"]) == 0.0


def test_keyword_coverage():
    assert keyword_coverage("RAG 是检索增强生成", ["检索增强生成"]) == 1.0
    assert keyword_coverage("完全无关", ["检索增强生成"]) == 0.0
