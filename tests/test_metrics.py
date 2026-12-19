# -*- coding: utf-8 -*-
from src.metrics import hit_rate_at_k, keyword_coverage, mrr, recall_at_k, refusal_detected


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


def test_refusal_detected_short_and_long():
    assert refusal_detected("未在知识库中找到相关内容，请换个问题试试。") is True
    long_answer = (
        "RAG 是检索增强生成，完整流程包括文档加载、数据清洗、文本分块、向量化、"
        "相似度检索、上下文拼接与生成答案。资料中未找到相关细节的部分，并不影响整体结论。"
    )
    assert len(long_answer) > 60
    assert refusal_detected(long_answer) is False
