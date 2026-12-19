# -*- coding: utf-8 -*-
import numpy as np

from src.retrieval import BM25, mmr_select, rrf_fuse, threshold_filter, tokenize


def test_tokenize_chinese_bigram():
    tokens = tokenize("智能体")
    assert "智能" in tokens or "体" in tokens


def test_bm25_prefers_exact_match():
    bm = BM25(["检索增强生成 RAG 流程", "苹果香蕉", "今天天气很好"])
    scores = bm.scores("RAG 检索增强生成")
    assert int(np.argmax(scores)) == 0


def test_rrf_fuse_nonnegative():
    dense = np.array([0.9, 0.1, 0.5], dtype=np.float32)
    lexical = np.array([0.2, 0.8, 0.4], dtype=np.float32)
    fused = rrf_fuse(dense, lexical)
    assert (fused >= 0).all()


def test_threshold_filter_sorted():
    scores = np.array([0.1, 0.9, 0.3], dtype=np.float32)
    assert threshold_filter(scores, 0.3) == [1, 2]


def test_mmr_select_top_k():
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    selected = mmr_select([0, 1, 2], vectors, scores, lambda_=0.7, top_k=2)
    assert len(selected) == 2
    assert 0 in selected
