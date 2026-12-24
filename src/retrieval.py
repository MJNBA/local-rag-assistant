# -*- coding: utf-8 -*-
"""检索模块：词法检索（BM25）、稠密/词法混合、相似度阈值过滤与 MMR 去重。

本模块为纯函数实现，便于单测与 A/B 对比：
- tokenize / BM25：自实现 BM25 词法检索
- rrf_fuse：Reciprocal Rank Fusion 融合稠密与词法排序
- threshold_filter：按相似度阈值过滤低相关候选
- mmr_select：Maximal Marginal Relevance，平衡相关性与多样性
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """中文按单字 + 二元组、英文按单词，生成检索 token。"""
    text = text.lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        tokens.append(match.group())
    han = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend(han[i] + han[i + 1] for i in range(len(han) - 1))
    return tokens


class BM25:
    """自实现 BM25（倒排索引加速），无外部依赖。

    打分公式与早期逐文档扫描版完全一致，但预建 postings（term -> [(doc_idx, tf), ...]），
    查询时只遍历包含查询词命中的文档倒排表，避免“每个查询词扫全库 N 篇文档”的 O(|Q|*N) 退化。
    """

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(corpus)
        self.doc_len = np.zeros(self.n, dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        df: Counter = Counter()

        # 按文档下标升序追加到 postings，保证查询累加顺序与原实现一致
        for i, text in enumerate(corpus):
            tokens = tokenize(text)
            self.doc_len[i] = len(tokens)
            tf_counter = Counter(tokens)
            for term, tf in tf_counter.items():
                self.postings.setdefault(term, []).append((i, tf))
            for term in tf_counter:
                df[term] += 1

        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        # 预计算每个倒排项的静态 BM25 权重因子（不含查询相关的 idf）与下标数组，
        # 查询时用 NumPy 向量切片累加，避免 Python 循环里逐次 NumPy 标量索引（高频词帖表长时提速一个数量级）
        avgdl = self.avgdl or 1.0
        self._posting_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, items in self.postings.items():
            docs = np.fromiter((d for d, _ in items), dtype=np.intp, count=len(items))
            tfs = np.fromiter((tf for _, tf in items), dtype=np.float64, count=len(items))
            norms = tfs + k1 * (1.0 - b + b * self.doc_len[docs].astype(np.float64) / avgdl)
            factors = (tfs * (k1 + 1.0)) / norms
            self._posting_arrays[term] = (docs, factors)

    def scores(self, query: str) -> np.ndarray:
        """返回 query 对语料中每篇文档的 BM25 分数（向量化倒排累加，公式与逐文档实现一致）。"""
        query_terms = tokenize(query)
        scores = np.zeros(self.n, dtype=np.float64)
        if not query_terms or self.n == 0:
            return scores.astype(np.float32)

        for term in query_terms:
            idf = self.idf.get(term, 0.0)
            if idf == 0.0:
                continue
            arr = self._posting_arrays.get(term)
            if arr is None:
                continue
            docs, factors = arr
            scores[docs] += idf * factors
        return scores.astype(np.float32)


def rrf_fuse(dense: np.ndarray, lexical: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion：融合两个排序，返回分数（越大越好）。"""
    dense = np.asarray(dense, dtype=np.float32)
    lexical = np.asarray(lexical, dtype=np.float32)

    def _ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(-values)
        ranks = np.empty_like(order, dtype=np.float32)
        ranks[order] = np.arange(1, len(values) + 1, dtype=np.float32)
        return ranks

    return 1.0 / (k + _ranks(dense)) + 1.0 / (k + _ranks(lexical))


def threshold_filter(scores: np.ndarray, threshold: float) -> list[int]:
    """返回分数不低于阈值的候选下标（按分数从高到低）。"""
    indices = [int(i) for i in np.where(scores >= threshold)[0]]
    indices.sort(key=lambda i: -float(scores[i]))
    return indices


def mmr_select(
    candidates: list[int],
    vectors: np.ndarray,
    scores: np.ndarray,
    lambda_: float = 0.7,
    top_k: int = 4,
) -> list[int]:
    """从候选中用 MMR 选出 top_k：相关性 (lambda) 与多样性 (1-lambda) 平衡。

    vectors 需为已 L2 归一化的矩阵；scores 先做 min-max 归一化到 [0,1]，
    避免 hybrid 下 RRF 分数（约 0.03 量级）与余弦相似度（0~1）尺度错配，
    否则多样性项会主导、把高相关候选挤掉。
    """
    candidates = list(candidates)
    if not candidates:
        return []

    scores = np.asarray(scores, dtype=np.float32)
    lo = float(scores[candidates].min()) if candidates else 0.0
    hi = float(scores[candidates].max()) if candidates else 1.0
    if hi - lo > 1e-8:
        relevance = (scores - lo) / (hi - lo)
    else:
        relevance = np.ones_like(scores)

    selected: list[int] = []
    remaining = set(candidates)
    while remaining and len(selected) < top_k:
        best_index = -1
        best_value = float("-inf")
        for i in remaining:
            rel = float(relevance[i])
            diversity = 0.0
            if selected:
                sims = [float(np.dot(vectors[i], vectors[j])) for j in selected]
                diversity = max(sims)
            value = lambda_ * rel - (1.0 - lambda_) * diversity
            if value > best_value:
                best_value = value
                best_index = i
        selected.append(best_index)
        remaining.remove(best_index)
    return selected
