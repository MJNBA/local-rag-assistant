# -*- coding: utf-8 -*-
"""评测指标：检索指标（Hit@K / Recall@K / MRR）与生成指标（关键词覆盖率）。"""
from __future__ import annotations


def hit_rate_at_k(ranked_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Top-K 中是否命中任一期望项，返回 0/1。"""
    if not expected_ids:
        return 0.0
    top = ranked_ids[:k]
    return 1.0 if any(e in top for e in expected_ids) else 0.0


def recall_at_k(ranked_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Top-K 召回期望项的比例。"""
    if not expected_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & set(expected_ids)) / len(set(expected_ids))


def mrr(ranked_ids: list[str], expected_ids: list[str]) -> float:
    """首个命中期望项的倒数排名（Mean Reciprocal Rank 单条值）。"""
    for index, item in enumerate(ranked_ids, start=1):
        if item in expected_ids:
            return 1.0 / index
    return 0.0


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """回答覆盖关键要点的比例（离线生成评测的轻量代理指标）。"""
    if not keywords:
        return 0.0
    lowered = answer.lower()
    return sum(1 for kw in keywords if kw.lower() in lowered) / len(keywords)
