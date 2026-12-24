# -*- coding: utf-8 -*-
"""Cross-Encoder 重排模块：基于 fastembed TextCrossEncoder（ONNX，免 PyTorch）。

设计说明：
- 惰性加载模型：导入本模块不触发模型下载或 ONNX 初始化，只有真正启用 Reranker 时才加载；
- 模型默认 `BAAI/bge-reranker-base`（中英双语，适合中文教程 + 英文论文混合库）；
- `score()` 返回 Cross-Encoder 原始分数（只用于相对排序，与稠密余弦相似度 `dense` 不属同一尺度，
  传入 MMR 前由 `mmr_select` 内部做 min-max 归一化，不会污染阈值 `RELEVANCE_THRESHOLD`）。
"""
from __future__ import annotations

from . import config

_RERANKER_CACHE: dict[str, "CrossEncoderReranker"] = {}


class CrossEncoderReranker:
    """对 (query, document) 候选对逐个打分的 Cross-Encoder 封装。"""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name or config.RERANK_MODEL
        self.batch_size = batch_size or getattr(config, "RERANK_BATCH_SIZE", 1)
        self.threads = threads if threads is not None else getattr(config, "RERANK_THREADS", 4)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError:  # 兼容未来 fastembed 版本把 TextCrossEncoder 提到顶层导出
                from fastembed import TextCrossEncoder
            self._model = TextCrossEncoder(
                model_name=self.model_name,
                threads=self.threads,
                lazy_load=False,
            )
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """对候选文档列表打分，返回与 documents 等长、顺序对应的分数列表。"""
        if not documents:
            return []
        model = self._ensure_model()
        scores = list(model.rerank(query, documents, batch_size=self.batch_size))
        if len(scores) != len(documents):
            raise RuntimeError(
                f"Reranker 返回分数数量异常：期望 {len(documents)}，实得 {len(scores)}"
            )
        return [float(s) for s in scores]


def get_reranker(model_name: str | None = None) -> CrossEncoderReranker:
    """按模型名返回进程内共享的 Reranker 实例（避免每次查询重复加载 ONNX 权重）。"""
    name = model_name or config.RERANK_MODEL
    if name not in _RERANKER_CACHE:
        _RERANKER_CACHE[name] = CrossEncoderReranker(model_name=name)
    return _RERANKER_CACHE[name]


def clear_reranker_cache() -> None:
    """清空进程内 Reranker 缓存（测试或显式释放内存时使用）。"""
    _RERANKER_CACHE.clear()
