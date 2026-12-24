# -*- coding: utf-8 -*-
"""本地向量库模块：用 NumPy 实现向量检索，文本元数据用 JSON 持久化。

持久化文件：
- data/index/vectors.npy   文本块向量矩阵（已做 L2 归一化）
- data/index/chunks.json   文本块元数据

检索策略支持：
- 纯稠密向量（余弦相似度）
- 稠密 + BM25 词法混合（RRF 融合）
- 相似度阈值过滤 + MMR 去重
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config
from .embeddings import get_embedder
from .retrieval import BM25, mmr_select, rrf_fuse, threshold_filter
from .splitter import Chunk


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化，避免除零。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class VectorStore:
    """封装向量矩阵的构建、保存、加载与检索。"""

    def __init__(self, vectors_path: Path, meta_path: Path) -> None:
        self.vectors_path = Path(vectors_path)
        self.meta_path = Path(meta_path)
        self.vectors: np.ndarray | None = None
        self.chunks: list[dict] = []
        self.bm25: BM25 | None = None

    def _build_bm25(self) -> None:
        self.bm25 = BM25([c["text"] for c in self.chunks]) if self.chunks else None

    def build(self, chunks: list[Chunk]) -> None:
        """对文本块向量化并写入本地。"""
        if not chunks:
            raise ValueError("没有可写入的文本块")

        embedder = get_embedder()
        vectors = embedder.embed([c.text for c in chunks]).astype(np.float32)
        self.vectors = _l2_normalize(vectors)

        self.chunks = [
            {
                "id": i,
                "text": c.text,
                "source": c.source,
                "page": c.page,
                "chunk_index": c.chunk_index,
            }
            for i, c in enumerate(chunks)
        ]
        self._build_bm25()
        self._save()

    def _save(self) -> None:
        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(self.vectors_path), self.vectors)
        self.meta_path.write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self) -> bool:
        """从磁盘加载向量与元数据；不存在时返回 False。"""
        if not self.vectors_path.exists() or not self.meta_path.exists():
            return False
        self.vectors = np.load(str(self.vectors_path))
        self.chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._build_bm25()
        return True

    @property
    def is_loaded(self) -> bool:
        return self.vectors is not None

    def search(
        self,
        query: str,
        k: int | None = None,
        use_rerank: bool | None = None,
    ) -> list[dict]:
        """检索与 query 最相关的 k 个文本块（支持混合检索 + 可选 Rerank + 阈值 + MMR）。

        Reranker 顺序（固定）：候选召回（RRF 排序取 CANDIDATE_POOL）→ Cross-Encoder Rerank → MMR。
        - 对照臂（use_rerank=False 或默认 RERANK_ENABLED=False）：与 P1-1 完全一致；
        - `score` 始终保留原召回/RRF 融合分数，`dense` 始终保留稠密余弦相似度（供 RELEVANCE_THRESHOLD 使用），
          `rerank_score` 在开启 Rerank 时为 Cross-Encoder 原始分数、未开启时为 None，兼容下游字段读取。
        """
        if not self.is_loaded:
            raise RuntimeError("向量库尚未加载")
        k = k or config.TOP_K
        rerank_flag = config.RERANK_ENABLED if use_rerank is None else bool(use_rerank)

        embedder = get_embedder()
        query_vector = embedder.embed_query(query).astype(np.float32)
        if query_vector.shape[0] != self.vectors.shape[1]:
            raise RuntimeError(
                "向量维度不匹配，可能是切换了向量化模式，请重新运行 build_index.py 建库"
            )
        query_vector = query_vector / (np.linalg.norm(query_vector) or 1.0)

        # 稠密相似度（已归一化向量做内积 = 余弦相似度）
        dense = self.vectors @ query_vector

        # 相似度阈值只作用于稠密余弦（0~1 区间，语义可解释）；
        # 若作用在 RRF 融合分（约 0.03 量级）上，设 0.5 会全被过滤后静默回退。
        allowed = threshold_filter(dense, config.SIM_THRESHOLD)
        if not allowed:
            allowed = [int(i) for i in np.argsort(-dense)[: config.CANDIDATE_POOL]]
        allowed_set = set(allowed)

        if config.RETRIEVAL_STRATEGY == "hybrid" and self.bm25 is not None:
            scores = rrf_fuse(dense, self.bm25.scores(query))
        else:
            scores = dense

        candidates = [int(i) for i in np.argsort(-scores) if int(i) in allowed_set]
        if not candidates:
            candidates = [int(i) for i in np.argsort(-scores)[: config.CANDIDATE_POOL]]
        candidates = candidates[: config.CANDIDATE_POOL]

        # 精排分数视图：不开 Rerank 时就是原 scores；开 Rerank 时仅在候选池位置覆写为 rerank 分数
        rank_scores = scores
        rerank_score_map: dict[int, float] = {}
        if rerank_flag and candidates:
            from .rerank import get_reranker

            reranker = get_reranker(config.RERANK_MODEL)
            doc_texts = [self.chunks[idx]["text"] for idx in candidates]
            r_values = reranker.score(query, doc_texts)
            rank_scores = np.asarray(scores, dtype=np.float64).copy()
            for idx, rv in zip(candidates, r_values):
                rerank_score_map[idx] = float(rv)
                rank_scores[idx] = float(rv)

        # 固定先 Rerank 后 MMR：MMR 的 relevance 项使用 rank_scores（即精排分），diversity 项仍用向量余弦
        if config.MMR_ENABLED and len(candidates) > k:
            selected = mmr_select(
                candidates,
                self.vectors,
                rank_scores,
                lambda_=config.MMR_LAMBDA,
                top_k=k,
            )
        elif rerank_flag:
            # 不开 MMR 时，Rerank 臂按精排分降序直接取 top-k（稳定排序保证同分不乱序）
            selected = sorted(candidates, key=lambda i: -rank_scores[i])[:k]
        else:
            selected = candidates[:k]

        return [
            {
                "score": float(scores[idx]),
                "dense": float(dense[idx]),
                "rerank_score": rerank_score_map.get(idx),
                "chunk": self.chunks[idx],
            }
            for idx in selected
        ]
