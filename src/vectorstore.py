# -*- coding: utf-8 -*-
"""本地向量库模块：用 NumPy 实现向量检索，文本元数据用 JSON 持久化。

持久化文件：
- data/index/vectors.npy   文本块向量矩阵（已做 L2 归一化）
- data/index/chunks.json   文本块元数据

检索策略支持：
- 纯稠密向量（余弦相似度）
- 稠密 + BM25 词法混合（RRF 融合）
- 相似度阈值过滤 + MMR 去重 + 可选 Cross-Encoder 精排

两层阈值分工（务必区分，不要混用）：
1. 第一层 `SIM_THRESHOLD`（本文件 `search`）：只作用于**稠密余弦候选过滤**（`threshold_filter(dense, sim_threshold)`）。
   若所有稠密候选都低于 `SIM_THRESHOLD`（全部被过滤），**不会直接拒答**，而是回退取 `dense` 分数最高的前
   `CANDIDATE_POOL` 个候选继续走 RRF/精排/MMR，保证下游仍有候选可做拒答判定。
2. 第二层 `RELEVANCE_THRESHOLD`（`src/rag.py` 的 `retrieve`）：在 `search` 返回最终 Top-K `hits` 后做
   **最终拒答判定**：若 `max(h["dense"] for h in hits) < RELEVANCE_THRESHOLD` 则返回空列表触发硬拒答。
   拒答信号始终用**原始稠密余弦 `dense`**（0~1 语义尺度），不使用 RRF 融合分或 Cross-Encoder `rerank_score`，
   以保证开启 Rerank 前后拒答量纲一致、与历史口径可比。
"""
from __future__ import annotations

import json
import os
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
        chunks_meta = [
            {
                "id": i,
                "text": c.text,
                "source": c.source,
                "page": c.page,
                "chunk_index": c.chunk_index,
            }
            for i, c in enumerate(chunks)
        ]
        self.build_from_arrays(chunks_meta, _l2_normalize(vectors))

    def build_from_arrays(self, chunks_meta: list[dict], vectors: np.ndarray) -> None:
        """写入已对齐的元数据与向量矩阵并原子落盘（供全量/增量建库共用）。"""
        vectors = np.asarray(vectors, dtype=np.float32)
        if not chunks_meta:
            raise ValueError("没有可写入的文本块")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks_meta):
            raise ValueError(
                f"向量行数 ({vectors.shape[0] if vectors.ndim == 2 else vectors.ndim}) "
                f"与文本块数量 ({len(chunks_meta)}) 不一致"
            )
        self.vectors = vectors
        self.chunks = chunks_meta
        self._build_bm25()
        self._save()

    def _save(self) -> None:
        """先写临时文件再 os.replace 原子替换，避免中途崩溃留下半截索引。"""
        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_vec = self.vectors_path.with_name(self.vectors_path.name + ".tmp")
        tmp_meta = self.meta_path.with_name(self.meta_path.name + ".tmp")
        with open(tmp_vec, "wb") as f:
            np.save(f, self.vectors)
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        os.replace(tmp_vec, self.vectors_path)
        os.replace(tmp_meta, self.meta_path)

    def load(self) -> bool:
        """从磁盘加载向量与元数据；文件不存在时返回 False；损坏或不一致时抛出明确重建指引。"""
        if not self.vectors_path.exists() or not self.meta_path.exists():
            return False
        try:
            vectors = np.load(str(self.vectors_path))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"向量文件损坏无法读取（{self.vectors_path}）：{exc}。"
                "请重新运行 .venv\\Scripts\\python.exe scripts\\build_index.py 全量重建索引。"
            ) from exc
        try:
            chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"文本块元数据损坏无法解析（{self.meta_path}）：{exc}。"
                "请重新运行 scripts/build_index.py 全量重建索引。"
            ) from exc
        if vectors.ndim != 2 or len(chunks) != vectors.shape[0]:
            raise RuntimeError(
                f"索引不一致：向量矩阵形状 {vectors.shape} 与文本块数量 {len(chunks)} 不匹配。"
                "请重新运行 scripts/build_index.py 全量重建索引。"
            )
        self.vectors = vectors
        self.chunks = chunks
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
        sim_threshold: float | None = None,
    ) -> list[dict]:
        """检索与 query 最相关的 k 个文本块（支持混合检索 + 可选 Rerank + 阈值 + MMR）。

        第一层阈值 `SIM_THRESHOLD`（sim_threshold 参数可临时覆盖）：只过滤稠密余弦低于该值的候选；
        若全部被过滤则回退取 dense 前 `CANDIDATE_POOL`，不直接拒答（第二层拒答在 `rag.retrieve` 按
        Top-K 最大 `dense` 余弦 `< RELEVANCE_THRESHOLD` 判定）。

        Reranker 顺序（固定）：候选召回（RRF 排序取 CANDIDATE_POOL）→ Cross-Encoder Rerank → MMR。
        - 对照臂（use_rerank=False 或默认 RERANK_ENABLED=False）：与 P1-1 完全一致；
        - `score` 始终保留原召回/RRF 融合分数，`dense` 始终保留稠密余弦相似度（供 RELEVANCE_THRESHOLD 使用），
          `rerank_score` 在开启 Rerank 时为 Cross-Encoder 原始分数、未开启时为 None，兼容下游字段读取。
        """
        if not self.is_loaded:
            raise RuntimeError("向量库尚未加载")
        k = k or config.TOP_K
        rerank_flag = config.RERANK_ENABLED if use_rerank is None else bool(use_rerank)
        sim_th = config.SIM_THRESHOLD if sim_threshold is None else float(sim_threshold)

        embedder = get_embedder()
        query_vector = embedder.embed_query(query).astype(np.float32)
        if query_vector.shape[0] != self.vectors.shape[1]:
            raise RuntimeError(
                "向量维度不匹配，可能是切换了向量化模式，请重新运行 build_index.py 建库"
            )
        query_vector = query_vector / (np.linalg.norm(query_vector) or 1.0)

        # 稠密相似度（已归一化向量做内积 = 余弦相似度）
        dense = self.vectors @ query_vector

        # SIM_THRESHOLD 只作用于稠密余弦（0~1 区间，语义可解释）；
        # 若作用在 RRF 融合分（约 0.03 量级）上，设 0.5 会全被过滤后静默回退。
        allowed = threshold_filter(dense, sim_th)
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
