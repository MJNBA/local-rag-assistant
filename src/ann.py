# -*- coding: utf-8 -*-
"""万级 chunk 规模的 ANN（FAISS）与 NumPy 暴力检索对比模块（独立于业务评测 ground truth）。

指标与实验规则（预注册 docs/plans/p1.md §4.1，实验运行前固定）：
1. 压测池构造：对 `data/documents` 与 `data/uploads` 的全部真实文档执行 `load_documents -> clean_documents`
   后，用更细的单一滑窗粒度 `chunk_size=300, chunk_overlap=60` 重切（生产库为 500/80），**不做跨块去重、不复制凑数**，
   得到约 1.1 万个真实文本块。池向量由当前配置的本地嵌入模型（默认 BGE small zh 512 维）L2 归一化生成，
   缓存于 `data/ann_bench/`（gitignored，可用 `--rebuild-pool` 强制重建）；不改动业务 `data/index` 与任何评测文件。
2. 查询采样：固定随机种子 `seed=20261224`，从 `data/eval/questions.jsonl` 中 **split == "dev"** 的问题文本里
   随机抽 60 条（只取 `question` 文本，绝不读取或使用任何 ground-truth 标签、不碰 test 问题），再从清洗后的
   文档原文中筛选长度 18~90 字符的真实句子（去重排序后）随机抽 140 条，合计固定 **200 条查询**。
3. 邻居真值（ground-truth neighbors）与 Recall@10 定义：
   - 每条查询的精确 Top-10 真值 = 暴力 NumPy 内积（`pool @ q_norm`）后用 `np.argsort(-sims, kind="stable")[:10]`
     得到的行号列表（与生产 `VectorStore.search` 的稠密内积完全一致，L2 归一化后内积即余弦相似度）；
   - 方法 m 的 `Recall@10` = 对 200 条查询求平均 `|Top10(m) ∩ Top10_brute| / 10`（分母固定为 10）。
   - 它与 dev/test 文档来源命中标签无关，衡量的是近似最近邻索引对精确最近邻的找回率。
4. 延迟口径（均报告 P50 / P95，单位 ms，`np.percentile` 默认线性插值；每方法先预热 5 条查询再计时 200 条）：
   - `search_only`：预先算好查询向量后，仅测单次 `search`（或 NumPy 内积+argsort）耗时；
   - `e2e_with_query_embed`：从原始查询字符串出发，每次现场调用 `embedder.embed_query(text)` 生成查询向量再检索的总耗时
     （模型已在进程内预热，与在线服务热态一致）。
5. 索引体积与耗时：`build_s` 为索引创建/训练/入库耗时（`train_s` + `add_s` 分列）；`index_file_mb` 为通过
   `faiss.write_index` 原子落盘到磁盘的 `.faiss` 文件大小（MB = 字节 / 1024^2）；NumPy 暴力无索引结构，
   报告原始向量矩阵占用 `vector_matrix_mb = n*d*4 / 1024^2`。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .cleaner import clean_documents
from .embeddings import get_embedder
from .loader import SUPPORTED_SUFFIXES, load_documents
from .splitter import Chunk, split_documents
from .vectorstore import _l2_normalize

ANN_POOL_CHUNK_SIZE = 300
ANN_POOL_CHUNK_OVERLAP = 60
ANN_NLIST = 64
ANN_NPROBE_GRID = (1, 4, 8, 16, 32)
ANN_TOP_K = 10
ANN_QUERY_TOTAL = 200
ANN_QUERY_FROM_DEV = 60
ANN_SEED = 20261224


def default_ann_dir() -> Path:
    return config.DATA_DIR / "ann_bench"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _source_files_digest(docs_dir: Path, upload_dir: Path) -> str:
    items = []
    for role, d in (("documents", docs_dir), ("uploads", upload_dir)):
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
                items.append((f"{role}/{p.name}", _sha256_file(p)))
    return _sha256_json(items)


def build_ann_chunks(docs_dir: Path | None = None, upload_dir: Path | None = None) -> list[Chunk]:
    docs_p = Path(docs_dir) if docs_dir else config.DOCS_DIR
    up_p = Path(upload_dir) if upload_dir else config.UPLOAD_DIR
    docs = []
    for d in (docs_p, up_p):
        docs.extend(load_documents(d))
    cleaned = clean_documents(docs)
    chunks = split_documents(
        cleaned,
        chunk_size=ANN_POOL_CHUNK_SIZE,
        chunk_overlap=ANN_POOL_CHUNK_OVERLAP,
    )
    for c in chunks:
        c.origin = f"{ANN_POOL_CHUNK_SIZE}/{ANN_POOL_CHUNK_OVERLAP}"
    return chunks


def sample_ann_queries(
    n_total: int = ANN_QUERY_TOTAL,
    n_from_dev: int = ANN_QUERY_FROM_DEV,
    seed: int = ANN_SEED,
    docs_dir: Path | None = None,
    upload_dir: Path | None = None,
    questions_path: Path | None = None,
) -> list[dict]:
    """固定种子采样 200 条真实查询：dev 问题文本 n_from_dev 条 + 文档原句 (n_total-n_from_dev) 条（不用任何标签）。"""
    q_path = Path(questions_path) if questions_path else (config.DATA_DIR / "eval" / "questions.jsonl")
    dev_questions = []
    for line in q_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "dev" and str(row.get("question", "")).strip():
            dev_questions.append({"id": row.get("id", ""), "question": row["question"].strip()})
    if len(dev_questions) < n_from_dev:
        raise ValueError(f"dev 问题数不足 {n_from_dev} 条")

    docs_p = Path(docs_dir) if docs_dir else config.DOCS_DIR
    up_p = Path(upload_dir) if upload_dir else config.UPLOAD_DIR
    docs = []
    for d in (docs_p, up_p):
        docs.extend(load_documents(d))
    cleaned = clean_documents(docs)
    sentences_set: set[str] = set()
    for doc in cleaned:
        for s in re.split(r"[。！？!?]\s*|\n+", doc.text):
            s_clean = re.sub(r"\s+", " ", s).strip(" \t,，;；:")
            if 18 <= len(s_clean) <= 90:
                sentences_set.add(s_clean)
    sentences = sorted(sentences_set)

    rng = random.Random(seed)
    picked_dev = rng.sample(dev_questions, n_from_dev)
    picked_sent = rng.sample(sentences, n_total - n_from_dev)

    out: list[dict] = []
    for item in picked_dev:
        out.append({
            "qid": f"aq-{len(out) + 1:03d}",
            "origin": "dev_question",
            "ref": item["id"],
            "text": item["question"],
        })
    for s in picked_sent:
        out.append({
            "qid": f"aq-{len(out) + 1:03d}",
            "origin": "doc_sentence",
            "ref": "",
            "text": s,
        })
    # 再整体打散一次顺序，避免前 60 全是问题、后 140 全是句子的顺序效应
    rng.shuffle(out)
    for i, q in enumerate(out):
        q["qid"] = f"aq-{i + 1:03d}"
    return out


def build_or_load_ann_pool(
    ann_dir: Path | None = None,
    embedder=None,
    force_rebuild: bool = False,
    docs_dir: Path | None = None,
    upload_dir: Path | None = None,
) -> dict:
    """构建（或命中缓存加载）ANN 压测池向量与元数据，返回统计与矩阵。"""
    t_start = time.perf_counter()
    ad = Path(ann_dir) if ann_dir else default_ann_dir()
    docs_p = Path(docs_dir) if docs_dir else config.DOCS_DIR
    up_p = Path(upload_dir) if upload_dir else config.UPLOAD_DIR
    ad.mkdir(parents=True, exist_ok=True)

    manifest_path = ad / "pool_manifest.json"
    vec_path = ad / "vectors.npy"
    meta_path = ad / "chunks.json"

    corpus_digest = _source_files_digest(docs_p, up_p)
    fp = {
        "embedding_kind": config.EMBEDDING_KIND,
        "embedding_model": getattr(config, "EMBEDDING_LOCAL_MODEL", config.EMBEDDING_MODEL),
        "chunk_size": ANN_POOL_CHUNK_SIZE,
        "chunk_overlap": ANN_POOL_CHUNK_OVERLAP,
        "dedup": False,
        "corpus_digest": corpus_digest,
    }

    cache_hit = False
    build_stats: dict[str, Any] = {}
    if not force_rebuild and manifest_path.exists() and vec_path.exists() and meta_path.exists():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                man.get("fingerprint") == fp
                and man.get("vectors_sha256") == _sha256_file(vec_path)
                and man.get("chunks_json_sha256") == _sha256_file(meta_path)
            ):
                cache_hit = True
        except Exception:  # noqa: BLE001
            cache_hit = False

    if cache_hit:
        vectors = np.load(str(vec_path))
        chunks_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        build_stats = {
            "cache_hit": True,
            "total_s": round(time.perf_counter() - t_start, 4),
            "n_chunks": len(chunks_meta),
        }
    else:
        t_c0 = time.perf_counter()
        chunks = build_ann_chunks(docs_p, up_p)
        chunk_texts = [c.text for c in chunks]
        chunks_meta = [
            {"id": i, "text": c.text, "source": c.source, "page": c.page, "chunk_index": c.chunk_index}
            for i, c in enumerate(chunks)
        ]
        split_s = time.perf_counter() - t_c0

        t_m0 = time.perf_counter()
        if embedder is None:
            embedder = get_embedder()
        model_load_s = time.perf_counter() - t_m0

        t_e0 = time.perf_counter()
        vectors = _l2_normalize(embedder.embed(chunk_texts).astype(np.float32))
        embed_s = time.perf_counter() - t_e0

        _atomic_npy(vec_path, vectors)
        _atomic_json(meta_path, chunks_meta)
        man = {
            "fingerprint": fp,
            "n_chunks": len(chunks_meta),
            "dim": int(vectors.shape[1]),
            "vectors_sha256": _sha256_file(vec_path),
            "chunks_json_sha256": _sha256_file(meta_path),
            "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _atomic_json(manifest_path, man)
        build_stats = {
            "cache_hit": False,
            "split_s": round(split_s, 4),
            "model_load_s": round(model_load_s, 4),
            "embed_s": round(embed_s, 4),
            "total_s": round(time.perf_counter() - t_start, 4),
            "n_chunks": len(chunks_meta),
        }

    if vectors.shape[0] != len(chunks_meta):
        raise RuntimeError("ANN 压测池向量行数与元数据块数不一致，请用 --rebuild-pool 重建压测池")
    return {
        "ann_dir": str(ad),
        "vectors": vectors,
        "chunks": chunks_meta,
        "n_chunks": len(chunks_meta),
        "dim": int(vectors.shape[1]),
        "build": build_stats,
    }


def get_or_build_query_vectors(
    pool_info: dict,
    embedder=None,
    ann_dir: Path | None = None,
    queries: list[dict] | None = None,
) -> tuple[list[dict], np.ndarray]:
    ad = Path(ann_dir) if ann_dir else default_ann_dir()
    if queries is None:
        queries = sample_ann_queries()
    q_texts = [q["text"] for q in queries]
    q_texts_sha = _sha256_json(q_texts)
    q_meta_path = ad / "queries.json"
    q_vec_path = ad / "query_vectors.npy"

    if q_meta_path.exists() and q_vec_path.exists():
        try:
            saved_q = json.loads(q_meta_path.read_text(encoding="utf-8"))
            if saved_q.get("query_texts_sha256") == q_texts_sha and saved_q.get("n_queries") == len(queries):
                qv = np.load(str(q_vec_path))
                if qv.shape == (len(queries), pool_info["dim"]):
                    return queries, qv
        except Exception:  # noqa: BLE001
            pass

    if embedder is None:
        embedder = get_embedder()
    qv = _l2_normalize(embedder.embed(q_texts).astype(np.float32))
    _atomic_json(q_meta_path, {"query_texts_sha256": q_texts_sha, "n_queries": len(queries), "queries": queries})
    _atomic_npy(q_vec_path, qv)
    return queries, qv


def numpy_brute_search_one(q_vec_norm: np.ndarray, pool_vecs: np.ndarray, k: int = ANN_TOP_K) -> list[int]:
    """与生产 `VectorStore.search` 稠密分支一致的 NumPy 内积精确 Top-K（稳定排序保证并列可复现）。"""
    sims = pool_vecs @ q_vec_norm
    return [int(i) for i in np.argsort(-sims, kind="stable")[:k]]


def recall_at_k_mean(retrieved: list[list[int]], ground_truth: list[list[int]], k: int = ANN_TOP_K) -> float:
    """Recall@K = 平均 |TopK(m) ∩ TopK(brute)| / K（分母固定为 K）。"""
    if len(retrieved) != len(ground_truth) or not retrieved:
        raise ValueError("retrieved 与 ground_truth 长度必须相等且非空")
    scores = []
    for got, gt in zip(retrieved, ground_truth):
        scores.append(len(set(got[:k]) & set(gt[:k])) / float(k))
    return float(np.mean(scores))


def save_faiss_index(index, path: Path) -> int:
    """原子写入 FAISS 索引文件并返回文件字节数。"""
    import faiss

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    faiss.write_index(index, str(tmp))
    os.replace(tmp, path)
    return path.stat().st_size


def load_faiss_index(
    path: Path,
    expected_ntotal: int | None = None,
    expected_dim: int | None = None,
):
    """显式校验 FAISS 索引存在性、可读性、向量数与维度；异常时给出明确重建指引，绝不静默返回空。"""
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "未安装可选依赖 faiss-cpu，无法加载 FAISS 索引：请先运行 "
            ".venv\\Scripts\\python.exe -m pip install -r requirements-optional.txt"
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"FAISS 索引文件不存在（{p}）。请重新运行 .venv\\Scripts\\python.exe scripts\\bench_ann.py 重建索引。"
        )
    try:
        index = faiss.read_index(str(p))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"FAISS 索引文件损坏无法解析（{p}）：{exc}。请重新运行 scripts/bench_ann.py 重建索引。"
        ) from exc
    if expected_ntotal is not None and index.ntotal != expected_ntotal:
        raise RuntimeError(
            f"FAISS 索引向量数异常（读到 {index.ntotal}，预期 {expected_ntotal}，可能写入中断），"
            "请重新运行 scripts/bench_ann.py 重建索引。"
        )
    if expected_dim is not None and index.d != expected_dim:
        raise RuntimeError(
            f"FAISS 索引维度异常（读到 {index.d}，预期 {expected_dim}），请重新运行 scripts/bench_ann.py 重建索引。"
        )
    return index


def build_faiss_index(vectors: np.ndarray, kind: str, nlist: int = ANN_NLIST, nprobe: int = 1):
    """构建 FAISS `IndexFlatIP` 或 `IndexIVFFlat` 索引并返回 (index, stats)。向量须已 L2 归一化。"""
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "未安装可选依赖 faiss-cpu：请运行 .venv\\Scripts\\python.exe -m pip install -r requirements-optional.txt"
        ) from exc

    mat = np.ascontiguousarray(vectors, dtype=np.float32)
    n, d = mat.shape
    t_all0 = time.perf_counter()

    if kind == "flat_ip":
        idx = faiss.IndexFlatIP(d)
        t_a0 = time.perf_counter()
        idx.add(mat)
        add_s = time.perf_counter() - t_a0
        train_s = 0.0
    elif kind == "ivfflat":
        if n < nlist:
            raise ValueError(f"向量数 {n} 小于 nlist {nlist}，无法训练聚类中心")
        quantizer = faiss.IndexFlatIP(d)
        idx = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        t_tr0 = time.perf_counter()
        idx.train(mat)
        train_s = time.perf_counter() - t_tr0
        t_a0 = time.perf_counter()
        idx.add(mat)
        add_s = time.perf_counter() - t_a0
        idx.nprobe = int(nprobe)
    else:
        raise ValueError(f"未知 FAISS 索引类型：{kind}")

    build_s = time.perf_counter() - t_all0
    return idx, {
        "kind": kind,
        "nlist": int(nlist) if kind == "ivfflat" else None,
        "nprobe": int(nprobe) if kind == "ivfflat" else None,
        "train_s": round(train_s, 4),
        "add_s": round(add_s, 4),
        "build_s": round(build_s, 4),
    }


def benchmark_method(
    name: str,
    search_fn,
    query_texts: list[str],
    q_vectors: np.ndarray,
    gt_top10: list[list[int]],
    embedder=None,
    pool_vectors: np.ndarray | None = None,
    k: int = ANN_TOP_K,
    warmup: int = 5,
) -> dict:
    """对单个检索方法测 Recall@10 与 search-only / 含查询嵌入端到端两种 P50/P95 延迟（ms）。

    `search_fn(q_vec_norm) -> list[int]` 接收已归一化查询向量并返回 Top-K 行号列表。
    """
    n_q = len(query_texts)
    # 1) search-only：查询向量预先算好，仅测索引检索本身
    for i in range(min(warmup, n_q)):
        search_fn(q_vectors[i])
    search_ms = []
    got_search = []
    for i in range(n_q):
        t0 = time.perf_counter()
        ids = search_fn(q_vectors[i])
        search_ms.append((time.perf_counter() - t0) * 1000.0)
        got_search.append(ids)

    # 2) e2e_with_query_embed：现场嵌入原始文本 + 检索（模型热态）
    if embedder is not None:
        for i in range(min(warmup, n_q)):
            v = _l2_normalize(embedder.embed_query(query_texts[i]).astype(np.float32).reshape(1, -1))[0]
            search_fn(v)
        e2e_ms = []
        for i in range(n_q):
            t0 = time.perf_counter()
            v = _l2_normalize(embedder.embed_query(query_texts[i]).astype(np.float32).reshape(1, -1))[0]
            search_fn(v)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        e2e_p50 = float(np.percentile(e2e_ms, 50))
        e2e_p95 = float(np.percentile(e2e_ms, 95))
        e2e_mean = float(np.mean(e2e_ms))
    else:
        e2e_p50 = e2e_p95 = e2e_mean = None

    per_q_recall = [
        len(set(got[:k]) & set(gt[:k])) / float(k) for got, gt in zip(got_search, gt_top10)
    ]
    res = {
        "method": name,
        "n_queries": n_q,
        "k": k,
        "recall_at_10_vs_numpy_brute": round(float(np.mean(per_q_recall)), 6),
        "per_query_recall_at_10": [round(r, 4) for r in per_q_recall],
        "search_only_p50_ms": round(float(np.percentile(search_ms, 50)), 4),
        "search_only_p95_ms": round(float(np.percentile(search_ms, 95)), 4),
        "search_only_mean_ms": round(float(np.mean(search_ms)), 4),
        "e2e_with_query_embed_p50_ms": round(e2e_p50, 4) if e2e_p50 is not None else None,
        "e2e_with_query_embed_p95_ms": round(e2e_p95, 4) if e2e_p95 is not None else None,
        "e2e_with_query_embed_mean_ms": round(e2e_mean, 4) if e2e_mean is not None else None,
    }
    if pool_vectors is not None:
        res["vector_matrix_mb"] = round(pool_vectors.nbytes / (1024 ** 2), 3)
    return res
