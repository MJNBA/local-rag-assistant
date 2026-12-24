# -*- coding: utf-8 -*-
"""万级真实文本块 ANN（FAISS）vs NumPy 暴力召回-延迟压测脚本。

完整指标定义、压测池构造与延迟口径见 `src/ann.py` 模块 docstring 与 `docs/plans/p1.md` §4.1。

用法：
    # 完整压测（首次会用本地 BGE 嵌入约 1.1 万个真实块建池，约 10 分钟；之后命中缓存）：
    .venv\\Scripts\\python.exe scripts\\bench_ann.py --out experiments/ann_bench_p1_4.json
    # 仅构建压测池（后台预建池用）：
    .venv\\Scripts\\python.exe scripts\\bench_ann.py --pool-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import ann as ann_mod  # noqa: E402


def run_benchmark(
    out_path: Path,
    pool_only: bool = False,
    force_rebuild_pool: bool = False,
    ann_dir: Path | None = None,
    nlist: int = ann_mod.ANN_NLIST,
    nprobes: tuple[int, ...] | list[int] = ann_mod.ANN_NPROBE_GRID,
) -> dict:
    out_path = Path(out_path)
    ad = Path(ann_dir) if ann_dir else ann_mod.default_ann_dir()
    print(f"[{time.strftime('%H:%M:%S')}] 开始准备 ANN 压测池（目标 >=10,000 真实文本块）...", flush=True)
    pool = ann_mod.build_or_load_ann_pool(ann_dir=ad, force_rebuild=force_rebuild_pool)
    print(
        f"[{time.strftime('%H:%M:%S')}] 压测池就绪：n_chunks={pool['n_chunks']}, dim={pool['dim']}, "
        f"cache_hit={pool['build']['cache_hit']}, build={pool['build']}",
        flush=True,
    )

    if pool["n_chunks"] < 10000:
        raise RuntimeError(f"ANN 压测池块数 {pool['n_chunks']} < 10000，不满足预注册 >=10,000 判据")

    if pool_only:
        summary = {
            "pool_only": True,
            "n_chunks": pool["n_chunks"],
            "dim": pool["dim"],
            "build": pool["build"],
        }
        ann_mod._atomic_json(out_path, summary)
        return summary

    # 检查可选依赖 faiss-cpu 是否可用（若不可用如实记录并退出非零，不伪造 FAISS 曲线）
    try:
        import faiss
    except ImportError as exc:
        payload = {
            "faiss_available": False,
            "faiss_import_error": f"{type(exc).__name__}: {exc}",
            "note": "预注册允许安装失败时如实记录原因，本报告不生成任何 FAISS 数值。",
            "pool": {k: pool[k] for k in ("n_chunks", "dim", "build")},
        }
        ann_mod._atomic_json(out_path, payload)
        raise RuntimeError("faiss-cpu 未安装，已如实写入报告并退出（不伪造 FAISS 曲线）") from exc

    pool_vecs = pool["vectors"]
    queries, q_vectors = ann_mod.get_or_build_query_vectors(pool, ann_dir=ad)
    query_texts = [q["text"] for q in queries]
    n_q = len(query_texts)

    # 计算暴力精确 Top-10 ground-truth 邻居（同时记录暴力离线批量/单查询索引准备说明）
    print(f"[{time.strftime('%H:%M:%S')}] 计算 {n_q} 条查询的暴力精确 Top-10 真值邻居...", flush=True)
    gt_top10 = [ann_mod.numpy_brute_search_one(q_vectors[i], pool_vecs, k=ann_mod.ANN_TOP_K) for i in range(n_q)]

    results: list[dict] = []

    # 1) NumPy 暴力基准
    print(f"[{time.strftime('%H:%M:%S')}] 测试方法：numpy_brute ...", flush=True)
    r_brute = ann_mod.benchmark_method(
        "numpy_brute",
        lambda qv: ann_mod.numpy_brute_search_one(qv, pool_vecs, k=ann_mod.ANN_TOP_K),
        query_texts,
        q_vectors,
        gt_top10,
        embedder=ann_mod.get_embedder(),
        pool_vectors=pool_vecs,
    )
    r_brute["build_s"] = 0.0
    r_brute["index_file_mb"] = r_brute["vector_matrix_mb"]
    r_brute["size_note"] = "暴力法直接使用内存 float32 向量矩阵（vectors.npy 文件大小等于矩阵原始字节数），build_s 不计预先算好的池嵌入（池嵌入耗时见 pool.build 单独报告）。"
    # brute 自身即真值，Recall@10 必为 1.0
    results.append(r_brute)
    ann_mod._atomic_json(out_path, {"partial": True, "results": results})

    # 2) FAISS IndexFlatIP 精确基线
    print(f"[{time.strftime('%H:%M:%S')}] 测试方法：faiss_flat_ip ...", flush=True)
    flat_idx, flat_stats = ann_mod.build_faiss_index(pool_vecs, kind="flat_ip")
    flat_file = ad / "faiss_flat_ip.faiss"
    flat_bytes = ann_mod.save_faiss_index(flat_idx, flat_file)
    # 读回校验，确认写盘文件可正常加载且规模一致
    flat_loaded = ann_mod.load_faiss_index(flat_file, expected_ntotal=pool["n_chunks"], expected_dim=pool["dim"])
    r_flat = ann_mod.benchmark_method(
        "faiss_flat_ip",
        lambda qv: [int(x) for x in flat_loaded.search(qv.reshape(1, -1).astype(np.float32), ann_mod.ANN_TOP_K)[1][0]],
        query_texts,
        q_vectors,
        gt_top10,
        embedder=ann_mod.get_embedder(),
    )
    r_flat.update(flat_stats)
    r_flat["index_file_mb"] = round(flat_bytes / (1024 ** 2), 4)
    results.append(r_flat)
    ann_mod._atomic_json(out_path, {"partial": True, "results": results})

    # 3) FAISS IndexIVFFlat 各 nprobe 档位（每个 nprobe 独立建索引以把 train/add 开销完整隔离，另也测共享训练只改 nprobe）
    # 为节省时间并保持公平：每个 nprobe 使用独立 build_faiss_index（FAISS 固定随机种子，nlist 相同训练可复现）
    for np_val in nprobes:
        name = f"faiss_ivfflat_nlist{nlist}_nprobe{np_val}"
        print(f"[{time.strftime('%H:%M:%S')}] 测试方法：{name} ...", flush=True)
        ivf_idx, ivf_stats = ann_mod.build_faiss_index(pool_vecs, kind="ivfflat", nlist=nlist, nprobe=int(np_val))
        ivf_file = ad / f"{name}.faiss"
        ivf_bytes = ann_mod.save_faiss_index(ivf_idx, ivf_file)
        ivf_loaded = ann_mod.load_faiss_index(ivf_file, expected_ntotal=pool["n_chunks"], expected_dim=pool["dim"])
        ivf_loaded.nprobe = int(np_val)
        r_ivf = ann_mod.benchmark_method(
            name,
            lambda qv, _idx=ivf_loaded: [int(x) for x in _idx.search(qv.reshape(1, -1).astype(np.float32), ann_mod.ANN_TOP_K)[1][0]],
            query_texts,
            q_vectors,
            gt_top10,
            embedder=ann_mod.get_embedder(),
        )
        r_ivf.update(ivf_stats)
        r_ivf["index_file_mb"] = round(ivf_bytes / (1024 ** 2), 4)
        results.append(r_ivf)
        ann_mod._atomic_json(out_path, {"partial": True, "results": results})

    # 查询嵌入自身单独计时（供解释 e2e 延迟构成）
    emb = ann_mod.get_embedder()
    qe_ms = []
    for qtext in query_texts[:10]:
        emb.embed_query(qtext)
    for qtext in query_texts:
        t0 = time.perf_counter()
        emb.embed_query(qtext)
        qe_ms.append((time.perf_counter() - t0) * 1000.0)

    report = {
        "partial": False,
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "faiss_available": True,
        "faiss_version": getattr(faiss, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "embedding_kind": ann_mod.config.EMBEDDING_KIND,
        "embedding_model": getattr(ann_mod.config, "EMBEDDING_LOCAL_MODEL", ann_mod.config.EMBEDDING_MODEL),
        "pool": {
            "n_chunks": pool["n_chunks"],
            "dim": pool["dim"],
            "construction": (
                f"对全部真实文档 load->clean 后按 chunk_size={ann_mod.ANN_POOL_CHUNK_SIZE}, "
                f"chunk_overlap={ann_mod.ANN_POOL_CHUNK_OVERLAP} 单一滑窗重切（不去重、不复制凑数），"
                f"共 {pool['n_chunks']} 个真实文本块；独立于业务索引与 dev/test ground truth。"
            ),
            "build": pool["build"],
            "raw_vector_matrix_mb": round(pool_vecs.nbytes / (1024 ** 2), 3),
        },
        "queries": {
            "n_queries": n_q,
            "from_dev_questions_n": sum(1 for q in queries if q["origin"] == "dev_question"),
            "from_doc_sentences_n": sum(1 for q in queries if q["origin"] == "doc_sentence"),
            "seed": ann_mod.ANN_SEED,
            "sampling_note": "仅取 dev 问题文本（不读标签、不碰 test）与清洗后文档中 18~90 字符真实句子，固定种子随机抽样并打散顺序。",
        },
        "methodology": ann_mod.__doc__,
        "query_embed_only_latency_ms": {
            "p50": round(float(np.percentile(qe_ms, 50)), 4),
            "p95": round(float(np.percentile(qe_ms, 95)), 4),
            "mean": round(float(np.mean(qe_ms)), 4),
        },
        "index_ivfflat_params": {"nlist": nlist, "metric": "METRIC_INNER_PRODUCT (L2-normalized => cosine)", "nprobes": list(nprobes)},
        "results": results,
    }
    ann_mod._atomic_json(out_path, report)
    print(f"[{time.strftime('%H:%M:%S')}] ANN 压测全部完成，报告写入 {out_path}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="万级 chunk ANN（FAISS）vs NumPy 暴力召回-延迟压测")
    parser.add_argument("--out", default="experiments/ann_bench_p1_4.json", help="输出 JSON 报告路径")
    parser.add_argument("--pool-only", action="store_true", help="只构建并缓存 ANN 压测池向量后退出")
    parser.add_argument("--rebuild-pool", action="store_true", help="忽略缓存强制重建压测池")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    res = run_benchmark(Path(args.out), pool_only=args.pool_only, force_rebuild_pool=args.rebuild_pool)
    if args.pool_only:
        return 0
    print("\n==== ANN 压测结果简表 ====")
    for r in res["results"]:
        print(
            f"{r['method']:32s} Recall@10={r['recall_at_10_vs_numpy_brute']:.4f} "
            f"search P50/P95={r['search_only_p50_ms']:.3f}/{r['search_only_p95_ms']:.3f}ms "
            f"e2e P50/P95={r['e2e_with_query_embed_p50_ms']:.1f}/{r['e2e_with_query_embed_p95_ms']:.1f}ms "
            f"build={r['build_s']:.2f}s size={r['index_file_mb']:.2f}MB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
