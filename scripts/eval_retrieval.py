# -*- coding: utf-8 -*-
"""检索评测脚本：计算 Hit@K / Recall@K / MRR 与延迟 P50/P95（支持可选 Cross-Encoder Reranker A/B）。

用法：
    python scripts/eval_retrieval.py [--k 4] [--split dev|test|all] [--strategy dense|hybrid]
                                     [--rerank | --no-rerank] [--out 路径]

说明：
- 检索指标只统计 in-domain 题目（out_of_domain 题期望来源为空，不计入检索指标）。
- 固定索引与冻结 questions.jsonl 下，--strategy / --rerank 可在同一进程内做 A/B，无需改环境变量重启。
- 延迟为完整 `VectorStore.search` 墙钟耗时：开启 Rerank 时包含 Cross-Encoder 全部候选推理耗时，不只报模型前向时间；
  循环前的 warmup 同时预热 embedding 与 reranker（若开启），首次模型下载/初始化不计入稳态分位数。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.metrics import hit_rate_at_k, mrr, recall_at_k  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"


def load_questions(split: str = "all") -> list[dict]:
    questions = []
    for line in EVAL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        q = json.loads(line)
        if split == "all" or q.get("split", "dev") == split:
            questions.append(q)
    return questions


def evaluate(
    k: int = 4,
    split: str = "all",
    strategy: str | None = None,
    out: str | Path | None = None,
    rerank: bool | None = None,
) -> dict:
    strategy_used = (strategy or config.RETRIEVAL_STRATEGY).strip().lower()
    if strategy_used not in ("dense", "hybrid"):
        raise ValueError(f"不支持的检索策略：{strategy_used}")
    rerank_used = config.RERANK_ENABLED if rerank is None else bool(rerank)

    prev_strategy = config.RETRIEVAL_STRATEGY
    config.RETRIEVAL_STRATEGY = strategy_used

    try:
        store = VectorStore(
            config.INDEX_DIR / "vectors.npy", config.INDEX_DIR / "chunks.json"
        )
        if not store.load():
            print("[ERROR] 本地索引不存在，请先运行 scripts/build_index.py")
            sys.exit(1)

        questions = load_questions(split)
        # 预热（模型首次加载/ONNX 图初始化与 Reranker 模型下载不计入稳态延迟分布）
        if questions:
            if rerank is None:
                store.search(questions[0]["question"], k=k)
            else:
                store.search(questions[0]["question"], k=k, use_rerank=rerank)

        rows = []
        latencies = []
        for q_idx, q in enumerate(questions, 1):
            start = time.perf_counter()
            if rerank is None:
                hits = store.search(q["question"], k=k)
            else:
                hits = store.search(q["question"], k=k, use_rerank=rerank)
            latencies.append(time.perf_counter() - start)
            if rerank_used and (q_idx % 10 == 0 or q_idx == len(questions)):
                print(f"  ... rerank progress {q_idx}/{len(questions)} (last {latencies[-1]*1000:.0f} ms)", flush=True)
            sources = [h["chunk"]["source"] for h in hits]
            expected = q["expected_sources"]
            rows.append(
                {
                    "id": q.get("id"),
                    "question": q["question"],
                    "type": q.get("type", "single_hop"),
                    "sources": sources,
                    "hit@k": hit_rate_at_k(sources, expected, k),
                    "recall@k": recall_at_k(sources, expected, k),
                    "mrr": mrr(sources, expected),
                }
            )
    finally:
        config.RETRIEVAL_STRATEGY = prev_strategy

    in_domain = [r for r in rows if r["type"] != "out_of_domain"]
    n = len(in_domain) or 1
    summary = {
        "strategy": strategy_used,
        "strategy_label": f"{strategy_used}+rerank" if rerank_used else strategy_used,
        "rerank_enabled": rerank_used,
        "rerank_model": config.RERANK_MODEL if rerank_used else None,
        "rerank_batch_size": config.RERANK_BATCH_SIZE if rerank_used else None,
        "rerank_threads": config.RERANK_THREADS if rerank_used else None,
        "rerank_order": "rerank_then_mmr" if (rerank_used and config.MMR_ENABLED) else (
            "rerank_only_no_mmr" if rerank_used else None
        ),
        "k": k,
        "split": split,
        "n_questions": len(rows),
        "n_in_domain": len(in_domain),
        "n_ood": len(rows) - len(in_domain),
        "hit@k": sum(r["hit@k"] for r in in_domain) / n,
        "recall@k": sum(r["recall@k"] for r in in_domain) / n,
        "mrr": sum(r["mrr"] for r in in_domain) / n,
        "latency_p50_ms": float(np.percentile(latencies, 50) * 1000) if latencies else 0.0,
        "latency_p95_ms": float(np.percentile(latencies, 95) * 1000) if latencies else 0.0,
        "config_snapshot": {
            "MMR_ENABLED": config.MMR_ENABLED,
            "MMR_LAMBDA": config.MMR_LAMBDA,
            "CANDIDATE_POOL": config.CANDIDATE_POOL,
            "SIM_THRESHOLD": config.SIM_THRESHOLD,
            "EMBEDDING_LOCAL_MODEL": config.EMBEDDING_LOCAL_MODEL,
            "RERANK_MODEL": config.RERANK_MODEL,
            "RERANK_BATCH_SIZE": config.RERANK_BATCH_SIZE,
            "RERANK_THREADS": config.RERANK_THREADS,
        },
        "details": rows,
    }

    print(f"检索策略：{summary['strategy_label']}   Top-K={k}   split={split}")
    print(f"题目数：{len(rows)}（in-domain {len(in_domain)}）")
    print(f"Hit@{k}     = {summary['hit@k']:.3f}")
    print(f"Recall@{k}  = {summary['recall@k']:.3f}")
    print(f"MRR         = {summary['mrr']:.3f}")
    print(f"延迟 P50/P95 = {summary['latency_p50_ms']:.1f} / {summary['latency_p95_ms']:.1f} ms")

    if out is not None:
        out_path = Path(out)
    else:
        out_dir = config.BASE_DIR / "experiments"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        label = f"{strategy_used}{'_rerank' if rerank_used else ''}"
        out_path = out_dir / f"retrieval_{label}_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--strategy", choices=["dense", "hybrid"], default=None, help="覆盖默认检索策略（用于固定索引 A/B）")
    rerank_group = parser.add_mutually_exclusive_group()
    rerank_group.add_argument("--rerank", dest="rerank", action="store_true", help="显式开启 Cross-Encoder Reranker")
    rerank_group.add_argument("--no-rerank", dest="rerank", action="store_false", help="显式关闭 Cross-Encoder Reranker")
    parser.set_defaults(rerank=None)
    parser.add_argument("--out", type=str, default=None, help="显式指定汇总 JSON 输出路径")
    args = parser.parse_args()
    evaluate(args.k, args.split, args.strategy, args.out, args.rerank)
