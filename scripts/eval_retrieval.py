# -*- coding: utf-8 -*-
"""检索评测脚本：计算 Hit@K / Recall@K / MRR 与延迟 P50/P95。

用法：
    python scripts/eval_retrieval.py [--k 4] [--split dev|test|all] [--strategy dense|hybrid] [--out 路径]

说明：
- 检索指标只统计 in-domain 题目（out_of_domain 题期望来源为空，不计入检索指标）。
- 固定索引与冻结 questions.jsonl 下，--strategy 可在同一进程内做 dense/hybrid A/B，无需改环境变量重启。
- 默认结果保存到 experiments/retrieval_<strategy>_<时间戳>.json；指定 --out 时写入指定路径。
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


def evaluate(k: int = 4, split: str = "all", strategy: str | None = None, out: str | Path | None = None) -> dict:
    strategy_used = (strategy or config.RETRIEVAL_STRATEGY).strip().lower()
    if strategy_used not in ("dense", "hybrid"):
        raise ValueError(f"不支持的检索策略：{strategy_used}")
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
        # 预热（模型首次加载/ONNX 图初始化不计入稳态延迟分布）
        if questions:
            store.search(questions[0]["question"], k=k)

        rows = []
        latencies = []
        for q in questions:
            start = time.perf_counter()
            hits = store.search(q["question"], k=k)
            latencies.append(time.perf_counter() - start)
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
        },
        "details": rows,
    }

    print(f"检索策略：{strategy_used}   Top-K={k}   split={split}")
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
        out_path = out_dir / f"retrieval_{strategy_used}_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--strategy", choices=["dense", "hybrid"], default=None, help="覆盖默认检索策略（用于固定索引 A/B）")
    parser.add_argument("--out", type=str, default=None, help="显式指定汇总 JSON 输出路径")
    args = parser.parse_args()
    evaluate(args.k, args.split, args.strategy, args.out)
