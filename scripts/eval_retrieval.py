# -*- coding: utf-8 -*-
"""检索评测脚本：计算 Hit@K / Recall@K / MRR 与延迟 P50/P95。

用法：
    python scripts/eval_retrieval.py [--k 4] [--split dev|test|all]

说明：
- 检索指标只统计 in-domain 题目（out_of_domain 题期望来源为空，不计入检索指标）。
- 结果保存到 experiments/retrieval_<strategy>_<时间戳>.json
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


def evaluate(k: int = 4, split: str = "all") -> dict:
    store = VectorStore(
        config.INDEX_DIR / "vectors.npy", config.INDEX_DIR / "chunks.json"
    )
    if not store.load():
        print("[ERROR] 本地索引不存在，请先运行 scripts/build_index.py")
        sys.exit(1)

    questions = load_questions(split)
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
                "question": q["question"],
                "type": q.get("type", "single_hop"),
                "sources": sources,
                "hit@k": hit_rate_at_k(sources, expected, k),
                "recall@k": recall_at_k(sources, expected, k),
                "mrr": mrr(sources, expected),
            }
        )

    in_domain = [r for r in rows if r["type"] != "out_of_domain"]
    n = len(in_domain) or 1
    summary = {
        "strategy": config.RETRIEVAL_STRATEGY,
        "k": k,
        "split": split,
        "n_questions": len(rows),
        "n_in_domain": len(in_domain),
        "hit@k": sum(r["hit@k"] for r in in_domain) / n,
        "recall@k": sum(r["recall@k"] for r in in_domain) / n,
        "mrr": sum(r["mrr"] for r in in_domain) / n,
        "latency_p50_ms": float(np.percentile(latencies, 50) * 1000),
        "latency_p95_ms": float(np.percentile(latencies, 95) * 1000),
        "details": rows,
    }

    print(f"检索策略：{config.RETRIEVAL_STRATEGY}   Top-K={k}   split={split}")
    print(f"题目数：{len(rows)}（in-domain {len(in_domain)}）")
    print(f"Hit@{k}     = {summary['hit@k']:.3f}")
    print(f"Recall@{k}  = {summary['recall@k']:.3f}")
    print(f"MRR         = {summary['mrr']:.3f}")
    print(f"延迟 P50/P95 = {summary['latency_p50_ms']:.1f} / {summary['latency_p95_ms']:.1f} ms")
    for r in rows:
        print(f"  [{r['hit@k']:.0f}] {r['question'][:24]} -> {r['sources']}")

    out_dir = config.BASE_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"retrieval_{config.RETRIEVAL_STRATEGY}_{stamp}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    args = parser.parse_args()
    evaluate(args.k, args.split)
