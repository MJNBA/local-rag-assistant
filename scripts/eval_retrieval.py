# -*- coding: utf-8 -*-
"""检索评测脚本：对评测集计算 Hit@K / Recall@K / MRR。

用法：
    python scripts/eval_retrieval.py [--k 4]

结果保存到 experiments/retrieval_<strategy>_<时间戳>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.metrics import hit_rate_at_k, mrr, recall_at_k  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"


def load_questions() -> list[dict]:
    questions = []
    for line in EVAL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def evaluate(k: int = 4) -> dict:
    store = VectorStore(
        config.INDEX_DIR / "vectors.npy", config.INDEX_DIR / "chunks.json"
    )
    if not store.load():
        print("[ERROR] 本地索引不存在，请先运行 scripts/build_index.py")
        sys.exit(1)

    rows = []
    for q in load_questions():
        hits = store.search(q["question"], k=k)
        sources = [h["chunk"]["source"] for h in hits]
        expected = q["expected_sources"]
        rows.append(
            {
                "question": q["question"],
                "sources": sources,
                "hit@k": hit_rate_at_k(sources, expected, k),
                "recall@k": recall_at_k(sources, expected, k),
                "mrr": mrr(sources, expected),
            }
        )

    n = len(rows) or 1
    summary = {
        "strategy": config.RETRIEVAL_STRATEGY,
        "k": k,
        "hit@k": sum(r["hit@k"] for r in rows) / n,
        "recall@k": sum(r["recall@k"] for r in rows) / n,
        "mrr": sum(r["mrr"] for r in rows) / n,
        "details": rows,
    }

    print(f"检索策略：{config.RETRIEVAL_STRATEGY}   Top-K={k}")
    print(f"Hit@{k}   = {summary['hit@k']:.3f}")
    print(f"Recall@{k} = {summary['recall@k']:.3f}")
    print(f"MRR       = {summary['mrr']:.3f}")
    for r in rows:
        print(f"  [{r['hit@k']:.0f}] {r['question']} -> {r['sources']}")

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
    args = parser.parse_args()
    evaluate(args.k)
