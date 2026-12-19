# -*- coding: utf-8 -*-
"""生成评测脚本：对评测集计算回答的关键词覆盖率（离线代理指标）。

用法：
    python scripts/eval_rag.py

说明：无 API Key 时使用“离线回显”回答；配置 DeepSeek Key 后即可评测真实生成质量。
LLM-as-judge 评分留作后续扩展（当前以关键词覆盖率作为轻量、可复现的离线指标）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.metrics import keyword_coverage  # noqa: E402
from src.rag import query  # noqa: E402

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"


def load_questions() -> list[dict]:
    questions = []
    for line in EVAL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def evaluate() -> dict:
    rows = []
    for q in load_questions():
        answer, hits = query(q["question"])
        rows.append(
            {
                "question": q["question"],
                "coverage": keyword_coverage(answer, q["keywords"]),
                "sources": [h["chunk"]["source"] for h in hits],
            }
        )

    n = len(rows) or 1
    summary = {
        "mode": config.MODE,
        "llm_enabled": config.LLM_ENABLED,
        "keyword_coverage": sum(r["coverage"] for r in rows) / n,
        "details": rows,
    }

    print(f"生成模式：{config.MODE}（LLM={'启用' if config.LLM_ENABLED else '离线回显'}）")
    print(f"关键词覆盖率均值 = {summary['keyword_coverage']:.3f}")
    for r in rows:
        print(f"  [{r['coverage']:.2f}] {r['question']} -> {r['sources']}")

    out_dir = config.BASE_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"rag_{config.MODE}_{stamp}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    return summary


if __name__ == "__main__":
    evaluate()
