# -*- coding: utf-8 -*-
"""生成评测脚本：关键词覆盖率 + 拒答检测 + 可选 LLM-as-Judge。

用法：
    python scripts/eval_rag.py [--split dev|test|all] [--max-judge 20]

指标：
- keyword_coverage：关键词覆盖率（离线轻量代理，离线回显会虚高，仅作参考）
- refusal_rate：知识库外题目的拒答率
- llm_judge：配置 LLM Key 后，用 LLM-as-Judge 对 in-domain 题打 relevance / faithfulness（1-5 分）
- 输出 experiments/manual_review_<时间戳>.jsonl 供人工抽检
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.metrics import keyword_coverage, refusal_detected  # noqa: E402
from src.rag import query  # noqa: E402

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"

JUDGE_PROMPT = (
    "你是 RAG 系统评估专家。请只依据【参考资料】判断【回答】质量，严格输出 JSON："
    '{"relevance": 1到5的整数, "faithfulness": 1到5的整数}。'
    "relevance 表示回答是否直接回应问题；faithfulness 表示回答是否被参考资料支撑、有无编造。"
    "只输出 JSON，不要输出其它内容。"
)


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


def _judge_answer(llm, question: str, context: str, answer: str):
    user = f"问题：{question}\n\n参考资料：\n{context}\n\n回答：\n{answer}"
    raw = llm.chat([{"role": "user", "content": JUDGE_PROMPT + "\n\n" + user}])
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None, None
    try:
        data = json.loads(match.group())
        return int(data.get("relevance", 0)), int(data.get("faithfulness", 0))
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, None


def evaluate(split: str = "all", max_judge: int = 20) -> dict:
    questions = load_questions(split)
    llm = None
    if config.LLM_ENABLED:
        from src.llm import get_llm  # noqa: E402
        llm = get_llm()

    rows = []
    judged_count = 0
    for q in questions:
        answer, hits = query(q["question"])
        context = "\n\n".join(
            f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
        )
        row = {
            "question": q["question"],
            "type": q.get("type", "single_hop"),
            "sources": [h["chunk"]["source"] for h in hits],
            "keyword_coverage": keyword_coverage(answer, q.get("keywords", [])),
            "refused": refusal_detected(answer),
            "answer": answer,
        }
        if llm and q.get("type") != "out_of_domain" and judged_count < max_judge:
            rel, faith = _judge_answer(llm, q["question"], context, answer)
            row["relevance"] = rel
            row["faithfulness"] = faith
            judged_count += 1
        rows.append(row)

    in_domain = [r for r in rows if r["type"] != "out_of_domain"]
    ood = [r for r in rows if r["type"] == "out_of_domain"]
    n_in = len(in_domain) or 1
    n_ood = len(ood) or 1

    summary = {
        "mode": config.MODE,
        "llm_enabled": config.LLM_ENABLED,
        "split": split,
        "n_questions": len(rows),
        "keyword_coverage": sum(r["keyword_coverage"] for r in in_domain) / n_in,
        "refusal_rate": sum(1 for r in ood if r["refused"]) / n_ood,
    }
    if llm:
        judged = [r for r in in_domain if r.get("relevance") is not None]
        if judged:
            summary["llm_judge_relevance"] = sum(r["relevance"] for r in judged) / len(judged)
            summary["llm_judge_faithfulness"] = sum(r["faithfulness"] for r in judged) / len(judged)
            summary["n_judged"] = len(judged)

    print(f"生成模式：{config.MODE}（LLM={'启用' if config.LLM_ENABLED else '离线回显'}）  split={split}")
    print(f"关键词覆盖率均值 = {summary['keyword_coverage']:.3f}")
    print(f"拒答率（OOD）   = {summary['refusal_rate']:.3f}")
    if llm and judged:
        print(f"LLM-Judge relevance   = {summary['llm_judge_relevance']:.2f}/5（n={summary['n_judged']}）")
        print(f"LLM-Judge faithfulness= {summary['llm_judge_faithfulness']:.2f}/5（n={summary['n_judged']}）")
    for r in rows:
        extra = f" rel={r.get('relevance')} faith={r.get('faithfulness')}" if r.get("relevance") is not None else ""
        print(f"  [cov={r['keyword_coverage']:.2f} refuse={int(r['refused'])}{extra}] {r['question'][:24]}")

    out_dir = config.BASE_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"rag_{config.MODE}_{stamp}.json"
    review_path = out_dir / f"manual_review_{stamp}.jsonl"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    review_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"\n汇总已保存：{out_path}")
    print(f"人工抽检清单已保存：{review_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--max-judge", type=int, default=20)
    args = parser.parse_args()
    evaluate(args.split, args.max_judge)
