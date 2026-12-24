# -*- coding: utf-8 -*-
"""生成评测脚本：关键词覆盖率 + 拒答检测 + 可选 LLM-as-Judge。

用法：
    python scripts/eval_rag.py [--split dev|test|all] [--max-judge 20] [--out summary.json] [--review-out review.jsonl]

指标：
- keyword_coverage：关键词覆盖率（离线轻量代理，离线回显会虚高，仅作参考）
- refusal_rate：知识库外题目的拒答率
- llm_judge：配置 LLM Key 后，用 LLM-as-Judge 对 in-domain 题打 relevance / faithfulness（1-5 分）
  注意：P1-2 之前 judge 输入同时包含问题+参考资料+回答（存在上下文泄漏导致 faithfulness 偏乐观），
  本脚本在 P1-1 保留旧口径用于前测对照，并在输出中显式标记 `judge_leakage_status`。
- 逐题写入人工抽检清单（--review-out 或默认 experiments/manual_review_<时间戳>.jsonl），中途异常可查看已完成部分。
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


def _with_retry(fn, retries: int = 3, backoff_s: float = 3.0):
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # 网络 5xx / 超时等瞬时错误重试，非 200 持久错误重试后如实抛出
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(backoff_s * (attempt + 1))
    raise last_exc


def evaluate(
    split: str = "all",
    max_judge: int = 20,
    out: str | Path | None = None,
    review_out: str | Path | None = None,
) -> dict:
    questions = load_questions(split)
    llm = None
    if config.LLM_ENABLED:
        from src.llm import get_llm  # noqa: E402
        llm = get_llm()

    if out is not None:
        out_path = Path(out)
    else:
        out_dir = config.BASE_DIR / "experiments"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_path = out_dir / f"rag_{config.MODE}_{stamp}.json"
    if review_out is not None:
        review_path = Path(review_out)
    else:
        review_path = out_path.with_name(out_path.stem + "_manual_review.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    judged_count = 0
    with review_path.open("w", encoding="utf-8", newline="\n") as review_fp:
        for idx, q in enumerate(questions, 1):
            t0 = time.perf_counter()
            answer, hits = _with_retry(lambda: query(q["question"]))
            gen_s = time.perf_counter() - t0
            context = "\n\n".join(
                f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
            )
            row = {
                "id": q.get("id"),
                "question": q["question"],
                "type": q.get("type", "single_hop"),
                "expected_sources": q.get("expected_sources", []),
                "sources": [h["chunk"]["source"] for h in hits],
                "keyword_coverage": keyword_coverage(answer, q.get("keywords", [])),
                "refused": refusal_detected(answer),
                "retrieval_empty": len(hits) == 0,
                "gen_latency_s": round(gen_s, 2),
                "answer": answer,
            }
            if llm and q.get("type") != "out_of_domain" and judged_count < max_judge:
                try:
                    rel, faith = _with_retry(lambda: _judge_answer(llm, q["question"], context, answer))
                except Exception as exc:
                    print(f"  [WARN] judge 失败 id={row['id']}: {type(exc).__name__}")
                    rel, faith = None, None
                row["relevance"] = rel
                row["faithfulness"] = faith
                judged_count += 1
            rows.append(row)
            # 逐题落盘，防止长跑中途失败丢失已生成记录
            review_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            review_fp.flush()
            extra = f" rel={row.get('relevance')} faith={row.get('faithfulness')}" if row.get("relevance") is not None else ""
            print(
                f"[{idx}/{len(questions)}] [cov={row['keyword_coverage']:.2f} refuse={int(row['refused'])} "
                f"empty={int(row['retrieval_empty'])} {gen_s:.1f}s{extra}] {row['question'][:26]}",
                flush=True,
            )

    in_domain = [r for r in rows if r["type"] != "out_of_domain"]
    ood = [r for r in rows if r["type"] == "out_of_domain"]
    n_in = len(in_domain) or 1
    n_ood = len(ood) or 1

    judged = [r for r in in_domain if r.get("relevance") is not None]
    summary = {
        "mode": config.MODE,
        "llm_enabled": config.LLM_ENABLED,
        "llm_model": config.LLM_MODEL if config.LLM_ENABLED else None,
        "embedding_model": config.EMBEDDING_LOCAL_MODEL,
        "retrieval_strategy": config.RETRIEVAL_STRATEGY,
        "relevance_threshold": config.RELEVANCE_THRESHOLD,
        "judge_leakage_status": (
            "pre_fix_with_context_leakage（旧口径把问题+参考资料+回答一起交给 judge，faithfulness 偏乐观，留待 P1-2 修复）"
        ),
        "split": split,
        "n_questions": len(rows),
        "n_in_domain": len(in_domain),
        "n_ood": len(ood),
        "keyword_coverage": sum(r["keyword_coverage"] for r in in_domain) / n_in if in_domain else 0.0,
        "refusal_rate": sum(1 for r in ood if r["refused"]) / n_ood if ood else 0.0,
        "ood_retrieval_empty_rate": sum(1 for r in ood if r.get("retrieval_empty")) / n_ood if ood else 0.0,
        "in_domain_false_refusal_rate": sum(1 for r in in_domain if r["refused"]) / n_in if in_domain else 0.0,
        "mean_gen_latency_s": sum(r["gen_latency_s"] for r in rows) / len(rows) if rows else 0.0,
    }
    if llm:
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

    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n汇总已保存：{out_path}")
    print(f"人工抽检清单已保存：{review_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--max-judge", type=int, default=20)
    parser.add_argument("--out", type=str, default=None, help="汇总 JSON 输出路径")
    parser.add_argument("--review-out", type=str, default=None, help="逐题抽检 JSONL 输出路径（默认与 --out 同目录派生）")
    args = parser.parse_args()
    evaluate(args.split, args.max_judge, args.out, args.review_out)
