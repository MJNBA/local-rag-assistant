# -*- coding: utf-8 -*-
"""生成评测脚本：引用校验与定位 + 拒答检测 + 可切换口径的 LLM-as-Judge。

用法：
    python scripts/eval_rag.py [--split dev|test|all] [--max-judge 20]
        [--judge-mode claim|legacy] [--rerank | --no-rerank] [--citations | --no-citations]
        [--out summary.json] [--review-out review.jsonl] [--csv-out audit.csv]

judge 口径说明：
- `--judge-mode claim`（默认，P1-2 修复后）：
  * relevance 只看「问题 + 回答」（不给参考资料），1–5 分；
  * faithfulness 只看「参考资料 + 模型回答」（不传入问题，消除问题前提与上下文混合泄漏），
    由 judge 输出 `supported_claims` / `unsupported_claims` 列表，代码按未支撑主张比例换算为 1–5 分；
  * 额外汇报 `mean_unsupported_claim_ratio_with_claims`（只在有事实主张样本上统计未支撑主张比例，
    防止通过多拒答把空主张样本全部记成满分来刷高忠实度）。
- `--judge-mode legacy`（旧口径，仅用于对照复现）：单次把「问题 + 参考资料 + 回答」一起交给 judge。
- 引用定位与 faithfulness 核查相互独立：每条记录同时输出引用合法性校验、引用片段映射与 claim 核查列表。
- 逐题实时写入 review JSONL，并输出 UTF-8 BOM CSV 人工抽检表（含留空人工判定模板行；维护者抽样审阅样例行可通过
  `evaluate(..., review_examples=...)` 或独立脚本追加，所有人工填写行明确标注来源，不伪造第三方盲标）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.judge import judge_answer, write_human_audit_csv  # noqa: E402
from src.metrics import keyword_coverage, refusal_detected  # noqa: E402
from src.rag import query_detail  # noqa: E402

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"

# 保留旧常量名，供外部脚本或历史对照引用（与 src.judge.LEGACY_JUDGE_PROMPT 一致）
from src.judge import LEGACY_JUDGE_PROMPT as JUDGE_PROMPT  # noqa: E402, F401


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
    """兼容历史脚本调用的旧口径入口：返回 (relevance, faithfulness)。"""
    res = judge_answer(llm, question, context, answer, mode="legacy")
    return res.get("relevance"), res.get("faithfulness")


def _with_retry(fn, retries: int = 3, backoff_s: float = 3.0):
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # 网络 5xx / 超时等瞬时错误重试，持久错误重试后如实抛出
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(backoff_s * (attempt + 1))
    raise last_exc


def evaluate(
    split: str = "all",
    max_judge: int = 20,
    out: str | Path | None = None,
    review_out: str | Path | None = None,
    rerank: bool | None = None,
    use_citations: bool | None = None,
    judge_mode: str = "claim",
    csv_out: str | Path | None = None,
    review_examples: list[dict] | None = None,
) -> dict:
    if judge_mode not in ("claim", "legacy"):
        raise ValueError(f"不支持的 judge_mode：{judge_mode}")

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
    csv_path = Path(csv_out) if csv_out is not None else out_path.with_name(out_path.stem + "_human_audit.csv")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.parent.mkdir(parents=True, exist_ok=True)

    rerank_effective = config.RERANK_ENABLED if rerank is None else bool(rerank)
    citations_effective = config.CITATION_ENABLED if use_citations is None else bool(use_citations)

    rows = []
    judged_count = 0
    with review_path.open("w", encoding="utf-8", newline="\n") as review_fp:
        for idx, q in enumerate(questions, 1):
            t0 = time.perf_counter()
            detail = _with_retry(
                lambda: query_detail(
                    q["question"],
                    use_citations=citations_effective,
                    use_rerank=rerank_effective,
                )
            )
            gen_s = time.perf_counter() - t0
            answer = detail["answer"]
            hits = detail["hits"]
            context = detail["context"]
            check = detail["citation_check"]

            row = {
                "id": q.get("id"),
                "question": q["question"],
                "type": q.get("type", "single_hop"),
                "expected_sources": q.get("expected_sources", []),
                "sources": [h["chunk"]["source"] for h in hits],
                "hit_chunk_indices": [h["chunk"].get("chunk_index") for h in hits],
                "keyword_coverage": keyword_coverage(answer, q.get("keywords", [])),
                "refused": refusal_detected(answer),
                "retrieval_empty": len(hits) == 0,
                "gen_latency_s": round(gen_s, 2),
                "answer": answer,
                "citation_enabled": citations_effective,
                "cited_ids": check["cited_ids"],
                "valid_citation_ids": check["valid_ids"],
                "invalid_citation_ids": check["invalid_ids"],
                "citation_valid": check["is_valid"],
                "has_citation": check["has_citation"],
                "cited_sources": detail["cited_sources"],
            }
            if llm and q.get("type") != "out_of_domain" and judged_count < max_judge:
                judge_ctx = context if context else "（本次检索未返回任何参考资料）"
                try:
                    jr = _with_retry(
                        lambda: judge_answer(
                            llm, q["question"], judge_ctx, answer, mode=judge_mode
                        )
                    )
                except Exception as exc:
                    print(f"  [WARN] judge 失败 id={row['id']}: {type(exc).__name__}", flush=True)
                    jr = {}
                row["relevance"] = jr.get("relevance")
                row["faithfulness"] = jr.get("faithfulness")
                if judge_mode == "claim":
                    row["supported_claims"] = jr.get("supported_claims", [])
                    row["unsupported_claims"] = jr.get("unsupported_claims", [])
                    row["unsupported_claim_ratio"] = jr.get("unsupported_claim_ratio")
                    row["no_factual_claims"] = jr.get("no_factual_claims", False)
                judged_count += 1
            rows.append(row)
            # 逐题落盘，防止长跑中途失败丢失已生成记录
            review_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            review_fp.flush()
            extra = (
                f" rel={row.get('relevance')} faith={row.get('faithfulness')}"
                f" cite={','.join(map(str, row['cited_ids'])) or '-'} ok={int(row['citation_valid'])}"
                if "relevance" in row
                else ""
            )
            print(
                f"[{idx}/{len(questions)}] [cov={row['keyword_coverage']:.2f} refuse={int(row['refused'])} "
                f"empty={int(row['retrieval_empty'])} {gen_s:.1f}s{extra}] {row['question'][:24]}",
                flush=True,
            )

    in_domain = [r for r in rows if r["type"] != "out_of_domain"]
    ood = [r for r in rows if r["type"] == "out_of_domain"]
    nonrefusal_in = [r for r in in_domain if not r["refused"]]
    n_in = len(in_domain) or 1
    n_ood = len(ood) or 1
    n_nr = len(nonrefusal_in) or 1

    summary = {
        "mode": config.MODE,
        "llm_enabled": config.LLM_ENABLED,
        "llm_model": config.LLM_MODEL if config.LLM_ENABLED else None,
        "embedding_model": config.EMBEDDING_LOCAL_MODEL,
        "retrieval_strategy": config.RETRIEVAL_STRATEGY,
        "rerank_enabled": rerank_effective,
        "rerank_model": config.RERANK_MODEL if rerank_effective else None,
        "citation_enabled": citations_effective,
        "relevance_threshold": config.RELEVANCE_THRESHOLD,
        "judge_mode": judge_mode if llm else None,
        "judge_leakage_status": (
            "fixed_claim_level_no_context_leakage（faithfulness 仅输入参考资料+模型回答，按未支撑主张比例计算；relevance 仅输入问题+回答，不含参考资料；引用定位独立）"
            if (llm and judge_mode == "claim")
            else (
                "pre_fix_with_context_leakage（旧口径把问题+参考资料+回答一起交给 judge，faithfulness 偏乐观）"
                if llm
                else "judge_disabled_no_api_key"
            )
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
        "in_domain_citation_valid_rate": sum(1 for r in in_domain if r["citation_valid"]) / n_in if in_domain else 0.0,
        "in_domain_nonrefusal_citation_valid_rate": sum(1 for r in nonrefusal_in if r["citation_valid"]) / n_nr if nonrefusal_in else 0.0,
        "in_domain_nonrefusal_citation_presence_rate": sum(1 for r in nonrefusal_in if r["has_citation"]) / n_nr if nonrefusal_in else 0.0,
        "ood_citation_presence_rate": sum(1 for r in ood if r["has_citation"]) / n_ood if ood else 0.0,
    }

    judged = [r for r in in_domain if r.get("relevance") is not None or r.get("faithfulness") is not None]
    rel_judged = [r for r in in_domain if r.get("relevance") is not None]
    faith_judged = [r for r in in_domain if r.get("faithfulness") is not None]
    if llm and faith_judged:
        summary["n_judged"] = len(faith_judged)
        if rel_judged:
            summary["llm_judge_relevance"] = sum(r["relevance"] for r in rel_judged) / len(rel_judged)
        summary["llm_judge_faithfulness"] = sum(r["faithfulness"] for r in faith_judged) / len(faith_judged)
        if judge_mode == "claim":
            with_claims = [r for r in faith_judged if not r.get("no_factual_claims") and r.get("unsupported_claim_ratio") is not None]
            summary["no_factual_claims_count"] = len(faith_judged) - len(with_claims)
            summary["no_factual_claims_rate"] = (len(faith_judged) - len(with_claims)) / len(faith_judged)
            summary["mean_unsupported_claim_ratio_with_claims"] = (
                sum(r["unsupported_claim_ratio"] for r in with_claims) / len(with_claims)
                if with_claims
                else 0.0
            )
            summary["mean_faithfulness_on_claim_bearing_samples"] = (
                sum(r["faithfulness"] for r in with_claims) / len(with_claims)
                if with_claims
                else 0.0
            )
            # 防止“纯拒答零主张记 5 分”掩盖误拒：同时报告 rel>=4 且未被拒答检测判为拒答的有效回答占比
            summary["effective_answer_rate_rel_ge4_and_not_refused"] = sum(
                1 for r in in_domain if (r.get("relevance") or 0) >= 4 and not r["refused"]
            ) / n_in if in_domain else 0.0
    # 纯拒答（无引用标注）vs 半拒答（带引用但开头声明未找到直接说明）拆分（不改 refusal_detected 公式）
    summary["in_domain_pure_refusal_no_citation_rate"] = sum(
        1 for r in in_domain if r["refused"] and not r["has_citation"]
    ) / n_in if in_domain else 0.0
    summary["in_domain_partial_refusal_with_citation_rate"] = sum(
        1 for r in in_domain if r["refused"] and r["has_citation"]
    ) / n_in if in_domain else 0.0

    # 写出人工抽检 CSV（模板行人工判定留空 + 可选的真实人工审阅填写样例行）
    write_human_audit_csv(rows, csv_path, review_examples=review_examples)
    summary["audit_csv_filename"] = csv_path.name

    print(f"生成模式：{config.MODE}（LLM={'启用' if config.LLM_ENABLED else '离线回显'}）  split={split}")
    print(f"judge 口径：{judge_mode if llm else '未启用（无 API Key）'}   Rerank={'开' if rerank_effective else '关'}   引用={'开' if citations_effective else '关'}")
    print(f"关键词覆盖率均值 = {summary['keyword_coverage']:.3f}")
    print(f"拒答率（OOD）   = {summary['refusal_rate']:.3f}")
    print(f"库内非拒答回答引用标注率 = {summary['in_domain_nonrefusal_citation_presence_rate']:.3f}，无越界引用率 = {summary['in_domain_nonrefusal_citation_valid_rate']:.3f}")
    if llm and faith_judged:
        print(f"LLM-Judge relevance   = {summary.get('llm_judge_relevance', 0):.3f}/5（n={len(rel_judged)}）")
        print(f"LLM-Judge faithfulness= {summary['llm_judge_faithfulness']:.3f}/5（n={summary['n_judged']}）")
        if judge_mode == "claim":
            print(f"有事实主张样本的平均未支撑主张比例 = {summary['mean_unsupported_claim_ratio_with_claims']:.3f}（无事实主张样本数 = {summary['no_factual_claims_count']}）")

    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n汇总已保存：{out_path}")
    print(f"人工抽检 JSONL 已保存：{review_path}")
    print(f"人工抽检 CSV 已保存：{csv_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--max-judge", type=int, default=20)
    parser.add_argument("--judge-mode", choices=["claim", "legacy"], default="claim", help="claim=去泄漏 claim 级新口径（默认）；legacy=P1-1 旧口径对照")
    rerank_group = parser.add_mutually_exclusive_group()
    rerank_group.add_argument("--rerank", dest="rerank", action="store_true", help="开启 Reranker")
    rerank_group.add_argument("--no-rerank", dest="rerank", action="store_false", help="关闭 Reranker")
    parser.set_defaults(rerank=None)
    cite_group = parser.add_mutually_exclusive_group()
    cite_group.add_argument("--citations", dest="citations", action="store_true", help="开启引用标注 Prompt 与校验")
    cite_group.add_argument("--no-citations", dest="citations", action="store_false", help="关闭引用标注（恢复旧 Prompt）")
    parser.set_defaults(citations=None)
    parser.add_argument("--out", type=str, default=None, help="汇总 JSON 输出路径")
    parser.add_argument("--review-out", type=str, default=None, help="逐题抽检 JSONL 输出路径（默认与 --out 同目录派生）")
    parser.add_argument("--csv-out", type=str, default=None, help="人工抽检 CSV 输出路径（默认与 --out 同目录派生）")
    args = parser.parse_args()
    evaluate(
        args.split,
        args.max_judge,
        args.out,
        args.review_out,
        rerank=args.rerank,
        use_citations=args.citations,
        judge_mode=args.judge_mode,
        csv_out=args.csv_out,
    )
