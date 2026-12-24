# -*- coding: utf-8 -*-
"""真实 DeepSeek Function Calling Agent 端到端 Benchmark（对应 docs/plans/p1.md §4.2）。

================================ 指标与规则定义（运行前固定写死，不因结果修改） ================================
1. 运行方式：
   - 使用 `Agent` 真实调用 DeepSeek 原生 Function Calling（默认模型 `config.LLM_MODEL`，在 deepseek 模式下为
     `deepseek-chat`，非推理模型，`temperature=0.2` 为 `Agent` 代码固定默认，`max_steps=4` 为 `Agent.run_turn` 默认）。
   - **每道题新建独立 `Agent()` 实例**（题与题之间绝不共享 `history`）；题内 `turns` 列表有 2 条用户消息时，
     在同一个 `Agent` 实例上依次调用 `run_turn` 实现多轮追问，共享有界 `history`（上限 10 条）。
   - 单题运行抛异常（如 HTTP 超时/500）不中断整个评测：捕获后记 `runtime_error`、该轮 `answer=""`、`trace=[]`，
     按失败计入指标，绝不静默丢弃失败题。
2. 工具选择准确率（Tool Selection Accuracy）——按每题 `tool_mode` 规则对该题**最后一轮**实际调用工具名称集合
   `A = {t["tool"] for t in final_trace}` 与 `E = set(task["expected_tools"])` 判定：
   - `exact_set`（单工具检索 `single_search`、纯计算 `pure_calc`、纯时间查询 `time_query`）：`A == E`（集合精确相等，
     同一工具多次调用不额外扣分，但不允许多调其它工具）；
   - `subset`（多步组合 `multi_step`）：`E.issubset(A)`（期望工具集合是实际工具集合的子集即可，允许为找参数多次检索、
     分步多次计算；其中包含 5 道单轮「检索→计算」题，E={search_knowledge_base, calculator}，以及 3 道两轮追问的最终轮
     只要求 E={calculator}——因为前一轮已经把数值查进共享 history，最后一轮必须调 calculator，允许再检索复核）；
   - `ood_allowed`（库外不可答 `ood_unanswerable`）：`A.issubset(E)`（本题 E={search_knowledge_base}，即允许先调
     `search_knowledge_base` 查一下发现没资料再拒答，也允许不调工具直接说明不知道，但不允许调 `calculator` 或
     `current_time` 来搪塞库外知识问题）。
   汇总报告全量平均 `tool_selection_accuracy`（含 OOD）与仅非 OOD 子集 `tool_selection_accuracy_non_ood`。
3. 拒答判定：直接复用项目既有 `src.metrics.refusal_detected`（回答开头前 50 字符是否含既定拒答标记：未找到 / 未在知识库 /
   无法回答 / 没有相关内容 / 资料中没有 / 未检索到 / 没有找到），保持跨阶段口径一致；同时记录 `refused_anywhere`（全文含标记）
   作为辅助诊断字段，主指标只用 `refused`（即 `refusal_detected`），不做事后放宽。
4. 参数/数值正确率（Numeric Accuracy，仅统计 `expected_numeric` 非空的适用题）：
   - 前置条件：`final_trace` 中至少有一次 `calculator` 工具执行成功（`ok == True`，即 AST 表达式合法未抛错）；
   - 数值提取：从最终回答字符串中用正则提取所有数值字面量（支持负号与小数、忽略千分位逗号），取**最后一个数值**
     （对应模型通常先写过程、最后写最终结果的表达习惯）；
   - 判定：`abs(提取的最后数值 - expected_numeric) <= numeric_tol`（`numeric_tol` 固定 `1e-2`），且满足前置条件。
   同时报告 `calculator_execution_success_rate`（适用题中至少成功调用一次 calculator 的比例）。
5. 关键词命中（用于 `single_search` 与 `time_query` 的答案正确性判据）：
   - `single_search`：要求非拒答且 `expected_keywords` 中每一个关键词都（大小写不敏感地）出现在最终回答中；
     每题 `expected_keywords` 均直接取自知识库对应真实 chunk 原文的核心事实字符串。
   - `time_query`：运行前把期望关键词设为当前年份字符串 `str(datetime.datetime.now().year)`（如 `"2026"`），
     要求非拒答且最终回答包含该年份（`current_time` 工具返回 `YYYY-MM-DD HH:MM:SS`）。
6. 多步任务完成率（Task Success Rate，期望行为全部满足的任务占比）：
   - `ood_unanswerable`：`task_success = tool_ok AND refused`（该用的工具规则满足 + 最终明确拒答，不编造答案）；
   - 非 OOD：`task_success = tool_ok AND (not refused) AND answer_content_ok`，其中 `answer_content_ok`
     在 `expected_numeric` 非空时取 `numeric_ok`，否则取 `keywords_ok`。
   汇总报告整体 `task_success_rate` 及每个 category 的 `task_success_rate`、失败原因分解。
7. Agent OOD 拒答率（Agent OOD Refusal Rate）：`ood_unanswerable` 类别中 `refused == True` 的题目比例
   （与 OOD 的 `task_success_rate` 并列报告：前者只看是否拒答，后者额外要求工具使用合规）。
8. 平均工具调用步数与 Token 消耗：
   - 工具步数报告 `avg_tool_calls_last_turn`（最后一轮平均工具执行次数）与 `avg_tool_calls_per_task`（含多轮合计）；
   - Token 消耗通过 `OpenAICompatLLM.total_usage` 对每题前后差值统计（`prompt_tokens`/`completion_tokens`/`total_tokens`/
     `requests`/`failed_requests`），报告全任务总和与每题均值（若 API 返回 usage 则非零，同时记录 `usage_reported` 布尔）。
9. 任务入库纪律与诚实报告：
   - 首次真实 DeepSeek 评测前，只做一次**本地离线检索 gold 事实可检索性核对**（确认题目对应的事实确实在 Top-4 检索块中，
     防止出题时 ground truth 写错或选到库里没有的假知识），核对发生在看到任何 LLM 答案之前；
   - 一旦运行真实 DeepSeek benchmark，全部结果**原样记录**，不因分数不达标删题、改关键词容差或挑题重跑；
     若后续修复代码 bug，必须同时保留修复前基线与修复后运行并明确标注原因。
================================================================================================

用法（推荐通过 `--env-file` 显式指定本地未入库 `.env` 路径，脚本只读取 Key 到进程内存、不写回仓库）：
    .venv\\Scripts\\python.exe scripts\\eval_agent.py --env-file "D:\\SSSS\\paper-agent\\.env" `
        --tasks data\\eval\\agent_tasks.jsonl `
        --out experiments\\agent_eval_p1_4_summary.json `
        --review-out experiments\\agent_eval_p1_4_review.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
_REFUSAL_MARKERS_LOCAL = (
    "未找到",
    "未在知识库",
    "无法回答",
    "没有相关内容",
    "资料中没有",
    "未检索到",
    "没有找到",
)


def refusal_detected_local(answer: str) -> bool:
    """与 src.metrics.refusal_detected 完全一致的本地实现（开头 50 字符检查），便于纯函数离线单测。"""
    head = (answer or "").strip()[:50]
    return any(m in head for m in _REFUSAL_MARKERS_LOCAL)


def extract_last_number(answer: str) -> float | None:
    """从回答中提取最后一个数值字面量（去除千分位逗号），无数字返回 None。"""
    if not answer:
        return None
    matches = _NUM_RE.findall(answer.replace("，", ","))
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def tool_selection_ok(mode: str, actual_tools: list[str], expected_tools: list[str]) -> bool:
    a = set(actual_tools)
    e = set(expected_tools)
    if mode == "exact_set":
        return a == e
    if mode == "subset":
        return e.issubset(a)
    if mode == "ood_allowed":
        return a.issubset(e)
    raise ValueError(f"未知 tool_mode：{mode}")


def score_task(
    task: dict,
    final_answer: str,
    final_trace: list[dict],
    current_year: int | None = None,
) -> dict:
    """按固定规则计算单题各项布尔指标（纯函数，不调用模型）。"""
    category = task["category"]
    actual_seq = [str(t.get("tool", "")) for t in final_trace]
    expected_tools = list(task.get("expected_tools", []))
    tool_ok = tool_selection_ok(task["tool_mode"], actual_seq, expected_tools)

    ans = final_answer or ""
    refused = refusal_detected_local(ans)
    refused_anywhere = any(m in ans for m in _REFUSAL_MARKERS_LOCAL)

    expected_numeric = task.get("expected_numeric")
    numeric_applicable = expected_numeric is not None
    tol = float(task.get("numeric_tol", 1e-2))
    calc_ok_calls = sum(1 for t in final_trace if t.get("tool") == "calculator" and bool(t.get("ok")))
    last_num = extract_last_number(ans)
    if numeric_applicable:
        calc_exec_ok = calc_ok_calls >= 1
        numeric_ok = bool(calc_exec_ok and last_num is not None and abs(last_num - float(expected_numeric)) <= tol)
        keywords_ok = None
        content_ok = numeric_ok
    else:
        calc_exec_ok = None
        numeric_ok = None
        if category == "time_query":
            yr = int(current_year) if current_year is not None else datetime.datetime.now().year
            kws = [str(yr)]
        else:
            kws = [str(k) for k in task.get("expected_keywords", [])]
        keywords_ok = bool(kws) and all(k.lower() in ans.lower() for k in kws)
        content_ok = keywords_ok

    if category == "ood_unanswerable":
        task_success = bool(tool_ok and refused)
        content_ok_final = refused
    else:
        task_success = bool(tool_ok and (not refused) and content_ok)
        content_ok_final = bool(content_ok and not refused)

    return {
        "id": task["id"],
        "category": category,
        "tool_mode": task["tool_mode"],
        "actual_tool_seq": actual_seq,
        "expected_tools": expected_tools,
        "tool_ok": bool(tool_ok),
        "refused": bool(refused),
        "refused_anywhere": bool(refused_anywhere),
        "numeric_applicable": numeric_applicable,
        "calc_exec_ok": calc_exec_ok,
        "expected_numeric": expected_numeric,
        "extracted_last_number": last_num,
        "numeric_ok": numeric_ok,
        "keywords_ok": keywords_ok,
        "content_ok": bool(content_ok_final),
        "task_success": task_success,
    }


def load_tasks(path: Path) -> list[dict]:
    tasks = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            obj = json.loads(line)
            if "id" not in obj or "category" not in obj or "turns" not in obj:
                raise ValueError(f"第 {i} 行缺少必要字段 id/category/turns")
            obj.setdefault("numeric_tol", 1e-2)
            tasks.append(obj)
    if len(tasks) < 30:
        raise ValueError(f"任务数 {len(tasks)} 少于预注册要求的 >=30 题")
    return tasks


def prepare_deepseek_env(env_file: str | None) -> dict:
    """把 API Key 读入进程环境变量（绝不打印），返回非敏感的运行元信息。"""
    file_vals: dict[str, str] = {}
    if env_file and Path(env_file).exists():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                file_vals[k.strip()] = v.strip().strip('"').strip("'")

    for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"):
        if not os.environ.get(k) and file_vals.get(k):
            os.environ[k] = file_vals[k]
    os.environ["MODE"] = "deepseek"
    os.environ.setdefault("EMBEDDING_PROVIDER", "local")
    os.environ["NO_PROXY"] = "api.deepseek.com"

    from src import config

    if not config.LLM_ENABLED or not config.LLM_API_KEY:
        raise RuntimeError("未找到 DEEPSEEK_API_KEY，无法运行真实 DeepSeek Function Calling benchmark")
    return {
        "llm_model": config.LLM_MODEL,
        "llm_base_url": config.LLM_BASE_URL,
        "relevance_threshold": config.RELEVANCE_THRESHOLD,
        "retrieval_strategy": config.RETRIEVAL_STRATEGY,
        "rerank_enabled": config.RERANK_ENABLED,
    }


def run_benchmark(
    tasks_path: Path,
    out_path: Path,
    review_path: Path,
    env_file: str | None = None,
    sleep_between: float = 0.2,
    max_steps: int = 4,
    run_tag: str = "primary",
) -> dict:
    meta = prepare_deepseek_env(env_file)

    from src.agent import Agent

    tasks = load_tasks(tasks_path)
    cur_year = datetime.datetime.now().year

    all_scores: list[dict] = []
    review_rows: list[dict] = []

    tok_keys = ("prompt_tokens", "completion_tokens", "total_tokens", "requests", "failed_requests")

    t_bench0 = time.perf_counter()
    for idx, task in enumerate(tasks, start=1):
        agent = Agent()
        tok_before = {k: int(getattr(getattr(agent, "llm", None), "total_usage", {}).get(k, 0)) for k in tok_keys}
        per_turn = []
        runtime_errors: list[str] = []

        t_task0 = time.perf_counter()
        for turn_idx, user_q in enumerate(task["turns"], start=1):
            t_turn0 = time.perf_counter()
            try:
                ans, trace = agent.run_turn(user_q, max_steps=max_steps)
            except Exception as exc:  # noqa: BLE001
                ans, trace = "", []
                err = f"{type(exc).__name__}: {str(exc)[:300]}"
                runtime_errors.append(f"turn {turn_idx}: {err}")
            turn_s = time.perf_counter() - t_turn0
            per_turn.append({
                "turn_index": turn_idx,
                "user": user_q,
                "answer": ans,
                "trace": trace,
                "latency_s": round(turn_s, 3),
            })
            if turn_idx < len(task["turns"]) and sleep_between > 0:
                time.sleep(min(sleep_between, 0.5))

        task_wall_s = time.perf_counter() - t_task0
        final_turn = per_turn[-1]
        final_ans = final_turn["answer"]
        final_trace = final_turn["trace"]

        sc = score_task(task, final_ans, final_trace, current_year=cur_year)
        sc["wall_s"] = round(task_wall_s, 3)
        sc["history_len_after"] = len(agent.history)
        sc["runtime_errors"] = runtime_errors
        tok_after = {k: int(getattr(getattr(agent, "llm", None), "total_usage", {}).get(k, 0)) for k in tok_keys}
        task_tokens = {k: tok_after[k] - tok_before[k] for k in tok_keys}
        sc["tokens"] = task_tokens
        sc["n_tool_calls_last_turn"] = len(final_trace)
        sc["n_tool_calls_all_turns"] = sum(len(t["trace"]) for t in per_turn)

        all_scores.append(sc)
        review_rows.append({
            "task_id": task["id"],
            "category": task["category"],
            "notes": task.get("notes", ""),
            "turns": per_turn,
            "final_answer": final_ans,
            "final_trace": final_trace,
            "scores": sc,
        })

        # 每题落盘一次 review JSONL（原子重写全量列表，避免中途异常丢失已完成题审计数据）
        review_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_rev = review_path.with_name(review_path.name + ".tmp")
        with open(tmp_rev, "w", encoding="utf-8", newline="\n") as f:
            for row in review_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_rev, review_path)

        status_mark = "PASS" if sc["task_success"] else "FAIL"
        print(
            f"[{idx:02d}/{len(tasks)}] {task['id']} ({task['category']}) {status_mark} "
            f"tools={sc['actual_tool_seq']} refused={sc['refused']} "
            f"num={sc['extracted_last_number']}/{sc['expected_numeric']} "
            f"time={task_wall_s:.2f}s tokens={task_tokens['total_tokens']}",
            flush=True,
        )
        if sleep_between > 0:
            time.sleep(sleep_between)

    total_wall_s = time.perf_counter() - t_bench0

    # 汇总
    n = len(all_scores)
    cats = sorted({s["category"] for s in all_scores})
    by_cat = {}
    for c in cats:
        sub = [s for s in all_scores if s["category"] == c]
        by_cat[c] = {
            "n": len(sub),
            "tool_ok_n": sum(1 for s in sub if s["tool_ok"]),
            "tool_selection_accuracy": round(sum(1 for s in sub if s["tool_ok"]) / len(sub), 4),
            "task_success_n": sum(1 for s in sub if s["task_success"]),
            "task_success_rate": round(sum(1 for s in sub if s["task_success"]) / len(sub), 4),
        }

    non_ood = [s for s in all_scores if s["category"] != "ood_unanswerable"]
    ood = [s for s in all_scores if s["category"] == "ood_unanswerable"]
    num_app = [s for s in all_scores if s["numeric_applicable"]]
    calc_calls_total = sum(1 for r in review_rows for t in r["final_trace"] if t.get("tool") == "calculator")
    calc_calls_ok = sum(1 for r in review_rows for t in r["final_trace"] if t.get("tool") == "calculator" and t.get("ok"))

    tok_total = {k: sum(int(s["tokens"][k]) for s in all_scores) for k in tok_keys}
    usage_reported = tok_total["total_tokens"] > 0

    latencies = sorted(s["wall_s"] for s in all_scores)
    failed = [s for s in all_scores if not s["task_success"]]

    summary = {
        "benchmark": "P1-4 Agent End-to-End Function Calling Benchmark",
        "run_tag": run_tag,
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": meta,
        "task_file": str(Path(tasks_path).name),
        "task_file_sha256": __import__("hashlib").sha256(Path(tasks_path).read_bytes()).hexdigest(),
        "n_tasks": n,
        "category_counts": {c: by_cat[c]["n"] for c in cats},
        "metrics": {
            "tool_selection_accuracy": round(sum(1 for s in all_scores if s["tool_ok"]) / n, 4),
            "tool_selection_accuracy_non_ood": round(sum(1 for s in non_ood if s["tool_ok"]) / len(non_ood), 4) if non_ood else None,
            "task_success_rate": round(sum(1 for s in all_scores if s["task_success"]) / n, 4),
            "task_success_rate_by_category": by_cat,
            "numeric_applicable_n": len(num_app),
            "numeric_accuracy": round(sum(1 for s in num_app if s["numeric_ok"]) / len(num_app), 4) if num_app else None,
            "calculator_execution_success_rate_on_numeric_tasks": (
                round(sum(1 for s in num_app if s["calc_exec_ok"]) / len(num_app), 4) if num_app else None
            ),
            "calculator_calls_total": calc_calls_total,
            "calculator_calls_ok": calc_calls_ok,
            "agent_ood_refusal_rate": round(sum(1 for s in ood if s["refused"]) / len(ood), 4) if ood else None,
            "ood_task_success_rate": round(sum(1 for s in ood if s["task_success"]) / len(ood), 4) if ood else None,
            "ood_refusal_anywhere_rate_diagnostic": round(sum(1 for s in ood if s["refused_anywhere"]) / len(ood), 4) if ood else None,
            "avg_tool_calls_last_turn": round(sum(s["n_tool_calls_last_turn"] for s in all_scores) / n, 4),
            "avg_tool_calls_per_task": round(sum(s["n_tool_calls_all_turns"] for s in all_scores) / n, 4),
            "tokens_total": tok_total,
            "tokens_avg_per_task": {k: round(v / n, 2) for k, v in tok_total.items()},
            "usage_reported": usage_reported,
            "wall_s_total": round(total_wall_s, 2),
            "task_wall_s_mean": round(statistics.mean(latencies), 3),
            "task_wall_s_p50": round(statistics.median(latencies), 3),
            "task_wall_s_p95": round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 3),
            "history_bound_max_observed": max(s["history_len_after"] for s in all_scores),
        },
        "failure_diagnostics": [
            {
                "id": s["id"],
                "category": s["category"],
                "tool_mode": s["tool_mode"],
                "actual_tool_seq": s["actual_tool_seq"],
                "expected_tools": s["expected_tools"],
                "tool_ok": s["tool_ok"],
                "refused": s["refused"],
                "numeric_ok": s["numeric_ok"],
                "extracted_last_number": s["extracted_last_number"],
                "expected_numeric": s["expected_numeric"],
                "keywords_ok": s["keywords_ok"],
                "runtime_errors": s["runtime_errors"],
                "answer_excerpt": next(
                    (r["final_answer"][:240] for r in review_rows if r["task_id"] == s["id"]), ""
                ),
            }
            for s in failed
        ],
        "max_steps_per_turn": max_steps,
        "metric_definitions": __doc__,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    tmp_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_out, out_path)
    print(f"\n评测完成：写入 {out_path} 与逐题审计 {review_path}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实 DeepSeek Function Calling Agent 端到端评测")
    parser.add_argument("--tasks", default="data/eval/agent_tasks.jsonl")
    parser.add_argument("--env-file", default=None, help="本地未入库 .env 路径（读取 DEEPSEEK_API_KEY 到内存，不写入仓库）")
    parser.add_argument("--out", default="experiments/agent_eval_p1_4_summary.json")
    parser.add_argument("--review-out", default="experiments/agent_eval_p1_4_review.jsonl")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--run-tag", default="primary", help="写入 summary JSON 的 run_tag 标识（如 pass2_token_audit）")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    summary = run_benchmark(
        Path(args.tasks),
        Path(args.out),
        Path(args.review_out),
        env_file=args.env_file,
        sleep_between=args.sleep,
        max_steps=args.max_steps,
        run_tag=args.run_tag,
    )
    m = summary["metrics"]
    print("\n==== Agent E2E 核心指标 ====")
    for k in (
        "tool_selection_accuracy", "tool_selection_accuracy_non_ood", "task_success_rate",
        "numeric_accuracy", "calculator_execution_success_rate_on_numeric_tasks",
        "agent_ood_refusal_rate", "avg_tool_calls_last_turn", "usage_reported",
    ):
        print(f"{k}: {m[k]}")
    print("tokens_total:", m["tokens_total"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
