# -*- coding: utf-8 -*-
"""LLM-as-Judge 评估模块：把相关性、忠实度与引用定位解耦，消除旧口径上下文泄漏。

旧口径（P1-1 及之前，legacy）的问题：
- 单次调用把「问题 + 参考资料 + 模型回答」同时交给 judge 打 1–5 分；
- judge 能直接对照参考资料原文给出偏高忠实度，也会把问题中自带的前提混入对回答的支撑判断，
  导致 faithfulness 分数偏乐观（P1-1 前测出现 faithfulness 4.59 > relevance 4.15，尽管存在误拒）。

新口径（claim 模式，P1-2 起默认）：
1. 相关性（relevance）：judge 只看「用户问题 + 模型回答」（不给参考资料），判断是否直接回应问题，打 1–5 分；
2. 忠实度（faithfulness）：`build_faithfulness_messages(context, answer)` 函数签名**不接收 question**，
   只给 judge 看「参考资料 + 模型回答」，要求逐条列出 `supported_claims` 与 `unsupported_claims`；
   分数由代码按未支撑主张比例严格计算：
       support_rate = n_supported / (n_supported + n_unsupported)
       faithfulness = 1.0 + 4.0 * support_rate   （全支撑=5.0，全未支撑=1.0）
   当回答仅为拒答/无事实主张（两个列表均空）时，`no_factual_claims=True` 且默认记 `faithfulness=5.0`，
   但在汇总指标中额外单列「有事实主张样本的未支撑主张比例均值」，防止通过多拒答刷高忠实度；
3. 引用片段定位（`src/citations.py`）与 faithfulness 核查相互独立、分开记录。
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

LEGACY_JUDGE_PROMPT = (
    "你是 RAG 系统评估专家。请只依据【参考资料】判断【回答】质量，严格输出 JSON："
    '{"relevance": 1到5的整数, "faithfulness": 1到5的整数}。'
    "relevance 表示回答是否直接回应问题；faithfulness 表示回答是否被参考资料支撑、有无编造。"
    "只输出 JSON，不要输出其它内容。"
)

RELEVANCE_SYSTEM_PROMPT = (
    "你是 RAG 问答质量评估员，负责评估【回答】是否直接回应了【用户问题】。"
    "只评价回答的针对性与相关性，不需要判断事实出处。"
    "评分标准（1–5 整数）：5=完全直接回应；4=基本回应但有少量偏离或冗余；"
    "3=部分回应或答非所问较明显；2=几乎未回应问题；1=完全跑题或与问题无关。"
    "只输出 JSON：{\"relevance\": 1到5的整数, \"reason\": \"一句话理由\"}，不要输出其它内容。"
)

FAITHFULNESS_SYSTEM_PROMPT = (
    "你是严格的 RAG 事实忠实度核查员。给你【参考资料】与一段【模型回答】，请把回答拆成原子事实主张（claims），"
    "逐条判断该主张能否在【参考资料】中找到明确依据或被严格蕴含（不能依赖模型自身常识或外部知识补全）："
    "1. 能在参考资料中找到依据的主张放入 supported_claims 列表（用简短中文复述该主张）；"
    "2. 在参考资料中找不到依据、与参考资料矛盾、或只是模型自行补充/推测的事实主张，放入 unsupported_claims 列表；"
    "3. 如果模型回答只是明确说明“资料中未找到相关内容/无法作答”之类的拒答声明，且没有夹带具体事实陈述，"
    "   那么 supported_claims 与 unsupported_claims 都返回空数组 []；若拒答声明之外还夹带了无依据的具体事实，"
    "   把那些具体事实放入 unsupported_claims；"
    "4. 严格只输出如下 JSON，不要输出 markdown 代码块或其它文字：\n"
    '{"supported_claims": ["..."], "unsupported_claims": ["..."]}'
)


def build_legacy_judge_messages(question: str, context: str, answer: str) -> list[dict]:
    """P1-1 旧口径 judge 消息（保留用于可复现的修复前后对照，不在新默认流程中使用）。"""
    user = f"问题：{question}\n\n参考资料：\n{context}\n\n回答：\n{answer}"
    return [{"role": "user", "content": LEGACY_JUDGE_PROMPT + "\n\n" + user}]


def build_relevance_messages(question: str, answer: str) -> list[dict]:
    """相关性判定：只看问题与回答，不接触参考资料。"""
    user = f"【用户问题】\n{question}\n\n【回答】\n{answer}\n\n请输出 JSON。"
    return [
        {"role": "system", "content": RELEVANCE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_faithfulness_messages(context: str, answer: str) -> list[dict]:
    """忠实度判定：签名只接收 context 与 answer，从接口层保证 question 无法泄漏进来。"""
    user = f"【参考资料】\n{context}\n\n【模型回答】\n{answer}\n\n请逐条核查并输出 JSON。"
    return [
        {"role": "system", "content": FAITHFULNESS_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _extract_json_obj(raw: str) -> dict | None:
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group())
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _clean_claim_list(items) -> list[str]:
    if not isinstance(items, list):
        return []
    out = []
    for x in items:
        s = str(x).strip()
        if s:
            out.append(s)
    return out


def compute_faithfulness_from_claims(supported: list[str], unsupported: list[str]) -> dict:
    """纯函数：由 supported/unsupported 主张列表计算未支撑比例与 1–5 分忠实度。"""
    n_sup = len(supported)
    n_unsup = len(unsupported)
    total = n_sup + n_unsup
    no_claims = total == 0
    if no_claims:
        return {
            "supported_claims": supported,
            "unsupported_claims": unsupported,
            "n_supported_claims": 0,
            "n_unsupported_claims": 0,
            "unsupported_claim_ratio": None,
            "no_factual_claims": True,
            "faithfulness": 5.0,
        }
    unsup_ratio = n_unsup / total
    score = round(1.0 + 4.0 * (n_sup / total), 4)
    return {
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "n_supported_claims": n_sup,
        "n_unsupported_claims": n_unsup,
        "unsupported_claim_ratio": round(unsup_ratio, 6),
        "no_factual_claims": False,
        "faithfulness": score,
    }


def judge_answer(
    llm,
    question: str,
    context: str,
    answer: str,
    mode: str = "claim",
) -> dict:
    """执行一次样本的 judge 评估。

    mode="claim"（默认，P1-2 修复后）：相关性（问题+回答）与忠实度（参考资料+回答，claim 级）分两次独立调用；
    mode="legacy"（仅用于对照）：复现 P1-1 单次调用旧口径。
    """
    if mode == "legacy":
        raw = llm.chat(build_legacy_judge_messages(question, context, answer))
        data = _extract_json_obj(raw) or {}
        try:
            rel = int(data.get("relevance"))
            faith = int(data.get("faithfulness"))
        except (TypeError, ValueError):
            return {"relevance": None, "faithfulness": None, "judge_mode": "legacy"}
        return {
            "relevance": rel,
            "faithfulness": faith,
            "judge_mode": "legacy",
        }

    if mode != "claim":
        raise ValueError(f"不支持的 judge_mode：{mode}")

    rel_raw = llm.chat(build_relevance_messages(question, answer))
    rel_data = _extract_json_obj(rel_raw) or {}
    try:
        rel = int(rel_data.get("relevance"))
        if not (1 <= rel <= 5):
            rel = None
    except (TypeError, ValueError):
        rel = None

    faith_raw = llm.chat(build_faithfulness_messages(context, answer))
    faith_data = _extract_json_obj(faith_raw)
    if faith_data is None or ("supported_claims" not in faith_data and "unsupported_claims" not in faith_data):
        return {"relevance": rel, "faithfulness": None, "judge_mode": "claim"}

    metrics = compute_faithfulness_from_claims(
        _clean_claim_list(faith_data.get("supported_claims", [])),
        _clean_claim_list(faith_data.get("unsupported_claims", [])),
    )
    metrics["relevance"] = rel
    metrics["judge_mode"] = "claim"
    return metrics


_AUDIT_FIELDS = [
    "记录来源",
    "题号",
    "题目类型",
    "题目",
    "模型答案",
    "引用编号列表",
    "越界引用编号",
    "引用编号是否合法",
    "是否含有效引用",
    "引用片段映射（编号 -> 来源文件 / 片段摘录）",
    "模型自评 supported_claims",
    "模型自评 unsupported_claims",
    "未支撑主张比例",
    "judge_faithfulness_1_5",
    "judge_relevance_1_5",
    "人工判定（supported / partially_supported / unsupported / wrong_citation）",
    "人工备注",
]


def build_audit_table_row(row: dict, record_origin: str, human_verdict: str = "", human_note: str = "") -> dict:
    """把评测逐题记录转成结构化人工抽检表的一行（模板行人工两列留空）。"""
    cited = row.get("cited_ids", row.get("citation_check", {}).get("cited_ids", []))
    invalid = row.get("invalid_citation_ids", row.get("citation_check", {}).get("invalid_ids", []))
    c_valid = row.get("citation_valid", row.get("citation_check", {}).get("is_valid", True))
    has_c = row.get("has_citation", row.get("citation_check", {}).get("has_citation", False))
    cited_sources = row.get("cited_sources", [])
    mapping_lines = [
        f"[{cs['citation_id']}] {cs['source']} (chunk {cs.get('chunk_index')}): {cs['quote'][:180]}"
        for cs in cited_sources
    ]
    return {
        "记录来源": record_origin,
        "题号": row.get("id", ""),
        "题目类型": row.get("type", ""),
        "题目": row.get("question", ""),
        "模型答案": (row.get("answer", "") or "").replace("\r", " ").replace("\n", " "),
        "引用编号列表": json.dumps(cited, ensure_ascii=False),
        "越界引用编号": json.dumps(invalid, ensure_ascii=False),
        "引用编号是否合法": "是" if c_valid else "否",
        "是否含有效引用": "是" if has_c else "否",
        "引用片段映射（编号 -> 来源文件 / 片段摘录）": " | ".join(mapping_lines).replace("\r", " ").replace("\n", " "),
        "模型自评 supported_claims": "；".join(row.get("supported_claims") or []),
        "模型自评 unsupported_claims": "；".join(row.get("unsupported_claims") or []),
        "未支撑主张比例": "" if row.get("unsupported_claim_ratio") is None else row.get("unsupported_claim_ratio"),
        "judge_faithfulness_1_5": "" if row.get("faithfulness") is None else row.get("faithfulness"),
        "judge_relevance_1_5": "" if row.get("relevance") is None else row.get("relevance"),
        "人工判定（supported / partially_supported / unsupported / wrong_citation）": human_verdict,
        "人工备注": human_note,
    }


def write_human_audit_csv(
    rows: list[dict],
    csv_path: str | Path,
    review_examples: list[dict] | None = None,
) -> Path:
    """输出 UTF-8（带 BOM，兼容 Excel 中文）人工抽检 CSV。

    - 主体为本次评测全部样本，`人工判定` 与 `人工备注` 默认留空（待审模板）；
    - `review_examples` 若提供，为每条传入 dict 追加一行 `维护者抽样审阅填写样例（非第三方盲标）`，
      其内容由调用方从真实样本的 `row` 与真实人工核对结论传入，不在函数内编造答案或判定。
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = [build_audit_table_row(r, "本次评测输出（人工判定留空待审）") for r in rows]
    for ex in review_examples or []:
        src_row = ex["row"]
        table.append(
            build_audit_table_row(
                src_row,
                ex.get("record_origin", "维护者抽样审阅填写样例（非第三方盲标）"),
                human_verdict=ex.get("human_verdict", ""),
                human_note=ex.get("human_note", ""),
            )
        )
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=_AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(table)
    return path
