# -*- coding: utf-8 -*-
"""答案引用片段定位：参考资料编号、引用解析、越界校验与片段映射。

编号约定：
- `hits` 列表的第 1 个元素（下标 0）对应引用编号 `[1]`，第 2 个对应 `[2]`，以此类推；
- 开启引用模式时，传给 LLM 的上下文块首标签为 `[1]`、`[2]`……（与模型输出的引用格式完全一致）；
- 关闭引用模式时，`format_context(..., numbered=False)` 严格保持 P1-1 原始上下文格式不变。
"""
from __future__ import annotations

import re

# 排除紧邻「文献」/「论文」后的 [N]：例如用户问题或论文原文含「文献[67]」时，模型复述题干
# 「文献[67]为了避免泄露…… [3]」中的 [67] 是外部文献编号，不是本次上下文 [1]..[4] 的引用序号。
# 实测案例（P1-2 Run A，test 集 q-0047）：修复前把 [67] 误判为越界引用，修复后正确识别为合法引用 [3]。
_CITE_BRACKET_RE = re.compile(r"(?<!文献)(?<!论文)\[(\d+(?:\s*[,，]\s*\d+)*)\]")


def format_context(hits: list[dict], numbered: bool = True) -> str:
    """把检索结果 hits 拼成送入 LLM 的参考资料文本。"""
    if numbered:
        blocks = [
            f"[{i}] （来源：{h['chunk']['source']}）\n{h['chunk']['text']}"
            for i, h in enumerate(hits, start=1)
        ]
    else:
        blocks = [
            f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
        ]
    return "\n\n".join(blocks)


def parse_cited_ids(answer: str) -> list[int]:
    """从答案中解析所有 `[n]` / `[n, m]`（兼容中文逗号）形式的引用编号。

    返回去重后的整数列表（保持首次出现顺序），不过滤越界值，便于上层统计全部引用行为。
    """
    found: list[int] = []
    for match in _CITE_BRACKET_RE.finditer(answer or ""):
        inner = match.group(1)
        for part in re.split(r"[,，]", inner):
            part = part.strip()
            if part.isdigit():
                val = int(part)
                if val not in found:
                    found.append(val)
    return found


def validate_citations(answer: str, n_sources: int) -> dict:
    """校验答案中的引用编号是否越界（合法范围为 1..n_sources）。

    返回字段：
    - `cited_ids`：答案中出现的全部去重编号（含越界编号）；
    - `valid_ids`：落在 1..n_sources 内的编号；
    - `invalid_ids`：越界编号（< 1 或 > n_sources）；
    - `is_valid`：是否没有任何越界引用（注意：完全没有引用时 is_valid=True 但 has_citation=False）；
    - `has_citation`：是否至少标注了一个合法引用编号。
    """
    cited = parse_cited_ids(answer)
    valid = [c for c in cited if 1 <= c <= n_sources]
    invalid = [c for c in cited if c < 1 or c > n_sources]
    return {
        "cited_ids": cited,
        "valid_ids": valid,
        "invalid_ids": invalid,
        "is_valid": len(invalid) == 0,
        "has_citation": len(valid) > 0,
    }


def map_citations_to_sources(
    answer: str,
    hits: list[dict],
    max_quote_chars: int = 500,
) -> list[dict]:
    """将答案中合法引用编号映射回对应检索片段（引用原文片段）。

    只映射合法编号（越界编号不指向任何片段，交由 `validate_citations` 的 `invalid_ids` 报告）；
    `quote` 截取该 chunk 文本的前 `max_quote_chars` 个字符（显式参数控制，默认 500 字符）。
    """
    check = validate_citations(answer, len(hits))
    out: list[dict] = []
    for cid in check["valid_ids"]:
        chunk = hits[cid - 1]["chunk"]
        text = chunk.get("text", "")
        out.append(
            {
                "citation_id": cid,
                "source": chunk.get("source", ""),
                "chunk_index": chunk.get("chunk_index"),
                "page": chunk.get("page"),
                "quote": text[:max_quote_chars],
            }
        )
    return out
