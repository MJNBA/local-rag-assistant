# -*- coding: utf-8 -*-
"""轻量 Agent：原生 Tool Calling + 多轮对话（简化 ReAct 循环）。

离线（无 LLM Key）时直接走 RAG 检索回显；配置 LLM Key 后，使用模型原生
tool_calls 能力调用工具（知识库检索 / 计算器 / 当前时间），最多 N 步给出答案。
"""
from __future__ import annotations

import ast
import datetime
import json
import operator
import re

from . import config
from .llm import get_llm
from .rag import retrieve

AGENT_SYSTEM_PROMPT = (
    "你是一个会使用工具的知识库助手。可调用工具：search_knowledge_base（检索知识库）、"
    "calculator（算术计算）、current_time（当前时间）。优先先检索再回答；"
    "若知识库中没有相关内容，请明确说明，不要编造。"
)

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "在本地知识库中检索与问题相关的资料，返回原文片段",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词或问题"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算算术表达式，仅支持数字与 + - * / 和括号",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "如 (3+5)*2"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "获取当前日期时间",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

MAX_HISTORY_MESSAGES = 10

# 工具参数摘要中单个字符串值的最大保留字符数（足够审计检索词/算式，避免把超长上下文塞进 trace）
ARGS_PREVIEW_MAX_CHARS = 120

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_math(expression: str) -> float:
    """用 AST 白名单安全计算：禁止函数调用、变量、幂运算，限制长度，避免超大整数卡死。"""
    if not expression or len(expression) > 100:
        raise ValueError("表达式为空或过长")
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        raise ValueError("含非法字符")
    tree = ast.parse(expression, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("除以 0")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](_eval(node.operand))
        raise ValueError("不支持的表达式")

    return _eval(tree)


def run_tool(name: str, args: dict) -> str:
    """执行单个工具，返回字符串结果。"""
    if name == "search_knowledge_base":
        query_text = str(args.get("query", "")).strip()
        if not query_text:
            return "错误：query 不能为空"
        hits = retrieve(query_text)
        if not hits:
            return "未检索到相关内容"
        return "\n\n".join(
            f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
        )
    if name == "calculator":
        expression = str(args.get("expression", ""))
        try:
            return str(_safe_math(expression))
        except Exception as exc:  # noqa: BLE001
            return f"错误：{exc}"
    if name == "current_time":
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"未知工具：{name}"


def _summarize_args(name: str, args: dict) -> dict:
    """生成紧凑可审计的工具参数摘要（字符串截断、非字符串转字符串截断，不含超长原文）。"""
    limit = ARGS_PREVIEW_MAX_CHARS
    if name == "search_knowledge_base":
        return {"query": str(args.get("query", ""))[:limit]}
    if name == "calculator":
        return {"expression": str(args.get("expression", ""))[:limit]}
    if name == "current_time":
        return {}
    return {str(k)[:30]: str(v)[:limit] for k, v in list(args.items())[:5]}


def _execute_tool_safe(name: str, args: dict) -> tuple[str, bool]:
    """执行工具并兜底捕获异常，返回 (结果文本, 执行是否成功)；异常以“错误：”前缀返回而不中断整轮对话。"""
    try:
        result = run_tool(name, args)
    except Exception as exc:  # noqa: BLE001
        result = f"错误：{type(exc).__name__}: {str(exc)[:200]}"
    ok = not (result.startswith("错误") or result.startswith("未知工具"))
    return result, ok


class Agent:
    """多轮工具调用 Agent（原生 tool_calls）。"""

    def __init__(self) -> None:
        self.history: list[dict] = []
        # 每个会话（Agent 实例）复用同一个 LLM 客户端：既避免每轮重复构造客户端，也保证 self.llm.total_usage 累计本会话全部请求
        self.llm = get_llm()

    def reset(self) -> None:
        self.history = []

    def run_turn(self, question: str, max_steps: int = 4) -> tuple[str, list[dict]]:
        """处理一轮对话，返回 (回答, 工具调用轨迹)。

        trace 中每个元素为：
        `{"tool": 工具名, "args": 参数摘要, "args_parse_ok": 参数JSON是否解析为字典, "ok": 工具是否执行成功, "result_preview": 结果前80字符}`。
        """
        # 离线兜底：直接 RAG 检索 + 回显
        if not config.LLM_ENABLED:
            hits = retrieve(question)
            context = "\n\n".join(
                f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
            )
            answer = self.llm.generate(context, question)
            trace = [{
                "tool": "search_knowledge_base",
                "args": {"query": question[:ARGS_PREVIEW_MAX_CHARS]},
                "args_parse_ok": True,
                "ok": bool(hits),
                "result_preview": context[:80],
            }]
            self._append(question, answer)
            return answer, trace

        llm = self.llm
        messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": question})

        trace: list[dict] = []
        for _ in range(max_steps):
            msg = llm.chat_with_tools(messages, AGENT_TOOLS)
            tool_calls = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()

            if not tool_calls:
                answer = content or "未能生成回答"
                self._append(question, answer)
                return answer, trace

            # 回传给 API 的 assistant tool_calls 消息只保留协议必需字段，避免多余内部字段触发兼容问题
            clean_tool_calls = [
                {
                    "id": c.get("id"),
                    "type": "function",
                    "function": {
                        "name": (c.get("function") or {}).get("name", ""),
                        "arguments": (c.get("function") or {}).get("arguments", "{}"),
                    },
                }
                for c in tool_calls
            ]
            messages.append(
                {"role": "assistant", "content": msg.get("content") or "", "tool_calls": clean_tool_calls}
            )
            for call, clean_call in zip(tool_calls, clean_tool_calls):
                fn = call.get("function") or {}
                name = str(fn.get("name", ""))
                args_parse_ok = True
                try:
                    args = json.loads(clean_call["function"]["arguments"] or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {}
                    args_parse_ok = False
                if not isinstance(args, dict):
                    args = {}
                    args_parse_ok = False
                result, ok = _execute_tool_safe(name, args)
                trace.append({
                    "tool": name,
                    "args": _summarize_args(name, args),
                    "args_parse_ok": args_parse_ok,
                    "ok": ok,
                    "result_preview": result[:80],
                })
                messages.append(
                    {"role": "tool", "tool_call_id": call.get("id"), "content": result}
                )

        final = llm.chat(messages + [{"role": "user", "content": "请直接给出最终回答"}])
        answer = final or "未能生成回答"
        self._append(question, answer)
        return answer, trace

    def _append(self, question: str, answer: str) -> None:
        """把本轮 user/assistant 纯文本对写入历史，并保留最近 MAX_HISTORY_MESSAGES 条（始终成对截断）。

        注意：`self.history` 只保存最终 user 文本与 assistant 最终文本，从不保存中间 role="tool" 或带
        tool_calls 的消息（中间工具上下文仅存在于 run_turn 局部变量 `messages`）。因此 `[-10:]` 切片
        永远在 user 消息边界处成对截断，不会出现孤立 tool 消息触发 API 400 错误。
        """
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        if len(self.history) > MAX_HISTORY_MESSAGES:
            self.history = self.history[-MAX_HISTORY_MESSAGES:]
            # 若上限为奇数导致首条变成 assistant，则再丢弃这一条，保证 history 始终以 user 开头
            if self.history and self.history[0].get("role") != "user":
                self.history = self.history[1:]
