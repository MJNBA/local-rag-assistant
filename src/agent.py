# -*- coding: utf-8 -*-
"""轻量 Agent：工具调用 + 多轮对话（简化 ReAct 循环）。

离线（无 LLM Key）时直接走 RAG 检索回显；配置 LLM Key 后进入“思考-行动”循环：
模型先决定调用哪个工具（或直接回答），执行工具后把结果喂回模型，直到给出答案。
"""
from __future__ import annotations

import datetime
import json
import re

from . import config
from .llm import get_llm
from .rag import retrieve

AGENT_SYSTEM_PROMPT = (
    "你是一个会使用工具的知识库助手。可调用工具：\n"
    "1. search_knowledge_base(query)：检索本地知识库，query 为检索词。\n"
    "2. calculator(expression)：计算算术表达式，如 (3+5)*2。\n"
    "3. current_time()：获取当前日期时间。\n\n"
    "请严格按照 JSON 输出，不要输出多余文字：\n"
    '调用工具：{"action":"tool","name":"工具名","args":{...}}\n'
    '直接回答：{"action":"answer","answer":"你的回答"}\n'
)

TOOLS = [
    {
        "name": "search_knowledge_base",
        "description": "在本地知识库中检索与问题相关的资料",
        "parameters": {"query": {"type": "string", "description": "检索关键词或问题"}},
    },
    {
        "name": "calculator",
        "description": "计算算术表达式",
        "parameters": {"expression": {"type": "string", "description": "如 (3+5)*2"}},
    },
    {
        "name": "current_time",
        "description": "获取当前日期时间",
        "parameters": {},
    },
]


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
        if not re.fullmatch(r"[0-9+\-*/(). %]+", expression):
            return "错误：表达式含非法字符，仅支持数字与 + - * / ( )"
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307
        except Exception as exc:  # noqa: BLE001
            return f"计算错误：{exc}"
    if name == "current_time":
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"未知工具：{name}"


def parse_action(text: str) -> dict:
    """从模型输出中解析 JSON 动作，解析失败则视为直接回答。"""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            text = text[first:last + 1]
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "action" in data:
            return data
    except json.JSONDecodeError:
        pass
    return {"action": "answer", "answer": text}


class Agent:
    """多轮工具调用 Agent。"""

    def __init__(self) -> None:
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    def run_turn(self, question: str, max_steps: int = 4) -> tuple[str, list[dict]]:
        """处理一轮对话，返回 (回答, 工具调用轨迹)。"""
        # 离线兜底：直接 RAG 检索 + 回显
        if not config.LLM_ENABLED:
            hits = retrieve(question)
            context = "\n\n".join(
                f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
            )
            answer = get_llm().generate(context, question)
            trace = [{"tool": "search_knowledge_base", "ok": bool(hits)}]
            self._append(question, answer)
            return answer, trace

        llm = get_llm()
        messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": question})

        trace: list[dict] = []
        for _ in range(max_steps):
            reply = llm.chat(messages)
            action = parse_action(reply)
            if action.get("action") != "tool":
                answer = str(action.get("answer", reply)).strip()
                self._append(question, answer)
                return answer, trace

            name = str(action.get("name", ""))
            args = action.get("args") or {}
            result = run_tool(name, args)
            trace.append({"tool": name, "ok": not result.startswith("错误")})
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"工具结果：\n{result}"})

        final = llm.chat(messages + [{"role": "user", "content": "请直接给出最终回答"}])
        self._append(question, final)
        return final, trace

    def _append(self, question: str, answer: str) -> None:
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
