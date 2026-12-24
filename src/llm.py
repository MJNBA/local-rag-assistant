# -*- coding: utf-8 -*-
"""大模型生成模块：根据“问题 + 检索到的上下文”生成答案。

两种实现：
1. OpenAICompatLLM：调用 OpenAI 兼容接口（默认 DeepSeek，也可切到百炼）。
2. OfflineLLM：离线演示，直接回显检索到的原文片段，证明“检索”环节已跑通。
"""
from __future__ import annotations

import requests

from . import config

SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手。"
    "请只依据下面提供的参考资料回答问题；"
    "如果资料不足以回答，请明确说明“资料中未找到相关内容”，不要编造。"
)

SYSTEM_PROMPT_WITH_CITATIONS = (
    "你是一个严谨的知识库问答助手。"
    "请只依据下面提供的参考资料回答问题；参考资料已按 [1]、[2]……编号。"
    "回答中的关键事实论断必须在句末标注引用编号，格式为 [1] 或 [1, 2]，引用编号不得超过参考资料的数量；"
    "不要编造不存在的编号，也不要逐句堆砌无关引用。"
    "如果资料不足以回答问题，请明确说明“资料中未找到相关内容”，不要编造，此时无需强行标注引用。"
)


def _build_messages(context: str, question: str, use_citations: bool = False) -> list[dict]:
    user_content = f"参考资料：\n{context}\n\n问题：{question}\n请用简洁的中文回答。"
    system = SYSTEM_PROMPT_WITH_CITATIONS if use_citations else SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]


class OpenAICompatLLM:
    """OpenAI 兼容对话接口（DeepSeek / 百炼均可）。"""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        # 累计 token 用量与请求计数（供评测/监控读取；不改变 chat / chat_with_tools 返回签名）
        self.total_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "requests": 0,
            "failed_requests": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
        }
        self.last_usage: dict | None = None

    def _record_usage(self, usage: dict | None) -> None:
        self.total_usage["requests"] += 1
        if isinstance(usage, dict):
            self.last_usage = dict(usage)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                val = usage.get(key)
                if isinstance(val, (int, float)):
                    self.total_usage[key] += int(val)
            for ckey in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                cval = usage.get(ckey)
                if isinstance(cval, (int, float)):
                    self.total_usage[ckey] += int(cval)
        else:
            self.last_usage = None

    def _post(self, messages: list[dict], temperature: float, tools: list[dict] | None = None) -> dict:
        """发送请求并返回完整 assistant message（含 content / tool_calls）。"""
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=60,
        )
        if response.status_code != 200:
            self.total_usage["failed_requests"] += 1
            raise RuntimeError(
                f"大模型生成失败：HTTP {response.status_code} {response.text[:300]}"
            )
        data = response.json()
        self._record_usage(data.get("usage"))
        return data["choices"][0]["message"]

    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        """通用对话接口：返回助手回复文本。"""
        return (self._post(messages, temperature).get("content") or "").strip()

    def chat_with_tools(self, messages: list[dict], tools: list[dict], temperature: float = 0.2) -> dict:
        """原生 Tool Calling：返回完整 message，含 tool_calls。"""
        return self._post(messages, temperature, tools=tools)

    def generate(self, context: str, question: str, use_citations: bool | None = None) -> str:
        uc = config.CITATION_ENABLED if use_citations is None else bool(use_citations)
        return self.chat(_build_messages(context, question, use_citations=uc))


class OfflineLLM:
    """离线演示：直接返回检索到的参考资料原文。"""

    def generate(self, context: str, question: str, use_citations: bool | None = None) -> str:
        return "（离线演示模式）已从知识库检索到以下相关内容：\n\n" + context


def get_llm():
    """按配置返回对话模型：有 Key 用 OpenAI 兼容接口，否则离线回显。"""
    if config.LLM_ENABLED:
        return OpenAICompatLLM(config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL)
    return OfflineLLM()
