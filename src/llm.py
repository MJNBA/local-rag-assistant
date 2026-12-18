# -*- coding: utf-8 -*-
"""大模型生成模块：根据“问题 + 检索到的上下文”生成答案。

两种实现：
1. DashScopeLLM：直接调用百炼 OpenAI 兼容接口（Qwen），做真正的生成式问答。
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


def _build_messages(context: str, question: str) -> list[dict]:
    user_content = f"参考资料：\n{context}\n\n问题：{question}\n请用简洁的中文回答。"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class DashScopeLLM:
    """百炼 Qwen（OpenAI 兼容接口）。"""

    def generate(self, context: str, question: str) -> str:
        response = requests.post(
            f"{config.DASHSCOPE_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {config.DASHSCOPE_API_KEY}"},
            json={
                "model": config.LLM_MODEL,
                "messages": _build_messages(context, question),
            },
            timeout=60,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"百炼生成失败：HTTP {response.status_code} {response.text[:300]}"
            )
        return response.json()["choices"][0]["message"]["content"].strip()


class OfflineLLM:
    """离线演示：直接返回检索到的参考资料原文。"""

    def generate(self, context: str, question: str) -> str:
        return "（离线演示模式）已从知识库检索到以下相关内容：\n\n" + context


def get_llm():
    """按是否配置 API Key 返回对应的大模型。"""
    if config.HAS_API_KEY:
        return DashScopeLLM()
    return OfflineLLM()
