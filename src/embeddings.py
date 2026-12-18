# -*- coding: utf-8 -*-
"""向量化模块：把文本变成可用于检索的数值向量。

提供两种实现：
1. OpenAICompatEmbedder：调用百炼 text-embedding-v3（OpenAI 兼容接口）。
   DeepSeek 目前不提供 embedding 接口，因此向量化固定使用百炼。
2. HashEmbedder：离线“特征哈希”向量，无需 API Key、无需下载模型，
   仅用于演示完整 RAG 流程，检索质量弱于真实语义向量。

两者接口一致，因此上层代码无需感知用的是哪种向量化方案。
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import requests

from . import config


def _normalize(vector: np.ndarray) -> np.ndarray:
    """L2 归一化，便于用内积近似余弦相似度。"""
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return vector
    return vector / norm


class OpenAICompatEmbedder:
    """百炼文本向量（OpenAI 兼容接口）。"""

    def __init__(self) -> None:
        self.base_url = config.EMBEDDING_BASE_URL.rstrip("/")
        self.api_key = config.EMBEDDING_API_KEY
        self.model = config.EMBEDDING_MODEL

    def embed(self, texts: list[str]) -> np.ndarray:
        """批量向量化文档文本。"""
        response = requests.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
            timeout=60,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"向量化失败：HTTP {response.status_code} {response.text[:300]}"
            )
        items = response.json()["data"]
        # 服务端返回顺序理论上与 input 一致，这里按 index 排序更稳妥
        items = sorted(items, key=lambda x: x.get("index", 0))
        vectors = [item["embedding"] for item in items]
        return np.array(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """向量化单条查询。"""
        return self.embed([text])[0]


class HashEmbedder:
    """离线特征哈希向量（char n-gram hashing trick）。

    把中文单字 / 二元 / 三元片段和英文单词哈希到固定维度，用“哈希 + 符号”
    的方式累加，最后 L2 归一化。仅用于无 Key 时的离线演示。
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vectorize(self, text: str) -> np.ndarray:
        text = text.lower()
        grams: list[str] = []
        # 英文/数字按单词整体作为一个特征
        for word in re.findall(r"[a-z0-9]+", text):
            grams.append(word)
        # 中文按字符 n-gram 作为特征
        chars = re.findall(r"[\u4e00-\u9fff]", text)
        for n in (1, 2, 3):
            for i in range(len(chars) - n + 1):
                grams.append("".join(chars[i:i + n]))

        vector = np.zeros(self.dim, dtype=np.float32)
        for gram in grams:
            digest = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
            index = digest % self.dim
            sign = 1.0 if ((digest >> 62) & 1) else -1.0
            vector[index] += sign
        return _normalize(vector)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vectorize(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vectorize(text).astype(np.float32)


def get_embedder():
    """按是否配置百炼 Key 返回对应的向量化器。"""
    if config.EMBEDDING_ENABLED:
        return OpenAICompatEmbedder()
    return HashEmbedder()
