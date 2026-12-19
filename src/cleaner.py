# -*- coding: utf-8 -*-
"""数据清洗模块：在建库前规整、去重文本，提升检索与生成质量。"""
from __future__ import annotations

import re

from .loader import Document
from .splitter import Chunk

_SPACE_RE = re.compile(r"[ \t]+")
_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """规整文本：统一换行、压缩空白、去掉无意义空行。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACE_RE.sub(" ", text)
    text = _NEWLINE_RE.sub("\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def clean_documents(documents: list[Document]) -> list[Document]:
    """对每篇文档文本做清洗，返回新的 Document 列表。"""
    return [
        Document(text=clean_text(doc.text), source=doc.source, page=doc.page)
        for doc in documents
        if clean_text(doc.text)
    ]


def _char_bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 2:
        return {compact}
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def deduplicate_chunks(chunks: list[Chunk], threshold: float = 0.92) -> list[Chunk]:
    """去除近似重复的文本块（字符二元组 Jaccard 相似度）。"""
    kept: list[Chunk] = []
    kept_sets: list[set[str]] = []
    for chunk in chunks:
        sig = _char_bigrams(chunk.text)
        if any(_jaccard(sig, other) >= threshold for other in kept_sets):
            continue
        kept.append(chunk)
        kept_sets.append(sig)
    return kept
