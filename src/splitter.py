# -*- coding: utf-8 -*-
"""文档分块模块。

参考 llm-universe：用 LangChain 的 RecursiveCharacterTextSplitter，
按段落 / 换行 / 中文标点等分隔符递归切分，保证每块不超过 chunk_size，
相邻块之间保留 chunk_overlap 重叠，避免关键信息被切断。
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .loader import Document


@dataclass
class Chunk:
    """一个文本块。origin 仅在建库/增量流程内部标记来源文件逻辑键，不写入 chunks.json。"""

    text: str
    source: str
    page: int = 0
    chunk_index: int = 0
    origin: str = ""


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """把 Document 列表切成 Chunk 列表（默认使用 config.CHUNK_SIZE / CHUNK_OVERLAP）。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE if chunk_size is None else chunk_size,
        chunk_overlap=config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", " ", ""],
    )
    chunks: list[Chunk] = []
    for doc in documents:
        for index, piece in enumerate(splitter.split_text(doc.text)):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(text=piece, source=doc.source, page=doc.page, chunk_index=index)
            )
    return chunks
