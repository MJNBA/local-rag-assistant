# -*- coding: utf-8 -*-
"""RAG 主流程编排：建库 + 检索 + 生成。

完整链路：
  文档加载 -> 文本分块 -> 向量化 -> 写入本地向量库
  提问 -> 向量化查询 -> 相似度检索 -> 拼接上下文 -> 大模型生成答案
"""
from __future__ import annotations

from pathlib import Path

from . import config
from .cleaner import clean_documents, deduplicate_chunks
from .llm import get_llm
from .loader import load_documents
from .splitter import split_documents
from .vectorstore import VectorStore


def build_index(
    docs_dir: Path | str | None = None,
    upload_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
) -> int:
    """读取文档、切块、向量化并写入本地索引，返回文本块数量。"""
    docs_dir = Path(docs_dir) if docs_dir else config.DOCS_DIR
    upload_dir = Path(upload_dir) if upload_dir else config.UPLOAD_DIR
    index_dir = Path(index_dir) if index_dir else config.INDEX_DIR

    documents = []
    for directory in (docs_dir, upload_dir):
        documents.extend(load_documents(directory))

    if not documents:
        raise ValueError(
            f"未找到任何 txt/md/pdf 文档，请先放入 {docs_dir} 或 {upload_dir}"
        )

    documents = clean_documents(documents)
    chunks = split_documents(documents)
    chunks = deduplicate_chunks(chunks)
    if not chunks:
        raise ValueError("文档分块后为空，请检查文档内容")

    store = VectorStore(index_dir / "vectors.npy", index_dir / "chunks.json")
    store.build(chunks)
    return len(chunks)


def retrieve(
    question: str,
    k: int | None = None,
    index_dir: Path | str | None = None,
) -> list[dict]:
    """仅检索：返回与问题最相关的文本块列表（供 RAG 与 Agent 工具复用）。"""
    index_dir = Path(index_dir) if index_dir else config.INDEX_DIR

    store = VectorStore(index_dir / "vectors.npy", index_dir / "chunks.json")
    if not store.load():
        raise FileNotFoundError(
            "本地索引不存在，请先运行 scripts/build_index.py 建库"
        )
    hits = store.search(question, k or config.TOP_K)
    if config.RELEVANCE_THRESHOLD > 0 and hits:
        best_dense = max(h["dense"] for h in hits)
        if best_dense < config.RELEVANCE_THRESHOLD:
            return []
    return hits


def query(
    question: str,
    k: int | None = None,
    index_dir: Path | str | None = None,
) -> tuple[str, list[dict]]:
    """对已建好的知识库执行检索问答，返回 (回答, 参考片段列表)。"""
    hits = retrieve(question, k, index_dir)
    if not hits:
        return "未在知识库中找到相关内容，请换个问题试试。", []
    context = "\n\n".join(
        f"[来源 {h['chunk']['source']}] {h['chunk']['text']}" for h in hits
    )
    answer = get_llm().generate(context, question)
    return answer, hits


def describe_mode() -> str:
    """返回当前运行模式的说明，便于日志与界面展示。"""
    llm_part = f"{config.MODE}（{config.LLM_MODEL}）" if config.LLM_ENABLED else "离线回显"
    if config.EMBEDDING_KIND == "local":
        emb_part = f"本地BGE({config.EMBEDDING_LOCAL_MODEL.split('/')[-1]})"
    else:
        emb_part = config.EMBEDDING_DESC
    return f"LLM={llm_part} | 向量={emb_part}"
