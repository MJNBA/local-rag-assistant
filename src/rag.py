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
    clear_store_cache()
    return len(chunks)


_STORE_CACHE: dict[tuple, VectorStore] = {}


def clear_store_cache() -> None:
    """清空内存中缓存的 VectorStore（建库或增量更新后调用）。"""
    _STORE_CACHE.clear()


def _load_store_cached(index_dir: Path) -> VectorStore:
    """按索引文件 (路径, mtime_ns, size) 指纹缓存已加载的 VectorStore（含 BM25 倒排索引）。

    避免 rag.retrieve / query / Agent 每次调用都重读几千行 JSON 并重建 BM25；
    只要索引文件被重写（全量或增量更新），文件大小或 mtime 变化就会触发自动重载。
    """
    v_path = index_dir / "vectors.npy"
    m_path = index_dir / "chunks.json"
    if not v_path.exists() or not m_path.exists():
        raise FileNotFoundError("本地索引不存在，请先运行 scripts/build_index.py 建库")
    vs = v_path.stat()
    ms = m_path.stat()
    key = (str(v_path.resolve()), str(m_path.resolve()), vs.st_mtime_ns, vs.st_size, ms.st_mtime_ns, ms.st_size)
    if key not in _STORE_CACHE:
        if len(_STORE_CACHE) >= 4:
            _STORE_CACHE.clear()
        store = VectorStore(v_path, m_path)
        store.load()
        _STORE_CACHE[key] = store
    return _STORE_CACHE[key]


def retrieve(
    question: str,
    k: int | None = None,
    index_dir: Path | str | None = None,
    use_rerank: bool | None = None,
) -> list[dict]:
    """仅检索：返回与问题最相关的文本块列表（供 RAG 与 Agent 工具复用）。

    use_rerank 为 None 时采用 `config.RERANK_ENABLED`；显式传 True/False 可在同进程做 A/B。
    """
    index_dir = Path(index_dir) if index_dir else config.INDEX_DIR

    store = _load_store_cached(index_dir)
    hits = store.search(question, k or config.TOP_K, use_rerank=use_rerank)
    if config.RELEVANCE_THRESHOLD > 0 and hits:
        best_dense = max(h["dense"] for h in hits)
        if best_dense < config.RELEVANCE_THRESHOLD:
            return []
    return hits


def query_detail(
    question: str,
    k: int | None = None,
    index_dir: Path | str | None = None,
    use_citations: bool | None = None,
    use_rerank: bool | None = None,
) -> dict:
    """完整版 RAG 问答：返回回答、hits、送入 LLM 的精确上下文、引用校验结果与引用片段映射。

    供评测脚本与需要审计引用的调用方使用；`query()` 仍保持 `(answer, hits)` 二元组接口不变。
    """
    from .citations import format_context, map_citations_to_sources, validate_citations

    uc = config.CITATION_ENABLED if use_citations is None else bool(use_citations)
    hits = retrieve(question, k, index_dir, use_rerank=use_rerank)
    if not hits:
        answer = "未在知识库中找到相关内容，请换个问题试试。"
        return {
            "answer": answer,
            "hits": [],
            "sources": [],
            "context": "",
            "citation_enabled": uc,
            "citation_check": validate_citations(answer, 0),
            "cited_sources": [],
        }

    context = format_context(hits, numbered=uc)
    answer = get_llm().generate(context, question, use_citations=uc)
    citation_check = validate_citations(answer, len(hits))
    cited_sources = map_citations_to_sources(answer, hits)
    return {
        "answer": answer,
        "hits": hits,
        "sources": list(dict.fromkeys(h["chunk"]["source"] for h in hits)),
        "context": context,
        "citation_enabled": uc,
        "citation_check": citation_check,
        "cited_sources": cited_sources,
    }


def query(
    question: str,
    k: int | None = None,
    index_dir: Path | str | None = None,
) -> tuple[str, list[dict]]:
    """对已建好的知识库执行检索问答，返回 (回答, 参考片段列表)（保持原返回签名兼容界面与 CLI）。"""
    detail = query_detail(question, k=k, index_dir=index_dir)
    return detail["answer"], detail["hits"]


def describe_mode() -> str:
    """返回当前运行模式的说明，便于日志与界面展示。"""
    llm_part = f"{config.MODE}（{config.LLM_MODEL}）" if config.LLM_ENABLED else "离线回显"
    if config.EMBEDDING_KIND == "local":
        emb_part = f"本地BGE({config.EMBEDDING_LOCAL_MODEL.split('/')[-1]})"
    else:
        emb_part = config.EMBEDDING_DESC
    return f"LLM={llm_part} | 向量={emb_part}"
