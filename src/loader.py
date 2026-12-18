# -*- coding: utf-8 -*-
"""文档加载模块：把本地 txt / md / pdf 读成统一的 Document。"""
from dataclasses import dataclass
from pathlib import Path

# 支持的文档类型
SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


@dataclass
class Document:
    """一篇文档（或 PDF 的一页）。"""
    text: str
    source: str
    page: int = 0


def load_text(path: Path) -> list[Document]:
    """读取纯文本文件，依次尝试 utf-8 / gbk / utf-16 编码。"""
    for encoding in ("utf-8", "gbk", "utf-16"):
        try:
            return [Document(text=path.read_text(encoding=encoding), source=path.name)]
        except UnicodeDecodeError:
            continue
    # 实在读不了就忽略错误字符，保证流程不中断
    return [Document(text=path.read_bytes().decode("utf-8", errors="ignore"), source=path.name)]


def load_pdf(path: Path) -> list[Document]:
    """读取 PDF，按页提取文本。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    documents = []
    for index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            documents.append(Document(text=text, source=path.name, page=index + 1))
    return documents


def load_documents(directory: Path) -> list[Document]:
    """读取目录下所有支持的文档，返回 Document 列表。"""
    if not directory.exists():
        return []
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    documents: list[Document] = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            documents.extend(load_pdf(path))
        else:
            documents.extend(load_text(path))
    return documents
