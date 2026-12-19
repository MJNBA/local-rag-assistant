# -*- coding: utf-8 -*-
from src.cleaner import clean_text, deduplicate_chunks
from src.splitter import Chunk


def test_clean_text_normalizes_newlines_and_spaces():
    out = clean_text("a\r\n\r\n\r\n b   c")
    assert "\r" not in out
    assert "b c" in out
    assert "\n\n\n" not in out


def test_deduplicate_chunks_removes_duplicates():
    chunks = [
        Chunk(text="RAG 是检索增强生成", source="a.md"),
        Chunk(text="RAG 是检索增强生成", source="b.md"),
        Chunk(text="完全不同的内容", source="c.md"),
    ]
    kept = deduplicate_chunks(chunks)
    assert len(kept) == 2
