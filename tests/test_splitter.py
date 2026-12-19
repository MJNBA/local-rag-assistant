# -*- coding: utf-8 -*-
from src.loader import Document
from src.splitter import split_documents


def test_split_documents_non_empty():
    text = "这是第一句话。这是第二句话。" * 120
    chunks = split_documents([Document(text=text, source="t.md")])
    assert chunks
    assert all(c.text for c in chunks)
    assert len(chunks) > 1
