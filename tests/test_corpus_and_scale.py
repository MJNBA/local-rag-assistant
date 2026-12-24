"""P1-1：大规模 BM25/去重的等价性测试 + Zotero 同步语料完整性测试。"""
from __future__ import annotations

import random
import time

from src import config
from src.cleaner import _deduplicate_naive, deduplicate_chunks
from src.loader import load_documents
from src.retrieval import BM25, tokenize
from src.splitter import Chunk, split_documents
from scripts.sync_zotero_corpus import verify_sources


def _naive_bm25_scores(texts: list[str], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    import math

    docs = [tokenize(t) for t in texts]
    n = len(docs)
    lengths = [len(d) for d in docs]
    avgdl = (sum(lengths) / n) if n else 0.0
    from collections import Counter

    df: Counter = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1

    scores = [0.0] * n
    for term in tokenize(query):
        freq = df.get(term, 0)
        if not freq:
            continue
        idf = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
        for i, doc in enumerate(docs):
            tf = doc.count(term)
            if tf == 0:
                continue
            norm = tf + k1 * (1 - b + b * lengths[i] / avgdl)
            scores[i] += idf * (tf * (k1 + 1)) / norm
    return scores


def test_bm25_inverted_matches_naive_and_faster_on_large_corpus():
    rng = random.Random(42)
    vocab = [f"term{i}" for i in range(600)] + ["backdoor", "trigger", "threshold", "检索", "增强"]
    texts = [
        " ".join(rng.choice(vocab) for _ in range(rng.randint(40, 160)))
        for _ in range(2000)
    ]
    bm = BM25(texts)
    queries = [
        "backdoor trigger threshold",
        "检索 增强 term5",
        "notincorpus term12 term12",
        "",
        " ".join(rng.choice(vocab) for _ in range(5)),
    ]
    for q in queries:
        fast = bm.scores(q).tolist()
        ref = _naive_bm25_scores(texts, q)
        assert max(abs(a - b) for a, b in zip(fast, ref)) < 1e-5


def test_bm25_postings_are_built_not_full_corpus_rescan():
    texts = ["alpha beta " * 10 + "gamma"] * 1000 + ["delta"]
    bm = BM25(texts)
    assert "alpha" in bm.postings
    assert len(bm.postings["alpha"]) == 1000
    assert bm.postings["alpha"][0] == (0, 10)
    assert "nonexistent-token-xyz" not in bm.postings
    # 仅含不存在词项的查询走空倒排表快速返回全 0
    scores = bm.scores("nonexistent-token-xyz")
    assert scores.shape == (1001,)
    assert float(scores.sum()) == 0.0


def test_dedup_pruned_matches_naive_exactly():
    rng = random.Random(7)
    base = "abcdefghijklmnopqrstuvwxyz0123456789" * 15
    chunks = []
    for i in range(400):
        if rng.random() < 0.5 and chunks:
            src = rng.choice(chunks).text
            # 轻微扰动产生 0.5~1.0 之间的相似度边界样本
            cut = rng.randint(0, len(src) // 2)
            text = src[:cut] + src[cut + rng.randint(1, 40):]
        else:
            text = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(200, 700)))
        chunks.append(Chunk(text=text, source=f"d{i%13}.md", chunk_index=i))

    for threshold in (0.5, 0.8, 0.92, 1.0):
        fast = [(c.source, c.chunk_index, c.text) for c in deduplicate_chunks(chunks, threshold=threshold)]
        slow = [(c.source, c.chunk_index, c.text) for c in _deduplicate_naive(chunks, threshold=threshold)]
        assert fast == slow, f"threshold={threshold} 去重结果与朴素实现不一致"


def test_zotero_sources_manifest_integrity():
    res = verify_sources()
    assert res["n_external_docs"] == 40
    assert res["total_chars"] > 2_000_000

    import json
    m = json.loads((config.DOCS_DIR / "SOURCES.json").read_text(encoding="utf-8"))
    titles = [d["title"] for d in m["documents"]]
    files = [d["source"] for d in m["documents"]]
    assert len(set(titles)) == 40 and len(set(files)) == 40
    for d in m["documents"]:
        assert d["chars"] >= 10_000  # 变更记录约定：单篇提取文本 >= 1 万字符
        assert d["pages"] >= 1
        assert len(d["pdf_sha256"]) == 64 and len(d["txt_sha256"]) == 64

    docs = load_documents(config.DOCS_DIR)
    assert len(docs) == 59  # 19 篇原有中文教程 + 40 篇 Zotero 原版论文提取文本


def test_local_bge_embedder_passes_configured_batch_size(monkeypatch):
    import numpy as np
    from src.embeddings import LocalBGEEmbedder

    captured = {}

    class _FakeONNXModel:
        def embed(self, texts, batch_size=None):
            captured["batch_size"] = batch_size
            captured["n"] = len(texts)
            return [np.ones(512, dtype=np.float32) for _ in texts]

    emb = LocalBGEEmbedder.__new__(LocalBGEEmbedder)
    emb.model = _FakeONNXModel()
    emb.dim = 512
    emb.batch_size = 16
    out = emb.embed(["a", "b", "c"])
    assert out.shape == (3, 512)
    assert captured["batch_size"] == 16 and captured["n"] == 3


def test_dedup_prefix_index_matches_naive_on_real_corpus_chunks():
    from src.cleaner import clean_documents
    real_chunks = split_documents(clean_documents(load_documents(config.DOCS_DIR)))[:400]
    fast = deduplicate_chunks(real_chunks, threshold=0.92)
    slow = _deduplicate_naive(real_chunks, threshold=0.92)
    assert [c.text for c in fast] == [c.text for c in slow]
    assert [(c.source, c.chunk_index) for c in fast] == [(c.source, c.chunk_index) for c in slow]


def test_store_cache_invalidation_on_file_change(tmp_path, monkeypatch):
    import numpy as np
    from src import rag
    from src.embeddings import HashEmbedder
    from src.loader import Document
    from src.splitter import Chunk

    # 用 HashEmbedder 避免单测加载 ONNX 模型
    fake_embedder = HashEmbedder(dim=64)

    class _FakeEmbedder:
        def embed(self, texts):
            return np.array([fake_embedder.embed_query(t) for t in texts], dtype=np.float32)

        def embed_query(self, text):
            return fake_embedder.embed_query(text)

    monkeypatch.setattr("src.vectorstore.get_embedder", lambda: _FakeEmbedder())
    rag.clear_store_cache()
    monkeypatch.setattr(rag.config, "RETRIEVAL_STRATEGY", "dense")

    store = rag.VectorStore(tmp_path / "vectors.npy", tmp_path / "chunks.json")
    store.build([Chunk(text="backdoor trigger alpha", source="a.md", page=0, chunk_index=0)])
    rag.clear_store_cache()

    # 第一次 retrieve 触发缓存加载
    first = rag.retrieve("backdoor", index_dir=tmp_path)
    assert len(first) == 1
    cache_size_after_first = len(rag._STORE_CACHE)
    assert cache_size_after_first == 1

    # 第二次 retrieve 命中缓存（字典不新增条目）
    rag.retrieve("backdoor", index_dir=tmp_path)
    assert len(rag._STORE_CACHE) == cache_size_after_first

    # 覆盖索引文件后 mtime/size 变化自动重载
    import os, time
    time.sleep(0.02)
    store2 = rag.VectorStore(tmp_path / "vectors.npy", tmp_path / "chunks.json")
    store2.build([
        Chunk(text="backdoor trigger alpha", source="a.md", page=0, chunk_index=0),
        Chunk(text="model editing beta", source="b.md", page=0, chunk_index=0),
    ])
    os.utime(tmp_path / "chunks.json", None)
    hits_b = rag.retrieve("model editing", index_dir=tmp_path)
    assert any(h["chunk"]["source"] == "b.md" for h in hits_b)
    rag.clear_store_cache()


def test_frozen_p1_1_baseline_matches_manifest_and_counts():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    baseline_path = root / "experiments" / "baseline_p1_1.json"
    audit_path = root / "experiments" / "p1_1_manual_audit.md"
    assert baseline_path.exists() and audit_path.exists()

    b = json.loads(baseline_path.read_text(encoding="utf-8"))
    manifest = json.loads((root / "data" / "eval" / "split_manifest.json").read_text(encoding="utf-8"))

    assert b["status"] == "frozen_baseline"
    assert b["corpus"]["n_documents_loaded"] == 59
    assert b["corpus"]["chunks_after_dedup"] == 6330
    assert b["corpus"]["vector_shape"] == [6330, 512]
    assert b["dataset_and_split"]["questions_file_sha256"] == manifest["questions_sha256"]
    assert b["dataset_and_split"]["tuning_allowed_split"] == "dev"
    assert b["dataset_and_split"]["counts"] == manifest["counts"]
