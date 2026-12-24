# -*- coding: utf-8 -*-
"""P1-3 单元测试：按源文档 SHA 增量索引一致性、两层阈值分工、dev 调参防泄漏保护。

所有测试均使用离线确定性 SpyEmbedder（包装 HashEmbedder 并记录每次 embed 输入），
不下载模型、不访问网络、不触碰仓库真实 data/index。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.embeddings import HashEmbedder
from src.incremental import (
    IncrementalIndexError,
    build_full_index,
    update_index,
)
from src.rag import build_index, clear_store_cache, retrieve
from src.thresholds import (
    TuningSplitError,
    default_threshold_grid,
    evaluate_curve,
    is_hard_refused,
    run_dev_tuning,
    select_best_threshold,
)
from src.vectorstore import VectorStore
from scripts.tune_threshold import main as tune_cli_main
from scripts.tune_threshold import tune_threshold as tune_threshold_fn


class SpyEmbedder(HashEmbedder):
    """记录每次 embed() 调用文本列表的确定性哈希向量器（512 维）。"""

    def __init__(self, dim: int = 512) -> None:
        super().__init__(dim=dim)
        self.embed_calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.embed_calls.append(list(texts))
        return super().embed(texts)

    @property
    def total_texts_embedded(self) -> int:
        return sum(len(c) for c in self.embed_calls)


def _distinct_text(tag: str, approx_len: int = 320) -> str:
    """生成与 tag 绑定的伪随机十六进制串，确保不同 tag 的 bigram Jaccard 远低于 0.92 去重阈值。"""
    import hashlib

    pieces: list[str] = []
    i = 0
    length = 0
    while length < approx_len:
        tok = hashlib.md5(f"{tag}-{i}".encode("utf-8")).hexdigest()[:10]
        pieces.append(tok)
        length += len(tok) + 1
        i += 1
    return "_".join(pieces)[:approx_len]


@pytest.fixture(autouse=True)
def _clean_store_cache_after_test():
    yield
    clear_store_cache()


def _write_doc(directory: Path, name: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / name
    p.write_text(text, encoding="utf-8")
    return p


def _snapshot_index(index_dir: Path):
    store = VectorStore(index_dir / "vectors.npy", index_dir / "chunks.json")
    assert store.load() is True
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    return store.chunks, store.vectors.copy(), manifest, store


def _assert_index_equivalent(index_inc: Path, index_full: Path, dim_tol: float = 1e-5) -> None:
    c_i, v_i, _, _ = _snapshot_index(index_inc)
    c_f, v_f, _, _ = _snapshot_index(index_full)
    assert [c["source"] for c in c_i] == [c["source"] for c in c_f]
    assert sorted(c["text"] for c in c_i) == sorted(c["text"] for c in c_f)
    assert [(c["source"], c["page"], c["chunk_index"], c["text"]) for c in c_i] == [
        (c["source"], c["page"], c["chunk_index"], c["text"]) for c in c_f
    ]
    assert [c["id"] for c in c_i] == list(range(len(c_i)))
    assert v_i.shape == v_f.shape
    cos = np.sum(v_i * v_f, axis=1) / (
        np.linalg.norm(v_i, axis=1) * np.linalg.norm(v_f, axis=1)
    )
    assert np.all(1.0 - cos < dim_tol)


# ---------- 1. 增量索引一致性与最小嵌入 ----------


def test_incremental_unchanged_noop_embeds_nothing(tmp_path: Path):
    docs = tmp_path / "docs"
    up = tmp_path / "uploads"
    idx = tmp_path / "idx"
    _write_doc(docs, "01_a.md", _distinct_text("甲", 420))
    _write_doc(docs, "02_b.md", _distinct_text("乙", 420))

    spy = SpyEmbedder()
    n_full = build_index(docs, up, idx, incremental=False, embedder=spy)
    assert n_full >= 2
    assert spy.total_texts_embedded == n_full

    # 无变更增量：不调用 embed、不写文件
    before_mtime = (idx / "manifest.json").stat().st_mtime_ns
    spy.embed_calls.clear()
    rep = update_index(docs, up, idx, embedder=spy)
    assert rep["mode"] == "incremental_noop"
    assert rep["embedded_text_count"] == 0
    assert rep["reused_vector_count"] == n_full
    assert spy.embed_calls == []
    assert (idx / "manifest.json").stat().st_mtime_ns == before_mtime

    # 内容改动只是 mtime 变化（touch）但 SHA 不变：仍视为未变
    p1 = docs / "01_a.md"
    import os

    os.utime(p1, (p1.stat().st_atime + 10, p1.stat().st_mtime + 10))
    rep2 = update_index(docs, up, idx, embedder=spy)
    assert rep2["mode"] == "incremental_noop"
    assert spy.embed_calls == []


def test_incremental_modify_add_delete_matches_full_with_cross_doc_dedup(tmp_path: Path):
    docs = tmp_path / "docs"
    up = tmp_path / "uploads"
    idx_inc = tmp_path / "idx_inc"
    idx_full_ref = tmp_path / "idx_full_ref"

    t_shared = _distinct_text("共享段落XYZ", 360)
    # A 排在前（01_a.md）保留共享块；B（02_b.md）内含几乎相同的共享块（Jaccard>0.97 被全局去重挤掉）+ 自身独有长文本
    t_b_unique = _distinct_text("乙文档独有论述", 360)
    t_b_near_dup = t_shared[:355] + "abc"
    _write_doc(docs, "01_a.md", t_shared + "\n\n" + _distinct_text("甲独有", 360))
    _write_doc(docs, "02_b.md", t_b_near_dup + "\n\n" + t_b_unique)
    _write_doc(docs, "03_c.md", _distinct_text("丙文档", 700))  # 多块文档

    spy = SpyEmbedder()
    build_full_index(docs, up, idx_inc, embedder=spy)
    c0, _, _, _ = _snapshot_index(idx_inc)
    # 确认全局去重确实把 B 的近似重复块挤掉了
    assert sum(1 for c in c0 if c["source"] == "02_b.md") < 3

    # 操作 1：修改 A（删除 A 后，B 的近似重复块在全局去重中可能不再被挤掉！），新增 00_new.md（排在最前！），删除 03_c.md
    # 为让 B 的重复块原本与 A 相似度 >=0.92 且被挤掉，把 A 改成完全不同的内容，观察 B 的恢复块是否与全量一致
    spy.embed_calls.clear()
    t_a_new = _distinct_text("甲修改后的全新内容", 420)
    _write_doc(docs, "01_a.md", t_a_new)
    # 新增一个排在 00 位置的文档，也包含与 t_shared 近似的内容以测试跨文件去重抢占顺序
    _write_doc(docs, "00_first.md", t_shared[:353] + "xyz")

    rep_mod = update_index(docs, up, idx_inc, embedder=spy)
    assert "01_a.md" in [k.split("/", 1)[1] for k in rep_mod["modified_sources"]]
    assert "documents/00_first.md" in rep_mod["added_sources"]
    assert "documents/01_a.md" in rep_mod["modified_sources"]
    assert spy.total_texts_embedded == rep_mod["embedded_text_count"]
    # 修改+新增只嵌入新增存活的新文本，绝不重嵌未变 C 的向量
    assert rep_mod["embedded_text_count"] < rep_mod["n_chunks_after"]

    # 独立全量重建做硬校验（用全新 spy，全量嵌入全部块）
    full_spy = SpyEmbedder()
    build_full_index(docs, up, idx_full_ref, embedder=full_spy)
    assert full_spy.total_texts_embedded == rep_mod["n_chunks_after"]

    c_i, v_i, m_i, _ = _snapshot_index(idx_inc)
    c_f, v_f, _, _ = _snapshot_index(idx_full_ref)
    assert [c["source"] for c in c_i] == [c["source"] for c in c_f]
    assert sorted(c["text"] for c in c_i) == sorted(c["text"] for c in c_f)
    assert [(c["id"], c["source"], c["page"], c["chunk_index"], c["text"]) for c in c_i] == [
        (c["id"], c["source"], c["page"], c["chunk_index"], c["text"]) for c in c_f
    ]
    cos = np.sum(v_i * v_f, axis=1) / (np.linalg.norm(v_i, axis=1) * np.linalg.norm(v_f, axis=1))
    assert np.all(1.0 - cos < 1e-5)
    # manifest 的 sha256 与磁盘文件一致、row_indices 与块数一致
    for key, info in m_i["documents"].items():
        fpath = (docs if info["dir_role"] == "documents" else up) / info["source"]
        assert fpath.exists()
        import hashlib

        assert info["sha256"] == hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert len(info["row_indices"]) == info["n_chunks"] == len(info["chunk_ids"])
        for r in info["row_indices"]:
            assert c_i[r]["source"] == info["source"]

    # 操作 2：删除文档 01_a.md（纯删除不含跨文档恢复新文本时，验证删除清理与 BM25 重建）
    # 先独立记录删除前哪些文本在旧索引中已有向量
    _, old_v, _, old_store = _snapshot_index(idx_inc)
    old_texts = {c["text"] for c in old_store.chunks}
    (docs / "01_a.md").unlink()
    spy.embed_calls.clear()
    rep_del = update_index(docs, up, idx_inc, embedder=spy)
    assert "documents/01_a.md" in rep_del["deleted_sources"]
    # 所有仍存活且原本就有向量的文本都没重嵌；只可能为新恢复块嵌入
    c_del, v_del, m_del, store_del = _snapshot_index(idx_inc)
    assert all(c["source"] != "01_a.md" for c in c_del)
    assert rep_del["embedded_text_count"] == sum(1 for c in c_del if c["text"] not in old_texts)
    for c in c_del:
        if c["text"] in old_texts:
            assert c["text"] not in {t for call in spy.embed_calls for t in call}
    assert store_del.bm25 is not None and store_del.bm25.n == len(c_del)
    assert not list(idx_inc.glob("*.tmp")), "临时文件应全部通过原子替换清理"

    # 操作 3：再单独验证「无跨文档重复内容恢复的普通纯删除」嵌入数为 0
    docs2 = tmp_path / "docs2"
    idx2 = tmp_path / "idx2"
    _write_doc(docs2, "a.md", _distinct_text("独立A", 380))
    _write_doc(docs2, "b.md", _distinct_text("独立B", 380))
    _write_doc(docs2, "c.md", _distinct_text("独立C", 380))
    spy2 = SpyEmbedder()
    build_full_index(docs2, tmp_path / "up2", idx2, embedder=spy2)
    (docs2 / "b.md").unlink()
    spy2.embed_calls.clear()
    rep_pure_del = update_index(docs2, tmp_path / "up2", idx2, embedder=spy2)
    assert rep_pure_del["embedded_text_count"] == 0
    assert spy2.embed_calls == []


def test_incremental_same_filename_in_docs_and_uploads_distinguished(tmp_path: Path):
    docs = tmp_path / "docs"
    up = tmp_path / "uploads"
    idx = tmp_path / "idx"
    _write_doc(docs, "same.txt", _distinct_text("来自主目录", 380))
    _write_doc(up, "same.txt", _distinct_text("来自上传目录", 380))

    spy = SpyEmbedder()
    build_full_index(docs, up, idx, embedder=spy)
    _, _, m, _ = _snapshot_index(idx)
    assert "documents/same.txt" in m["documents"]
    assert "uploads/same.txt" in m["documents"]

    # 删除 uploads 中同名文件，不应误删 documents 中的同名文件记录
    (up / "same.txt").unlink()
    rep = update_index(docs, up, idx, embedder=spy)
    assert rep["deleted_sources"] == ["uploads/same.txt"]
    _, _, m2, _ = _snapshot_index(idx)
    assert "documents/same.txt" in m2["documents"]
    assert "uploads/same.txt" not in m2["documents"]


def test_incremental_guardrails_on_missing_manifest_and_fingerprint_change(tmp_path: Path, monkeypatch):
    docs = tmp_path / "docs"
    idx = tmp_path / "idx"
    _write_doc(docs, "a.md", _distinct_text("甲", 380))
    spy = SpyEmbedder()
    build_full_index(docs, tmp_path / "up", idx, embedder=spy)

    # 修改切块参数 -> 指纹不匹配，拒绝增量并提示全量
    monkeypatch.setattr(config, "CHUNK_SIZE", 300)
    with pytest.raises(IncrementalIndexError, match="指纹"):
        update_index(docs, tmp_path / "up", idx, embedder=spy)
    monkeypatch.undo()

    # 删除 manifest -> 抛 IncrementalIndexError；CLI 非 strict 默认自动回退全量成功
    (idx / "manifest.json").unlink()
    with pytest.raises(IncrementalIndexError):
        update_index(docs, tmp_path / "up", idx, embedder=spy)

    # CLI 测试：在默认目录上打桩 update_index 抛错、build_full_index 返回报告
    import scripts.build_index as bi

    called = {"full": 0}

    def fake_full(*a, **k):
        called["full"] += 1
        return {
            "mode": "full",
            "n_chunks_after": 10,
            "added_sources": [],
            "modified_sources": [],
            "deleted_sources": [],
            "unchanged_sources": [],
            "reused_vector_count": 0,
            "embedded_text_count": 10,
            "model_load_s": 0.1,
            "embed_s": 1.0,
            "total_s": 1.1,
        }

    monkeypatch.setattr(bi, "update_index", lambda *a, **k: (_ for _ in ()).throw(IncrementalIndexError("缺 manifest")))
    monkeypatch.setattr(bi, "build_full_index", fake_full)
    rc = bi.main(["--incremental"])
    assert rc == 0 and called["full"] == 1
    rc_strict = bi.main(["--incremental", "--strict-incremental"])
    assert rc_strict == 2 and called["full"] == 1


# ---------- 2. 两层阈值分工、SIM_THRESHOLD 回退与 RELEVANCE_THRESHOLD 拒答边界 ----------


def _build_toy_store(tmp_path: Path, monkeypatch) -> tuple[VectorStore, SpyEmbedder]:
    """构造 4 个已知余弦的小向量库（dim=4）测试阈值逻辑。"""
    import src.vectorstore as vs_mod

    class FixedQueryEmbedder:
        def __init__(self, q_vec):
            self.q_vec = np.asarray(q_vec, dtype=np.float32)
            self.q_vec /= np.linalg.norm(self.q_vec)

        def embed_query(self, text):
            return self.q_vec

    qe = FixedQueryEmbedder([1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(vs_mod, "get_embedder", lambda: qe)

    idx = tmp_path / "toy_idx"
    store = VectorStore(idx / "vectors.npy", idx / "chunks.json")
    # 4 个候选块：dense 余弦分别约 0.98、0.80、0.50、0.20
    vecs = np.array(
        [
            [1.0, 0.2, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.5, 0.8660254, 0.0, 0.0],
            [0.2, 0.9797959, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    from src.vectorstore import _l2_normalize

    meta = [
        {"id": i, "text": f"块{i}内容", "source": f"doc{i}.md", "page": 0, "chunk_index": i}
        for i in range(4)
    ]
    monkeypatch.setattr(config, "CANDIDATE_POOL", 20)
    monkeypatch.setattr(config, "MMR_ENABLED", False)
    monkeypatch.setattr(config, "RETRIEVAL_STRATEGY", "dense")
    store.build_from_arrays(meta, _l2_normalize(vecs))
    clear_store_cache()
    return store, qe


def test_sim_threshold_filters_and_falls_back_to_candidate_pool(tmp_path: Path, monkeypatch):
    store, _ = _build_toy_store(tmp_path, monkeypatch)

    # SIM_THRESHOLD=0.7：只保留 dense>=0.7 的前两个候选
    hits = store.search("q", k=4, use_rerank=False, sim_threshold=0.7)
    assert len(hits) == 2
    assert all(h["dense"] >= 0.7 for h in hits)

    # SIM_THRESHOLD=0.99：全部候选被过滤 -> 回退取 dense 前 CANDIDATE_POOL（非空，不直接拒答）
    monkeypatch.setattr(config, "CANDIDATE_POOL", 3)
    hits_fb = store.search("q", k=3, use_rerank=False, sim_threshold=0.99)
    assert len(hits_fb) == 3
    assert hits_fb[0]["chunk"]["id"] == 0  # dense 最高者回退排最前


def test_relevance_threshold_boundary_uses_max_dense_not_rerank_or_rrf(tmp_path: Path, monkeypatch):
    store, _ = _build_toy_store(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "RETRIEVAL_STRATEGY", "dense")
    monkeypatch.setattr(config, "MMR_ENABLED", False)
    monkeypatch.setattr(config, "SIM_THRESHOLD", 0.0)

    # 将 toy store 注入 rag 缓存
    import src.rag as rag_mod

    idx_dir = store.vectors_path.parent
    clear_store_cache()
    key_list = list(rag_mod._STORE_CACHE.keys())
    # 直接预置缓存（按 _load_store_cached 的 key 规则）
    v_path, m_path = idx_dir / "vectors.npy", idx_dir / "chunks.json"
    vs, ms = v_path.stat(), m_path.stat()
    key = (str(v_path.resolve()), str(m_path.resolve()), vs.st_mtime_ns, vs.st_size, ms.st_mtime_ns, ms.st_size)
    rag_mod._STORE_CACHE[key] = store

    hits0 = retrieve("q", k=2, index_dir=idx_dir, relevance_threshold=0.0, use_rerank=False)
    assert len(hits0) == 2
    best_dense = max(h["dense"] for h in hits0)

    # 边界：th == best_dense（等于）不拒答（严格 < 才拒答）
    assert retrieve("q", k=2, index_dir=idx_dir, relevance_threshold=best_dense, use_rerank=False) != []
    # 略高于 best_dense -> 返回空触发拒答
    assert retrieve("q", k=2, index_dir=idx_dir, relevance_threshold=best_dense + 1e-6, use_rerank=False) == []
    # th <= 0 关闭硬拒答
    assert retrieve("q", k=2, index_dir=idx_dir, relevance_threshold=0, use_rerank=False) != []

    # 验证拒答信号用 dense 而非 rerank_score：伪造 rerank_score 极低但 dense 高，仍不拒答
    fake_hits = [
        {"score": 0.01, "dense": 0.65, "rerank_score": -99.0, "chunk": {"text": "a", "source": "a.md"}},
        {"score": 0.02, "dense": 0.40, "rerank_score": 99.0, "chunk": {"text": "b", "source": "b.md"}},
    ]
    monkeypatch.setattr(store, "search", lambda *a, **k: fake_hits)
    assert retrieve("q", k=2, index_dir=idx_dir, relevance_threshold=0.5, use_rerank=True) == fake_hits
    assert retrieve("q", k=2, index_dir=idx_dir, relevance_threshold=0.7, use_rerank=True) == []


def test_offline_threshold_sweep_matches_retrieve_decisions(monkeypatch):
    fake_hits = [
        {"score": 0.01, "dense": 0.62, "rerank_score": None, "chunk": {"source": "a.md", "text": "t"}},
    ]

    class FakeStore:
        def search(self, q, k=None, use_rerank=None, sim_threshold=None):
            return fake_hits

    import src.rag as rag_mod

    monkeypatch.setattr(rag_mod, "_load_store_cached", lambda idx: FakeStore())
    from src.thresholds import collect_max_dense_scores, summarize_at_threshold

    qs = [
        {"id": "in1", "question": "库内", "type": "single_hop", "split": "dev"},
        {"id": "ood1", "question": "库外", "type": "out_of_domain", "split": "dev"},
    ]
    # 让两题返回不同 max_dense
    store = FakeStore()

    def smart_search(q, k=None, use_rerank=None, sim_threshold=None):
        if q == "库内":
            return [{"score": 0.02, "dense": 0.52, "chunk": {"source": "a.md", "text": "x"}}]
        return [{"score": 0.01, "dense": 0.33, "chunk": {"source": "b.md", "text": "y"}}]

    monkeypatch.setattr(store, "search", smart_search)
    monkeypatch.setattr(rag_mod, "_load_store_cached", lambda idx: store)

    samples = collect_max_dense_scores(qs)
    for tau in [0.0, 0.30, 0.33, 0.34, 0.52, 0.53]:
        s = summarize_at_threshold(samples, tau)
        r_in = retrieve("库内", k=1, relevance_threshold=tau)
        r_ood = retrieve("ood", k=1, relevance_threshold=tau)
        assert (len(r_in) == 0) == (s["in_false_refused_n"] == 1)
        assert (len(r_ood) == 0) == (s["ood_refused_n"] == 1)


# ---------- 3. tune_threshold 强制 dev 保护、Youden J 平局规则与 CLI ----------


def test_tune_threshold_rejects_test_split_at_api_and_cli(monkeypatch):
    with pytest.raises(TuningSplitError):
        run_dev_tuning([], split="test")
    with pytest.raises(TuningSplitError):
        tune_threshold_fn(split="test")

    # CLI 层必须在加载题目和检索之前就退出（exit code = 2）
    import scripts.tune_threshold as tt

    monkeypatch.setattr(
        tt, "load_questions", lambda: (_ for _ in ()).throw(AssertionError("禁止在拒绝 test 前加载题目"))
    )
    with pytest.raises(SystemExit) as exc_info:
        tune_cli_main(["--split", "test"])
    assert exc_info.value.code == 2


def test_threshold_selection_rule_exact_youden_tiebreaks():
    # 构造三个阈值：
    # t=0.30: TPR=8/10, FRR=1/20 -> J=0.75
    # t=0.40: TPR=9/10, FRR=3/20 -> J=0.75（J 相同，FRR 3/20 > 1/20，不选）
    # t=0.50: TPR=8/10, FRR=1/20 -> J=0.75 且 FRR=1/20 相同 -> 取更小阈值 0.30
    # 另造两组 FRR 不同但 J 相同的验证更低 FRR 优先于更小阈值：
    # t=0.28: J=0.75, FRR=2/20=0.10（若 t=0.30 FRR 更小应选 0.30 而不是更小阈值 0.28）
    # 另用显式数值样例验证最大 Youden J 选择：
    # OOD 10 个（5 个 0.20、5 个 0.40），库内 20 个（1 个 0.25、2 个 0.35、17 个 0.90）
    samples = [
        {"id": f"o{i}", "type": "out_of_domain", "max_dense_raw": v}
        for i, v in enumerate([0.20] * 5 + [0.40] * 5)
    ] + [
        {"id": f"i{i}", "type": "single_hop", "max_dense_raw": v}
        for i, v in enumerate([0.25] + [0.35] * 2 + [0.90] * 17)
    ]
    curve = evaluate_curve(samples, [0.30, 0.38, 0.45])
    # t=0.30: TPR=0.5, FRR=1/20=0.05 -> J=0.45；t=0.38: J=0.5-0.15=0.35；t=0.45: TPR=1.0, FRR=0.15 -> J=0.85
    best = select_best_threshold(curve)
    assert best["threshold"] == 0.45

    # 验证 Fraction 精确 J 平局规则：J 同分 -> 更低 FRR -> 再并列更小阈值
    exact_tie = [
        {"threshold": 0.62, "in_domain_n": 20, "in_false_refused_n": 4, "ood_n": 10, "ood_refused_n": 6},  # J=0.6-0.2=0.4, FRR=0.2
        {"threshold": 0.48, "in_domain_n": 20, "in_false_refused_n": 0, "ood_n": 10, "ood_refused_n": 4},  # J=0.4-0=0.4, FRR=0（应选）
        {"threshold": 0.30, "in_domain_n": 20, "in_false_refused_n": 0, "ood_n": 10, "ood_refused_n": 4},  # J=0.4, FRR=0，阈值更小（应在与 0.48 并列时胜出 -> 0.30）
    ]
    sel_tie = select_best_threshold(exact_tie)
    assert sel_tie["threshold"] == 0.30

    # 若不提供 0.30（更小阈值但 FRR 更高），应选 FRR 更低的 0.48 而非更小阈值 0.20
    exact_tie2 = [
        {"threshold": 0.20, "in_domain_n": 20, "in_false_refused_n": 4, "ood_n": 10, "ood_refused_n": 6},
        {"threshold": 0.48, "in_domain_n": 20, "in_false_refused_n": 0, "ood_n": 10, "ood_refused_n": 4},
    ]
    assert select_best_threshold(exact_tie2)["threshold"] == 0.48
    assert len(default_threshold_grid()) == 31


def test_vectorstore_load_reports_rebuild_guidance_on_corruption(tmp_path: Path):
    store = VectorStore(tmp_path / "vectors.npy", tmp_path / "chunks.json")
    store.build_from_arrays(
        [{"id": 0, "text": "abc", "source": "a.md", "page": 0, "chunk_index": 0}],
        np.ones((1, 4), dtype=np.float32),
    )
    # 人为篡改 chunks.json 使块数与向量行数不一致
    (tmp_path / "chunks.json").write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="全量重建"):
        store.load()
