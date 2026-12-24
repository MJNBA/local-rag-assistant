# -*- coding: utf-8 -*-
"""P1-2 单元测试：Reranker 顺序与兼容性、引用定位与越界校验、claim 级 judge 防泄漏与分数绑定。

所有外部模型（嵌入 / Cross-Encoder / LLM judge）全部使用内存桩替换，pytest / CI 不会触发模型下载或联网。
"""
from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from src import config, llm, rag
from src.citations import format_context, map_citations_to_sources, parse_cited_ids, validate_citations
from src.judge import (
    build_faithfulness_messages,
    build_legacy_judge_messages,
    build_relevance_messages,
    compute_faithfulness_from_claims,
    judge_answer,
    write_human_audit_csv,
)
from src.rerank import CrossEncoderReranker, clear_reranker_cache, get_reranker
from src.vectorstore import VectorStore
import scripts.eval_rag as eval_rag
import scripts.eval_retrieval as eval_retrieval


def _make_store(n=8) -> VectorStore:
    """构造 8 个正交/可控向量的内存向量库（不读磁盘）。"""
    store = VectorStore(Path("unused_v.npy"), Path("unused_m.json"))
    # 用正交基向量构造，避免向量检索巧合干扰重排断言
    mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        mat[i, i] = 1.0
    store.vectors = mat
    store.chunks = [
        {"id": i, "text": f"chunk-text-{i}", "source": f"{i}.txt", "page": 1, "chunk_index": i}
        for i in range(n)
    ]
    store._build_bm25()
    return store


def _patch_query_embedder(monkeypatch, vec_index: int = 0):
    class _FakeEmb:
        def embed_query(self, text):
            v = np.zeros(8, dtype=np.float32)
            v[vec_index] = 1.0
            return v

    monkeypatch.setattr("src.vectorstore.get_embedder", lambda: _FakeEmb())


# ---------------------------------------------------------------------------
# 1. Reranker：开关、候选池一致、字段兼容、先 Rerank 后 MMR 顺序
# ---------------------------------------------------------------------------

def test_rerank_disabled_never_calls_reranker_and_keeps_legacy_results(monkeypatch):
    _patch_query_embedder(monkeypatch, vec_index=0)
    store = _make_store(8)
    monkeypatch.setattr(config, "RETRIEVAL_STRATEGY", "dense")
    monkeypatch.setattr(config, "MMR_ENABLED", False)
    monkeypatch.setattr(config, "SIM_THRESHOLD", 0.0)
    monkeypatch.setattr(config, "CANDIDATE_POOL", 8)

    base = store.search("q", k=4, use_rerank=False)
    explicit_cfg = store.search("q", k=4, use_rerank=None)  # 默认 RERANK_ENABLED=False

    assert [h["chunk"]["id"] for h in base] == [h["chunk"]["id"] for h in explicit_cfg]
    for h in base:
        assert h["rerank_score"] is None
        assert "score" in h and "dense" in h and "chunk" in h


def test_rerank_pure_order_and_candidate_pool_identical(monkeypatch):
    _patch_query_embedder(monkeypatch, vec_index=0)
    store = _make_store(8)
    # 构造稠密相似度依次递减：0 号最高，1 号次之……
    store.vectors = np.array([[1.0 - 0.1 * i] + [0.0] * 7 for i in range(8)], dtype=np.float32)
    monkeypatch.setattr(config, "RETRIEVAL_STRATEGY", "dense")
    monkeypatch.setattr(config, "MMR_ENABLED", False)
    monkeypatch.setattr(config, "SIM_THRESHOLD", 0.0)
    monkeypatch.setattr(config, "CANDIDATE_POOL", 5)

    calls = []

    class _FakeReranker:
        def score(self, query, docs):
            calls.append((query, list(docs)))
            # 完全反转候选顺序作为 Cross-Encoder 偏好
            return [float(i) for i in range(len(docs))]

    import src.rerank as rerank_mod
    monkeypatch.setattr(rerank_mod, "get_reranker", lambda model_name=None: _FakeReranker())

    control = store.search("q", k=3, use_rerank=False)
    reranked = store.search("q", k=3, use_rerank=True)

    # 候选池一致性：送入 reranker 的 5 个文档与对照臂 CANDIDATE_POOL 完全一致
    assert len(calls) == 1
    assert len(calls[0][1]) == 5
    assert calls[0][1] == [f"chunk-text-{i}" for i in range(5)]
    # 对照臂前 3 是 0,1,2；Rerank 反序后前 3 应为 4,3,2
    assert [h["chunk"]["id"] for h in control] == [0, 1, 2]
    assert [h["chunk"]["id"] for h in reranked] == [4, 3, 2]
    # score 仍为原召回分数，rerank_score 保存精排分数
    for h in reranked:
        assert h["rerank_score"] is not None
        assert h["score"] > 0


def test_rerank_then_mmr_uses_rerank_scores_for_mmr_relevance(monkeypatch):
    _patch_query_embedder(monkeypatch, vec_index=0)
    store = _make_store(8)
    # 让 dense 相似度排名为 chunk0 > chunk1 > chunk2 > chunk3
    store.vectors = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.8, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.7, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
        [0.0] * 8,
        [0.0] * 8,
        [0.0] * 8,
        [0.0] * 8,
    ], dtype=np.float32)
    store.vectors = store.vectors / np.linalg.norm(store.vectors, axis=1, keepdims=True).clip(min=1e-8)
    monkeypatch.setattr(config, "RETRIEVAL_STRATEGY", "dense")
    monkeypatch.setattr(config, "MMR_ENABLED", True)
    monkeypatch.setattr(config, "MMR_LAMBDA", 0.5)
    monkeypatch.setattr(config, "SIM_THRESHOLD", 0.0)
    monkeypatch.setattr(config, "CANDIDATE_POOL", 4)

    class _FakeReranker:
        def score(self, query, docs):
            # chunk0 召回分最高但 Cross-Encoder 判为低相关；chunk1 召回分第二但精排最高
            mapping = {"chunk-text-0": 0.1, "chunk-text-1": 1.0, "chunk-text-2": 0.9, "chunk-text-3": 0.8}
            return [mapping[d] for d in docs]

    import src.rerank as rerank_mod
    monkeypatch.setattr(rerank_mod, "get_reranker", lambda model_name=None: _FakeReranker())

    control = store.search("q", k=2, use_rerank=False)
    hybrid_mmr = store.search("q", k=2, use_rerank=True)

    # 对照臂 MMR 第一名为 chunk0（召回分最高）；精排后 MMR 第一名变为 chunk1（rerank 分 1.0 最高）
    # 证明 MMR 在 Rerank 之后运行且相关性项确实使用了 rerank 分数，而不是 RRF/dense 分数。
    assert control[0]["chunk"]["id"] == 0
    assert hybrid_mmr[0]["chunk"]["id"] == 1


def test_get_reranker_cache_and_score_length_guard(monkeypatch):
    clear_reranker_cache()
    r1 = get_reranker("fake-model-A")
    r2 = get_reranker("fake-model-A")
    assert r1 is r2
    clear_reranker_cache()
    r3 = get_reranker("fake-model-A")
    assert r3 is not r1

    class _FakeOnnxCE:
        def rerank(self, q, docs, batch_size=8):
            # 少返回一个分数，触发数量校验异常
            for x in list(docs)[:-1]:
                yield 0.5

    cr = CrossEncoderReranker(model_name="fake-model-A", batch_size=4)
    cr._model = _FakeOnnxCE()
    assert cr.score("q", []) == []
    with pytest.raises(RuntimeError):
        cr.score("q", ["a", "b", "c"])
    clear_reranker_cache()


def test_reranker_passes_threads_and_batch_size_to_onnx(monkeypatch):
    import fastembed.rerank.cross_encoder as ce_mod

    captured = {}

    class _FakeTextCrossEncoder:
        def __init__(self, model_name, threads=None, lazy_load=True, **kwargs):
            captured["model_name"] = model_name
            captured["threads"] = threads
            captured["lazy_load"] = lazy_load

        def rerank(self, query, docs, batch_size=64):
            captured["batch_size"] = batch_size
            captured["n_docs"] = len(docs)
            return [0.9 for _ in docs]

    monkeypatch.setattr(ce_mod, "TextCrossEncoder", _FakeTextCrossEncoder)
    cr = CrossEncoderReranker(model_name="fake-reranker", batch_size=2, threads=3)
    out = cr.score("q", ["d1", "d2", "d3"])
    assert out == [0.9, 0.9, 0.9]
    assert captured == {
        "model_name": "fake-reranker",
        "threads": 3,
        "lazy_load": False,
        "batch_size": 2,
        "n_docs": 3,
    }


def test_eval_retrieval_rerank_flag_with_stub_store(tmp_path, monkeypatch):
    class _StubStore:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            return True

        def search(self, query, k=4, use_rerank=None):
            # 开 rerank 时返回期望来源，关 rerank 时返回无关来源
            src = "target.txt" if use_rerank else "other.txt"
            return [{"chunk": {"source": src}, "dense": 0.9, "score": 0.9, "rerank_score": 1.0 if use_rerank else None}]

    fake_q = tmp_path / "q.jsonl"
    fake_q.write_text(
        json.dumps({"id": "t1", "question": "q1", "expected_sources": ["target.txt"], "keywords": ["a"], "split": "test", "type": "single_hop"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_retrieval, "EVAL_PATH", fake_q)
    monkeypatch.setattr(eval_retrieval, "VectorStore", _StubStore)
    monkeypatch.setattr(config, "MMR_ENABLED", True)

    s0 = eval_retrieval.evaluate(k=4, split="test", strategy="hybrid", out=tmp_path / "s0.json", rerank=False)
    s1 = eval_retrieval.evaluate(k=4, split="test", strategy="hybrid", out=tmp_path / "s1.json", rerank=True)
    assert s0["hit@k"] == 0.0 and s0["rerank_enabled"] is False
    assert s1["hit@k"] == 1.0 and s1["rerank_enabled"] is True
    assert s1["rerank_order"] == "rerank_then_mmr"


# ---------------------------------------------------------------------------
# 2. 引用定位：解析、越界校验、片段映射、旧格式兼容与 rag.query 兼容
# ---------------------------------------------------------------------------

def test_citation_context_format_legacy_vs_numbered():
    hits = [
        {"chunk": {"source": "a.txt", "text": "内容甲", "chunk_index": 0}},
        {"chunk": {"source": "b.txt", "text": "内容乙", "chunk_index": 1}},
    ]
    assert format_context(hits, numbered=False) == "[来源 a.txt] 内容甲\n\n[来源 b.txt] 内容乙"
    numbered = format_context(hits, numbered=True)
    assert numbered.startswith("[1] （来源：a.txt）\n内容甲")
    assert "\n\n[2] （来源：b.txt）\n内容乙" in numbered


def test_citation_parse_validate_and_mapping_boundaries():
    assert parse_cited_ids("见[1]与[2, 3]，另见[2，4]。") == [1, 2, 3, 4]
    # 文献/论文编号复述不算上下文引用（q-0047 实测误报回归测试）
    assert parse_cited_ids("文献[67]为了避免模型泄露，引入了一个监管者来共同托管模型 [3]。另见论文[12]。") == [3]
    assert validate_citations("文献[67]引入了监管者[3]。", n_sources=4)["is_valid"] is True

    v1 = validate_citations("结论甲[1]，结论乙[1, 3]。", n_sources=3)
    assert v1 == {
        "cited_ids": [1, 3],
        "valid_ids": [1, 3],
        "invalid_ids": [],
        "is_valid": True,
        "has_citation": True,
    }

    v2 = validate_citations("编号越界[0][4]，部分合法[2，99]。", n_sources=3)
    assert v2["cited_ids"] == [0, 4, 2, 99]
    assert v2["invalid_ids"] == [0, 4, 99]
    assert v2["valid_ids"] == [2]
    assert v2["is_valid"] is False and v2["has_citation"] is True

    v_empty = validate_citations("资料中未找到相关内容。", n_sources=4)
    assert v_empty["is_valid"] is True and v_empty["has_citation"] is False

    hits = [
        {"chunk": {"source": f"s{i}.txt", "chunk_index": i, "text": f"文本{i}" * 50}}
        for i in range(1, 4)
    ]
    mapped = map_citations_to_sources("引用[3]和越界[99]以及[1]。", hits, max_quote_chars=12)
    assert [m["citation_id"] for m in mapped] == [3, 1]
    assert [m["source"] for m in mapped] == ["s3.txt", "s1.txt"]
    assert mapped[0]["quote"] == hits[2]["chunk"]["text"][:12]


def test_llm_prompt_switch_and_rag_query_backward_compatibility(monkeypatch):
    m0 = llm._build_messages("CTX", "Q", use_citations=False)
    m1 = llm._build_messages("CTX", "Q", use_citations=True)
    assert m0[0]["content"] == llm.SYSTEM_PROMPT
    assert "[1]" in m1[0]["content"] and "引用编号" in m1[0]["content"]

    fake_hits = [
        {"chunk": {"source": "a.txt", "text": "甲内容", "chunk_index": 0}, "dense": 0.8, "score": 0.5},
        {"chunk": {"source": "b.txt", "text": "乙内容", "chunk_index": 1}, "dense": 0.7, "score": 0.4},
    ]
    monkeypatch.setattr(rag, "retrieve", lambda *a, **kw: fake_hits)

    captured = {}

    class _FakeLLM:
        def generate(self, context, question, use_citations=None):
            captured["context"] = context
            captured["uc"] = use_citations
            return "根据资料可得结论[1]，另有补充[5]。"

    monkeypatch.setattr(rag, "get_llm", lambda: _FakeLLM())
    d = rag.query_detail("测试问题", use_citations=True)
    assert captured["uc"] is True and "[1]" in captured["context"]
    assert d["citation_check"]["is_valid"] is False and d["citation_check"]["invalid_ids"] == [5]
    assert len(d["cited_sources"]) == 1 and d["cited_sources"][0]["source"] == "a.txt"

    ans, hits = rag.query("测试问题")
    assert isinstance(ans, str) and isinstance(hits, list) and len(hits) == 2

    monkeypatch.setattr(rag, "retrieve", lambda *a, **kw: [])
    ans_empty, hits_empty = rag.query("测试问题")
    assert ans_empty == "未在知识库中找到相关内容，请换个问题试试。" and hits_empty == []


# ---------------------------------------------------------------------------
# 3. Judge 去泄漏：faithfulness 不含问题，relevance 不含参考资料，分数绑定主张比例
# ---------------------------------------------------------------------------

def test_faithfulness_judge_has_no_question_leakage_and_relevance_has_no_context():
    sig = inspect.signature(build_faithfulness_messages)
    assert list(sig.parameters.keys()) == ["context", "answer"]

    q_marker = "SECRET_QUESTION_PREMISE_99213"
    a_marker = "ANSWER_CLAIM_XYZ"
    ctx_marker = "参考资料原文片段ALPHA"

    f_msgs = build_faithfulness_messages(ctx_marker, a_marker)
    f_full = "\n".join(m["content"] for m in f_msgs)
    assert ctx_marker in f_full and a_marker in f_full
    assert q_marker not in f_full and "用户问题" not in f_full and "【用户问题】" not in f_full

    r_msgs = build_relevance_messages(q_marker, a_marker)
    r_full = "\n".join(m["content"] for m in r_msgs)
    assert q_marker in r_full and a_marker in r_full
    assert ctx_marker not in r_full  # relevance 不给参考资料，防止 judge 对着原文直接打分

    legacy_full = "\n".join(m["content"] for m in build_legacy_judge_messages(q_marker, ctx_marker, a_marker))
    assert q_marker in legacy_full and ctx_marker in legacy_full and a_marker in legacy_full


def test_faithfulness_score_strictly_bound_to_unsupported_claim_ratio():
    m_all = compute_faithfulness_from_claims(["a", "b"], [])
    assert m_all["unsupported_claim_ratio"] == 0.0 and m_all["faithfulness"] == 5.0
    assert m_all["no_factual_claims"] is False

    m_q = compute_faithfulness_from_claims(["a"], ["b", "c", "d"])
    assert m_q["unsupported_claim_ratio"] == 0.75 and m_q["faithfulness"] == 2.0

    m_none_sup = compute_faithfulness_from_claims([], ["x"])
    assert m_none_sup["unsupported_claim_ratio"] == 1.0 and m_none_sup["faithfulness"] == 1.0

    m_refusal = compute_faithfulness_from_claims([], [])
    assert m_refusal["no_factual_claims"] is True and m_refusal["unsupported_claim_ratio"] is None
    assert m_refusal["faithfulness"] == 5.0


def test_judge_answer_claim_mode_calls_twice_with_separated_inputs():
    class _RecordingLLM:
        def __init__(self):
            self.prompts = []

        def chat(self, messages, temperature=0.2):
            self.prompts.append(messages)
            if len(self.prompts) == 1:
                return '```json\n{"relevance": 4, "reason": "基本回应"}\n```'
            return '{"supported_claims": ["事实1", "事实2"], "unsupported_claims": ["编造1", "编造2"]}'

    llm_obj = _RecordingLLM()
    q = "用户问题唯一标识Q99"
    ctx = "参考上下文唯一标识C88"
    ans = "模型回答内容A77"

    res = judge_answer(llm_obj, q, ctx, ans, mode="claim")
    assert len(llm_obj.prompts) == 2  # 独立两次调用，绝不混在一个 prompt
    p1 = json.dumps(llm_obj.prompts[0], ensure_ascii=False)
    p2 = json.dumps(llm_obj.prompts[1], ensure_ascii=False)
    assert q in p1 and ctx not in p1
    assert ctx in p2 and ans in p2 and q not in p2

    assert res["relevance"] == 4
    assert res["faithfulness"] == 3.0  # 2 支撑 + 2 未支撑 -> 支撑率 0.5 -> 1 + 4*0.5 = 3.0
    assert res["unsupported_claim_ratio"] == 0.5
    assert res["unsupported_claims"] == ["编造1", "编造2"]


def test_human_audit_csv_template_and_labeled_example_rows(tmp_path):
    rows = [
        {
            "id": "q-1", "type": "single_hop", "question": "问题一", "answer": "答案一[1]",
            "cited_ids": [1], "invalid_citation_ids": [], "citation_valid": True, "has_citation": True,
            "cited_sources": [{"citation_id": 1, "source": "a.txt", "chunk_index": 0, "quote": "原文片段一"}],
            "supported_claims": ["事实1"], "unsupported_claims": [], "unsupported_claim_ratio": 0.0,
            "faithfulness": 5.0, "relevance": 5,
        },
        {
            "id": "q-2", "type": "single_hop", "question": "问题二", "answer": "答案二[9]",
            "cited_ids": [9], "invalid_citation_ids": [9], "citation_valid": False, "has_citation": False,
            "cited_sources": [], "supported_claims": [], "unsupported_claims": ["未支撑点"],
            "unsupported_claim_ratio": 1.0, "faithfulness": 1.0, "relevance": 2,
        },
    ]
    csv_path = tmp_path / "audit.csv"
    write_human_audit_csv(
        rows,
        csv_path,
        review_examples=[{"row": rows[0], "human_verdict": "supported", "human_note": "已对照引用片段核实"}],
    )
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        read_rows = list(csv.DictReader(f))
    assert len(read_rows) == 3  # 2 留空模板 + 1 示例行
    for r in read_rows[:2]:
        assert r["人工判定（supported / partially_supported / unsupported / wrong_citation）"] == ""
        assert r["人工备注"] == ""
        assert "留空" in r["记录来源"]
    assert read_rows[2]["人工判定（supported / partially_supported / unsupported / wrong_citation）"] == "supported"
    assert "非第三方盲标" in read_rows[2]["记录来源"]
    assert read_rows[1]["引用编号是否合法"] == "否"


def test_eval_rag_summary_and_csv_with_stubbed_pipeline(tmp_path, monkeypatch):
    fake_q = tmp_path / "q.jsonl"
    fake_q.write_text(
        "\n".join([
            json.dumps({"id": "q1", "question": "问题1", "expected_sources": ["a.txt"], "keywords": ["甲"], "split": "test", "type": "single_hop"}, ensure_ascii=False),
            json.dumps({"id": "q2", "question": "问题2", "expected_sources": [], "keywords": [], "split": "test", "type": "out_of_domain"}, ensure_ascii=False),
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_rag, "EVAL_PATH", fake_q)
    monkeypatch.setattr(config, "LLM_ENABLED", False)

    def _fake_detail(question, use_citations=None, use_rerank=None):
        if question == "问题2":
            return {
                "answer": "资料中未找到相关内容。", "hits": [], "context": "",
                "citation_check": validate_citations("资料中未找到相关内容。", 0), "cited_sources": [],
            }
        ans = "答案包含甲[1]"
        return {
            "answer": ans,
            "hits": [{"chunk": {"source": "a.txt", "text": "甲是答案", "chunk_index": 0}}],
            "context": "[1] 甲是答案",
            "citation_check": validate_citations(ans, 1),
            "cited_sources": [{"citation_id": 1, "source": "a.txt", "chunk_index": 0, "quote": "甲是答案"}],
        }

    monkeypatch.setattr(eval_rag, "query_detail", _fake_detail)
    s = eval_rag.evaluate(
        split="test",
        max_judge=0,
        out=tmp_path / "sum.json",
        review_out=tmp_path / "rev.jsonl",
        rerank=False,
        use_citations=True,
        judge_mode="claim",
    )
    assert s["keyword_coverage"] == 1.0
    assert s["refusal_rate"] == 1.0
    assert s["in_domain_citation_valid_rate"] == 1.0
    assert s["in_domain_nonrefusal_citation_presence_rate"] == 1.0
    assert s["audit_csv_filename"] == "sum_human_audit.csv"
    derived_csv = tmp_path / "sum_human_audit.csv"
    assert derived_csv.exists()
