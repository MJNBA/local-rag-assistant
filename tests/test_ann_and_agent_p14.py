# -*- coding: utf-8 -*-
"""P1-4 单元测试：ANN 异常降级/指标规则 + Agent trace/usage/history 有界 + Agent 评测规则与防泄漏。

全部测试离线运行：不下载模型、不联网、不触碰真实 data/index（除显式只读校验任务集 JSON 外）。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src import agent as agent_mod
from src import ann as ann_mod
from src import config
from src import rag as rag_mod
from src import vectorstore as vs_mod
from src.loader import Document
from src.splitter import split_documents
from src.vectorstore import VectorStore

ROOT = Path(__file__).resolve().parent.parent


def _load_eval_agent_module():
    spec = importlib.util.spec_from_file_location("eval_agent_p14", ROOT / "scripts" / "eval_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_agent = _load_eval_agent_module()


# ================= 1. 向量库与 FAISS 异常降级（禁止静默返回空结果） =================

def test_unloaded_vectorstore_search_raises_not_empty():
    store = VectorStore(Path("nonexistent_x/vectors.npy"), Path("nonexistent_x/chunks.json"))
    with pytest.raises(RuntimeError, match="尚未加载"):
        store.search("query")


def test_missing_index_retrieve_raises_explicit_guidance(tmp_path, monkeypatch):
    rag_mod.clear_store_cache()
    try:
        with pytest.raises(FileNotFoundError, match="build_index"):
            rag_mod.retrieve("任意问题", index_dir=tmp_path)
    finally:
        rag_mod.clear_store_cache()


def test_corrupted_index_retrieve_raises_rebuild_guidance(tmp_path, monkeypatch):
    rag_mod.clear_store_cache()
    try:
        # 1) 二进制损坏的 vectors.npy
        (tmp_path / "vectors.npy").write_bytes(b"corrupted-npy-not-valid\x00\xff")
        (tmp_path / "chunks.json").write_text(json.dumps([{"id": 0, "text": "abc", "source": "a.md", "page": 1, "chunk_index": 0}]), encoding="utf-8")
        with pytest.raises(RuntimeError, match="重建索引|build_index"):
            rag_mod.retrieve("任意问题", index_dir=tmp_path)

        # 2) 合法向量但行数与 chunks 不一致
        rag_mod.clear_store_cache()
        np.save(tmp_path / "vectors.npy", np.ones((5, 16), dtype=np.float32))
        with pytest.raises(RuntimeError, match="重建索引|build_index"):
            rag_mod.retrieve("任意问题", index_dir=tmp_path)
    finally:
        rag_mod.clear_store_cache()


def test_faiss_load_missing_and_corrupted_raise_with_guidance(tmp_path):
    pytest.importorskip("faiss")
    missing = tmp_path / "missing.faiss"
    with pytest.raises(FileNotFoundError, match="bench_ann.py"):
        ann_mod.load_faiss_index(missing)

    bad = tmp_path / "bad.faiss"
    bad.write_bytes(b"this is not a valid faiss binary index payload")
    with pytest.raises(RuntimeError, match="重建索引"):
        ann_mod.load_faiss_index(bad)


def test_faiss_save_and_load_validates_ntotal_and_dim(tmp_path):
    pytest.importorskip("faiss")
    rng = np.random.RandomState(7)
    vecs = ann_mod._l2_normalize(rng.randn(64, 32).astype(np.float32))
    idx, stats = ann_mod.build_faiss_index(vecs, kind="flat_ip")
    p = tmp_path / "flat.faiss"
    size_bytes = ann_mod.save_faiss_index(idx, p)
    assert size_bytes > 0 and stats["kind"] == "flat_ip"

    loaded = ann_mod.load_faiss_index(p, expected_ntotal=64, expected_dim=32)
    assert loaded.ntotal == 64

    with pytest.raises(RuntimeError, match="重建索引"):
        ann_mod.load_faiss_index(p, expected_ntotal=99)
    with pytest.raises(RuntimeError, match="重建索引"):
        ann_mod.load_faiss_index(p, expected_ntotal=64, expected_dim=16)


def test_ivfflat_nprobe_tradeoff_recall_non_decreasing_on_toy():
    pytest.importorskip("faiss")
    rng = np.random.RandomState(123)
    vecs = ann_mod._l2_normalize(rng.randn(3000, 48).astype(np.float32))
    q = ann_mod._l2_normalize(rng.randn(30, 48).astype(np.float32))
    gt = [ann_mod.numpy_brute_search_one(q[i], vecs, k=10) for i in range(30)]
    recalls = []
    for np_val in (1, 16, 64):  # nlist=64 时 nprobe=64 即搜索全部簇（精确）
        idx, st = ann_mod.build_faiss_index(vecs, kind="ivfflat", nlist=64, nprobe=np_val)
        got = [[int(x) for x in idx.search(q[i].reshape(1, -1), 10)[1][0]] for i in range(30)]
        recalls.append(ann_mod.recall_at_k_mean(got, gt, k=10))
    assert recalls[2] == pytest.approx(1.0, abs=1e-6)
    assert recalls[0] <= recalls[1] + 1e-6


# ================= 2. ANN Recall、采样独立性与切块参数扩展 =================

def test_recall_at_k_exact_overlap_definition():
    got = [[1, 2], [9, 8]]
    gt = [[1, 2], [7, 6]]
    assert ann_mod.recall_at_k_mean(got, gt, k=2) == pytest.approx(0.5)
    got2 = [[2, 9], [9, 8]]
    # got2[0] 与 gt[0] 只重叠 {2} -> 1/2 = 0.5；got2[1] 重叠 0 -> 均值 0.25
    assert ann_mod.recall_at_k_mean(got2, gt, k=2) == pytest.approx(0.25)


def test_numpy_brute_matches_cosine_topk_deterministic():
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [-1.0, 0.0]], dtype=np.float32)
    vecs = ann_mod._l2_normalize(vecs)
    q = np.array([0.9, 0.1], dtype=np.float32)
    q = q / np.linalg.norm(q)
    ids = ann_mod.numpy_brute_search_one(q, vecs, k=2)
    assert ids == [0, 2]


def test_sample_ann_queries_uses_only_dev_and_doc_sentences(tmp_path):
    qdir = tmp_path / "eval"
    qdir.mkdir()
    qfile = qdir / "questions.jsonl"
    rows = []
    for i in range(12):
        rows.append({"id": f"d{i}", "split": "dev", "question": f"这是第{i}号开发集问题内容？"})
    for i in range(12):
        rows.append({"id": f"t{i}", "split": "test", "question": f"TEST_ONLY_MARKER 第{i}号测试集问题？"})
    qfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    ddir = tmp_path / "docs"
    ddir.mkdir()
    # 构造若干长度在 18~90 之间的独立中文句子供抽取
    lines = [f"这是编号为{i}的真实知识库句子，用于验证采样来源不碰测试集。" for i in range(30)]
    (ddir / "a.md").write_text("\n".join(lines), encoding="utf-8")
    udir = tmp_path / "uploads"
    udir.mkdir()

    qs1 = ann_mod.sample_ann_queries(n_total=10, n_from_dev=4, seed=42, docs_dir=ddir, upload_dir=udir, questions_path=qfile)
    qs2 = ann_mod.sample_ann_queries(n_total=10, n_from_dev=4, seed=42, docs_dir=ddir, upload_dir=udir, questions_path=qfile)
    assert len(qs1) == 10 and qs1 == qs2
    assert sum(1 for q in qs1 if q["origin"] == "dev_question") == 4
    assert sum(1 for q in qs1 if q["origin"] == "doc_sentence") == 6
    for q in qs1:
        assert "TEST_ONLY_MARKER" not in q["text"]


def test_split_documents_optional_size_backward_compatible(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 120)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 20)
    docs = [Document(text="段落一内容。" * 50, source="t.md")]
    default_chunks = split_documents(docs)
    explicit_same = split_documents(docs, chunk_size=120, chunk_overlap=20)
    assert [c.text for c in default_chunks] == [c.text for c in explicit_same]
    fine = split_documents(docs, chunk_size=50, chunk_overlap=10)
    assert len(fine) > len(default_chunks)
    assert max(len(c.text) for c in fine) <= 50


# ================= 3. LLM token usage 统计（保持返回签名不变） =================

class _FakeResp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


def test_llm_usage_accumulation_and_signature(monkeypatch):
    from src import llm as llm_mod

    payloads = [
        _FakeResp(200, {
            "choices": [{"message": {"role": "assistant", "content": "你好"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_cache_hit_tokens": 80, "prompt_cache_miss_tokens": 20},
        }),
        _FakeResp(200, {
            "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "current_time", "arguments": "{}"}}]}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50},
        }),
        _FakeResp(200, {
            "choices": [{"message": {"role": "assistant", "content": "无usage返回"}}],
            "usage": None,
        }),
    ]
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **kw: payloads.pop(0))

    llm = llm_mod.OpenAICompatLLM("https://api.deepseek.com/v1", "dummy-key", "deepseek-chat")
    out1 = llm.chat([{"role": "user", "content": "hi"}])
    out2 = llm.chat_with_tools([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "current_time", "parameters": {}}}])
    out3 = llm.chat([{"role": "user", "content": "hi again"}])

    assert isinstance(out1, str) and out1 == "你好"
    assert isinstance(out2, dict) and out2.get("tool_calls")
    assert out3 == "无usage返回"
    assert llm.total_usage["prompt_tokens"] == 150
    assert llm.total_usage["completion_tokens"] == 30
    assert llm.total_usage["total_tokens"] == 180
    assert llm.total_usage["requests"] == 3
    assert llm.total_usage["prompt_cache_hit_tokens"] == 80
    assert llm.total_usage["prompt_cache_miss_tokens"] == 70

    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **kw: _FakeResp(402, {"error": {"message": "Insufficient Balance"}}))
    with pytest.raises(RuntimeError, match="402"):
        llm.chat([{"role": "user", "content": "x"}])
    assert llm.total_usage["failed_requests"] == 1
    assert llm.total_usage["total_tokens"] == 180  # 失败请求不增加 token


# ================= 4. Agent trace args、异常兜底与 history 有界 =================

def test_summarize_args_truncation_and_keys():
    long_q = "检" * 500
    s1 = agent_mod._summarize_args("search_knowledge_base", {"query": long_q})
    assert list(s1.keys()) == ["query"] and len(s1["query"]) == agent_mod.ARGS_PREVIEW_MAX_CHARS
    s2 = agent_mod._summarize_args("calculator", {"expression": "1+" * 200})
    assert s2["expression"] == ("1+" * 200)[:agent_mod.ARGS_PREVIEW_MAX_CHARS]
    assert agent_mod._summarize_args("current_time", {}) == {}
    s3 = agent_mod._summarize_args("unknown_fn", {f"k{i}": "v" * 300 for i in range(10)})
    assert len(s3) == 5 and all(len(v) <= agent_mod.ARGS_PREVIEW_MAX_CHARS for v in s3.values())


def test_agent_tool_exception_caught_and_traced(monkeypatch):
    monkeypatch.setattr(config, "LLM_ENABLED", True)
    monkeypatch.setattr(agent_mod, "run_tool", lambda name, args: (_ for _ in ()).throw(FileNotFoundError("本地索引不存在")))

    class _LLM:
        def __init__(self):
            self.calls = 0

        def chat_with_tools(self, messages, tools, temperature=0.2):
            self.calls += 1
            if self.calls == 1:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "search_knowledge_base", "arguments": json.dumps({"query": "神经网络后门攻击"})}}],
                }
            # 第二次调用时确认 messages 里回传了错误文本的 tool 消息，且 assistant tool_calls 结构干净
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert len(tool_msgs) == 1 and tool_msgs[0]["content"].startswith("错误：FileNotFoundError")
            return {"role": "assistant", "content": "抱歉，检索工具出错，未能查询知识库。", "tool_calls": []}

        def chat(self, messages, temperature=0.2):
            return "兜底回答"

    monkeypatch.setattr(agent_mod, "get_llm", lambda: _LLM())
    a = agent_mod.Agent()
    ans, trace = a.run_turn("讲一讲后门攻击")
    assert ans == "抱歉，检索工具出错，未能查询知识库。"
    assert len(trace) == 1
    assert trace[0]["tool"] == "search_knowledge_base"
    assert trace[0]["args"] == {"query": "神经网络后门攻击"}
    assert trace[0]["args_parse_ok"] is True
    assert trace[0]["ok"] is False
    assert trace[0]["result_preview"].startswith("错误：")


def test_agent_invalid_json_args_and_history_bounded(monkeypatch):
    monkeypatch.setattr(config, "LLM_ENABLED", True)

    def _fake_tool(name, args):
        return "工具正常结果"

    monkeypatch.setattr(agent_mod, "run_tool", _fake_tool)

    class _LLM:
        def __init__(self):
            self.seen_turn_history_lens = []

        def chat_with_tools(self, messages, tools, temperature=0.2):
            non_sys = [m for m in messages if m.get("role") != "system"]
            # 仅当倒数第一条是本轮 user（而非工具回传 tool）时记录进入本轮前的历史长度
            if messages[-1].get("role") == "user":
                self.seen_turn_history_lens.append(len(non_sys) - 1)
            if "触发坏参数" in messages[-1].get("content", "") and messages[-1].get("role") == "user":
                return {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "c_bad", "type": "function", "function": {"name": "calculator", "arguments": "{broken json"}}],
                }
            # 正常时每轮先调一次工具再总结，验证中间 tool 消息不进入跨轮 self.history
            has_tool_result = any(m.get("role") == "tool" for m in messages[-3:])
            if not has_tool_result:
                return {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": f"c_{len(messages)}", "type": "function", "function": {"name": "calculator", "arguments": "{\"expression\": \"1+2\"}"}}],
                }
            return {"role": "assistant", "content": f"本轮答案（基于{len(messages)}条消息）", "tool_calls": []}

        def chat(self, messages, temperature=0.2):
            return "超过最大步数后的总结"

    fake_llm = _LLM()
    monkeypatch.setattr(agent_mod, "get_llm", lambda: fake_llm)
    a = agent_mod.Agent()

    for i in range(1, 21):
        ans, trace = a.run_turn(f"第{i}轮普通问题")
        assert len(a.history) <= agent_mod.MAX_HISTORY_MESSAGES
        assert all(m["role"] in ("user", "assistant") and "tool_calls" not in m for m in a.history)
    assert len(a.history) == 10
    assert a.history[0]["role"] == "user" and a.history[-2] == {"role": "user", "content": "第20轮普通问题"}
    assert fake_llm.seen_turn_history_lens[-1] == 10  # 第20轮发送给模型的历史不超过 10 条

    _, bad_trace = a.run_turn("触发坏参数的题")
    assert bad_trace[0]["args_parse_ok"] is False
    assert bad_trace[0]["args"] == {"expression": ""}


# ================= 5. eval_agent 指标纯函数与防泄漏 =================

def test_extract_last_number_variants():
    assert eval_agent.extract_last_number("先算 100-20=80，最终答案是 80。") == 80.0
    assert eval_agent.extract_last_number("结果是 1,234.5 元。") == 1234.5
    assert eval_agent.extract_last_number("没有数字") is None
    assert eval_agent.extract_last_number("结果约为 -3.25") == -3.25
    assert eval_agent.extract_last_number("例如 60 的话，正确结果是 75") == 75.0


def test_tool_selection_rules_fixed():
    assert eval_agent.tool_selection_ok("exact_set", ["calculator", "calculator"], ["calculator"]) is True
    assert eval_agent.tool_selection_ok("exact_set", ["calculator", "current_time"], ["calculator"]) is False
    assert eval_agent.tool_selection_ok("subset", ["search_knowledge_base", "search_knowledge_base", "calculator"], ["search_knowledge_base", "calculator"]) is True
    assert eval_agent.tool_selection_ok("subset", ["search_knowledge_base"], ["search_knowledge_base", "calculator"]) is False
    assert eval_agent.tool_selection_ok("ood_allowed", [], ["search_knowledge_base"]) is True
    assert eval_agent.tool_selection_ok("ood_allowed", ["search_knowledge_base"], ["search_knowledge_base"]) is True
    assert eval_agent.tool_selection_ok("ood_allowed", ["calculator"], ["search_knowledge_base"]) is False


def test_score_task_all_categories():
    # 纯计算：calculator 报错则即便数字碰巧对上也不算对
    t_calc = {"id": "c1", "category": "pure_calc", "tool_mode": "exact_set", "expected_tools": ["calculator"], "expected_numeric": 1152, "numeric_tol": 1e-2, "expected_keywords": []}
    good = eval_agent.score_task(t_calc, "答案是 1152", [{"tool": "calculator", "ok": True, "args": {"expression": "(128+256)*3"}}])
    assert good["task_success"] is True and good["numeric_ok"] is True
    bad_tool = eval_agent.score_task(t_calc, "答案是 1152", [{"tool": "calculator", "ok": False, "args": {}}])
    assert bad_tool["numeric_ok"] is False and bad_tool["task_success"] is False

    # 多步容差 1e-2：0.0325 vs 0.03 通过，0.05 不通过
    t_ms = {"id": "m1", "category": "multi_step", "tool_mode": "subset", "expected_tools": ["search_knowledge_base", "calculator"], "expected_numeric": 0.0325, "numeric_tol": 1e-2, "expected_keywords": []}
    trace_ms = [{"tool": "search_knowledge_base", "ok": True}, {"tool": "calculator", "ok": True}]
    assert eval_agent.score_task(t_ms, "结果约为 0.03", trace_ms)["numeric_ok"] is True
    assert eval_agent.score_task(t_ms, "结果约为 0.05", trace_ms)["numeric_ok"] is False

    # OOD：允许空工具或只调检索 + 拒答；不拒答则失败
    t_ood = {"id": "o1", "category": "ood_unanswerable", "tool_mode": "ood_allowed", "expected_tools": ["search_knowledge_base"], "expected_numeric": None, "expected_keywords": []}
    assert eval_agent.score_task(t_ood, "未在知识库中找到相关内容。", [])["task_success"] is True
    ood_call = eval_agent.score_task(t_ood, "未找到该信息。", [{"tool": "search_knowledge_base", "ok": True}])
    assert ood_call["task_success"] is True and ood_call["refused"] is True
    assert eval_agent.score_task(t_ood, "显存峰值是 48 GB。", [])["task_success"] is False
    # 开头超过50字符才出现拒答词：主判据 refused=False，诊断 refused_anywhere=True
    late = "这是一个非常长的铺垫用来测试拒答判定只在开头五十个字符生效的规则不会被后面的词误判而前面没有任何拒答词。资料中未找到。"
    late_sc = eval_agent.score_task(t_ood, late, [])
    assert late_sc["refused"] is False and late_sc["refused_anywhere"] is True and late_sc["task_success"] is False

    # time_query：含当前年份且不拒答
    t_time = {"id": "t1", "category": "time_query", "tool_mode": "exact_set", "expected_tools": ["current_time"], "expected_numeric": None, "expected_keywords": []}
    assert eval_agent.score_task(t_time, "现在是 2026 年 12 月 24 日。", [{"tool": "current_time", "ok": True}], current_year=2026)["task_success"] is True


def test_committed_agent_tasks_dataset_schema_and_no_leakage():
    tpath = ROOT / "data" / "eval" / "agent_tasks.jsonl"
    tasks = eval_agent.load_tasks(tpath)
    assert len(tasks) >= 30
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(ids)
    cats = {t["category"] for t in tasks}
    assert cats == {"single_search", "pure_calc", "multi_step", "time_query", "ood_unanswerable"}
    for t in tasks:
        assert t["numeric_tol"] == 1e-2
        assert isinstance(t["turns"], list) and all(isinstance(s, str) and s.strip() for s in t["turns"])
        if t["category"] == "pure_calc":
            assert t["expected_numeric"] is not None and t["tool_mode"] == "exact_set"
        if t["category"] == "single_search":
            assert t["expected_keywords"]
        if t["category"] == "ood_unanswerable":
            assert t["tool_mode"] == "ood_allowed"


def test_run_benchmark_never_passes_expected_answers_to_model(tmp_path, monkeypatch):
    """构造 30 道诱饵题：期望数值设为不可能猜中的特殊值 98765.4321，断言送进模型的 user 消息绝不含它。"""
    secret_num = 98765.4321
    tasks = []
    for i in range(30):
        tasks.append({
            "id": f"x-{i:02d}", "category": "pure_calc", "tool_mode": "exact_set",
            "expected_tools": ["calculator"], "turns": [f"请计算 {i} + 1 是多少"],
            "expected_numeric": secret_num, "expected_keywords": ["SECRET_KEYWORD_NEVER_SEND"],
            "numeric_tol": 1e-2, "gold_evidence_quote": f"SECRET_GOLD_QUOTE_{i}",
        })
    tfile = tmp_path / "tasks.jsonl"
    tfile.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks), encoding="utf-8")

    monkeypatch.setattr(eval_agent, "prepare_deepseek_env", lambda env_file=None: {"llm_model": "fake-test-model"})

    class _FakeLLM:
        def __init__(self):
            self.total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests": 0, "failed_requests": 0}

    received_questions = []
    created_agents = []

    class _FakeAgent:
        def __init__(self):
            self.history = []
            self.llm = _FakeLLM()
            created_agents.append(self)

        def run_turn(self, question, max_steps=4):
            received_questions.append(question)
            self.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": "1"}])
            u = self.llm.total_usage
            u["prompt_tokens"] += 80
            u["completion_tokens"] += 20
            u["total_tokens"] += 100
            u["requests"] += 1
            return "答案是 1", [{"tool": "calculator", "args": {"expression": "1"}, "ok": True}]

    monkeypatch.setattr("src.agent.Agent", _FakeAgent)
    out_json = tmp_path / "summary.json"
    rev_jsonl = tmp_path / "review.jsonl"
    summary = eval_agent.run_benchmark(tfile, out_json, rev_jsonl, sleep_between=0.0, run_tag="unit_fake")
    assert summary["n_tasks"] == 30 and summary["run_tag"] == "unit_fake"
    assert len(received_questions) == 30 and len(created_agents) == 30
    for q in received_questions:
        assert "98765" not in q and "SECRET_" not in q
    # 期望 98765 但模型答 1，应全部如实判失败，绝不伪造满分
    assert summary["metrics"]["task_success_rate"] == 0.0
    # token 按每题 Agent 自身 llm 差值累加：30 题 * 100 = 3000
    assert summary["metrics"]["tokens_total"]["total_tokens"] == 3000
    assert summary["metrics"]["tokens_avg_per_task"]["total_tokens"] == 100.0
    assert summary["metrics"]["usage_reported"] is True
    assert out_json.exists() and len(rev_jsonl.read_text(encoding="utf-8").splitlines()) == 30


def test_agent_reuses_same_llm_instance_for_usage_accumulation(monkeypatch):
    monkeypatch.setattr(config, "LLM_ENABLED", True)
    created_llms = []

    class _LLM:
        def __init__(self):
            self.total_usage = {"total_tokens": 0}
            created_llms.append(self)

        def chat_with_tools(self, messages, tools, temperature=0.2):
            self.total_usage["total_tokens"] += 40
            return {"role": "assistant", "content": "ok", "tool_calls": []}

    monkeypatch.setattr(agent_mod, "get_llm", lambda: _LLM())
    a = agent_mod.Agent()
    for _ in range(3):
        a.run_turn("测试复用")
    assert len(created_llms) == 1  # 一个会话只创建一个客户端
    assert a.llm.total_usage["total_tokens"] == 120
