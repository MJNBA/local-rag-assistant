"""P1-1：冻结评测集与 dev/test 划分防泄漏单测（预注册 docs/plans/p1.md §1.3.6）。"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from scripts import eval_retrieval

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "data" / "eval" / "questions.jsonl"
MANIFEST_PATH = ROOT / "data" / "eval" / "split_manifest.json"
DOCS_DIR = ROOT / "data" / "documents"

# 修改前原始 46 题 (question, expected_sources, keywords, split) 序列的规范 JSON SHA256
ORIGINAL_46_CANONICAL_SHA256 = (
    "f56e4bd679465cde2a8df1f86587fb42a8f469013f50a0c6800732169e458511"
)


def _load_questions() -> list[dict]:
    return [json.loads(l) for l in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _q_bigrams(text: str) -> set[str]:
    compact = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())
    if len(compact) < 2:
        return {compact}
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


def test_manifest_hash_matches_questions_file():
    raw = QUESTIONS_PATH.read_bytes()
    m = _load_manifest()
    assert hashlib.sha256(raw).hexdigest() == m["questions_sha256"]


def test_original_46_four_fields_immutable():
    rows = _load_questions()
    m = _load_manifest()
    canon = json.dumps(
        [[r["question"], r["expected_sources"], r["keywords"], r["split"]] for r in rows[:46]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    assert digest == ORIGINAL_46_CANONICAL_SHA256
    assert m["original_46_canonical_sha256"] == ORIGINAL_46_CANONICAL_SHA256
    assert [r["id"] for r in rows[:46]] == [f"q-{i:04d}" for i in range(1, 47)]


def test_dev_test_ids_disjoint_and_union_is_all_and_tuning_split_is_dev():
    rows = _load_questions()
    m = _load_manifest()
    all_ids = [r["id"] for r in rows]
    assert len(all_ids) == len(set(all_ids)) == m["total_questions"]
    assert m["total_questions"] >= 100

    dev_set, test_set = set(m["dev_ids"]), set(m["test_ids"])
    assert not (dev_set & test_set)
    assert dev_set | test_set == set(all_ids)
    assert m["tuning_allowed_split"] == "dev"
    assert m["seed"] == 20261224

    # 题内 split 字段与 manifest 列表一一对应
    for r in rows:
        expected_split = "dev" if r["id"] in dev_set else "test"
        assert r["split"] == expected_split


def test_question_targets_keywords_and_ood_fields_valid():
    rows = _load_questions()
    m = _load_manifest()
    disk_names = {p.name for p in DOCS_DIR.iterdir() if p.is_file()}

    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    for label, group in (("dev", dev), ("test", test)):
        in_dom = sum(1 for r in group if r["type"] != "out_of_domain")
        ood = len(group) - in_dom
        assert m["counts"][label] == {"total": len(group), "in_domain": in_dom, "out_of_domain": ood}
        assert ood >= 10  # dev/test 两侧 OOD 均 >= 10

    types_seen = set()
    for r in rows:
        if r["type"] == "out_of_domain":
            assert r["expected_sources"] == []
            assert r["keywords"] == []
        else:
            assert isinstance(r["expected_sources"], list) and len(r["expected_sources"]) >= 1
            for src in r["expected_sources"]:
                assert src in disk_names, f"{r['id']} 的期望来源 {src} 不在 data/documents 中"
            assert isinstance(r["keywords"], list) and len(r["keywords"]) >= 1
        types_seen.add(r["type"])
    assert {"single_hop", "colloquial", "out_of_domain"}.issubset(types_seen)


def test_new_external_documents_do_not_cross_dev_and_test():
    rows = _load_questions()
    sources_manifest = json.loads((DOCS_DIR / "SOURCES.json").read_text(encoding="utf-8"))
    new_sources = {d["source"] for d in sources_manifest["documents"]}
    assert len(new_sources) == 40

    dev_new_src, test_new_src = set(), set()
    for r in rows:
        for src in r["expected_sources"]:
            if src in new_sources:
                (dev_new_src if r["split"] == "dev" else test_new_src).add(src)
    assert not (dev_new_src & test_new_src)
    assert len(dev_new_src) == 20 and len(test_new_src) == 20  # 40 篇新文档全部有新增题覆盖且严格隔离


def test_question_near_duplicate_jaccard_below_threshold():
    rows = _load_questions()
    bgs = [_q_bigrams(r["question"]) for r in rows]
    for i in range(len(bgs)):
        for j in range(i + 1, len(bgs)):
            inter = len(bgs[i] & bgs[j])
            union = len(bgs[i]) + len(bgs[j]) - inter
            sim = inter / union if union else 1.0
            assert sim < 0.75, f"题目近重复：{rows[i]['id']} vs {rows[j]['id']} sim={sim:.3f}"


def test_eval_retrieval_cli_strategy_and_out_with_stubbed_store(tmp_path, monkeypatch):
    # 用内存桩替换 VectorStore，验证 --strategy / --out 参数链路与指标汇总，无需下载 BGE
    class _StubStore:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            return True

        def search(self, query, k=4):
            return [{"chunk": {"source": "20-demo.txt"}, "dense": 0.9, "score": 0.9}]

    fake_q = tmp_path / "q.jsonl"
    fake_q.write_text(
        "\n".join(
            [
                json.dumps({"id": "t1", "question": "q1", "expected_sources": ["20-demo.txt"], "keywords": ["k"], "split": "dev", "type": "single_hop"}, ensure_ascii=False),
                json.dumps({"id": "t2", "question": "q2", "expected_sources": [], "keywords": [], "split": "dev", "type": "out_of_domain"}, ensure_ascii=False),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_retrieval, "EVAL_PATH", fake_q)
    monkeypatch.setattr(eval_retrieval, "VectorStore", _StubStore)

    out_path = tmp_path / "out.json"
    summary = eval_retrieval.evaluate(k=4, split="dev", strategy="dense", out=out_path)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["strategy"] == "dense"
    assert loaded["split"] == "dev"
    assert loaded["n_questions"] == 2 and loaded["n_in_domain"] == 1
    assert summary["hit@k"] == 1.0 and summary["mrr"] == 1.0
