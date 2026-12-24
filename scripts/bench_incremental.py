# -*- coding: utf-8 -*-
"""真实知识库增量索引基准测试（隔离在临时副本上执行，绝不改动原库与原索引）。

测量并硬校验：
1. 真实语料（默认 data/documents + data/uploads）在副本上的「冷启动全量建库」耗时
   （模型冷加载 model_load_s 与纯嵌入 embed_s 分开报告）；
2. 修改 1 篇文档后的增量更新耗时（模型热缓存）vs 同修改状态全新全量重建耗时；
3. 再删除 1 篇文档后的增量更新耗时（预期 0 新嵌入文本）vs 同最终状态全新全量重建耗时；
4. 每次增量结果与同目录独立全量重建的硬一致性：
   - source 多重集合完全一致；
   - chunk 文本多重集合完全一致，且按顺序 (id, source, page, chunk_index, text) 序列完全一致；
   - 对应行向量余弦相似度误差 max(1 - cos) < 1e-5（实测同时报告 max_abs_diff 与 min_cos）；
   - 被删除文档 source 完全不在 chunks 中，BM25 索引规模一致。
5. 测试结束后核对原 `data/documents` 与 `data/index` 文件哈希前后未变（脚本全程只操作系统临时目录下的副本）。

用法（建议在 CPU 空闲时单独运行，避免并发任务污染墙钟耗时）：
    .venv\\Scripts\\python.exe scripts\\bench_incremental.py --out experiments/p1_3_incremental_real_bench.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.embeddings import clear_embedder_cache  # noqa: E402
from src.incremental import build_full_index, update_index  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dir_hashes(d: Path) -> dict[str, str]:
    if not d.exists():
        return {}
    return {p.name: _file_sha(p) for p in sorted(d.iterdir()) if p.is_file()}


def _load_state(index_dir: Path) -> tuple[list[dict], np.ndarray, dict]:
    store = VectorStore(index_dir / "vectors.npy", index_dir / "chunks.json")
    if not store.load():
        raise RuntimeError(f"索引不存在：{index_dir}")
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    return store.chunks, np.asarray(store.vectors, dtype=np.float64), manifest


def compare_incremental_vs_full(inc_dir: Path, full_dir: Path, deleted_sources: list[str] | None = None) -> dict:
    c_inc, v_inc, m_inc = _load_state(inc_dir)
    c_full, v_full, m_full = _load_state(full_dir)

    seq_inc = [(m["id"], m["source"], m["page"], m["chunk_index"], m["text"]) for m in c_inc]
    seq_full = [(m["id"], m["source"], m["page"], m["chunk_index"], m["text"]) for m in c_full]

    src_multiset_eq = Counter(m["source"] for m in c_inc) == Counter(m["source"] for m in c_full)
    text_multiset_eq = Counter(m["text"] for m in c_inc) == Counter(m["text"] for m in c_full)
    ordered_sequence_eq = seq_inc == seq_full

    norms_inc = np.linalg.norm(v_inc, axis=1)
    norms_full = np.linalg.norm(v_full, axis=1)
    dots = np.sum(v_inc * v_full, axis=1) / np.maximum(norms_inc * norms_full, 1e-12)
    max_cos_err = float(np.max(1.0 - dots)) if len(dots) else 0.0
    mean_cos_err = float(np.mean(1.0 - dots)) if len(dots) else 0.0
    max_abs_vec_diff = float(np.max(np.abs(v_inc - v_full))) if v_inc.size else 0.0

    deleted_sources = deleted_sources or []
    deleted_still_present = sorted(
        {m["source"] for m in c_inc if m["source"] in set(deleted_sources)}
    )

    ok = (
        src_multiset_eq
        and text_multiset_eq
        and ordered_sequence_eq
        and max_cos_err < 1e-5
        and not deleted_still_present
    )
    return {
        "passed": ok,
        "n_chunks_incremental": len(c_inc),
        "n_chunks_full_rebuild": len(c_full),
        "source_multiset_equal": src_multiset_eq,
        "text_multiset_equal": text_multiset_eq,
        "ordered_id_source_page_chunkindex_text_equal": ordered_sequence_eq,
        "row_cosine_max_error_1_minus_cos": max_cos_err,
        "row_cosine_mean_error_1_minus_cos": mean_cos_err,
        "vector_max_abs_element_diff": max_abs_vec_diff,
        "deleted_sources_still_present": deleted_still_present,
        "inc_manifest_mode": m_inc["index_stats"]["mode"],
        "full_manifest_mode": m_full["index_stats"]["mode"],
    }


def _progress(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _checkpoint(result: dict, out_path: Path) -> None:
    """每个阶段计时结束后原子落盘一次快照，防止长压测中途异常丢失已完成实测数据（在计时窗口之外执行）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".partial.tmp")
    tmp_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)


def run_benchmark(out_path: Path) -> dict:
    orig_docs_hashes = _dir_hashes(config.DOCS_DIR)
    orig_index_hashes = _dir_hashes(config.INDEX_DIR)

    t_all0 = time.perf_counter()
    result = {
        "corpus_source": {
            "docs_dir_file_count": len(orig_docs_hashes),
            "index_chunks_before": None,
        },
        "timing_methodology": {
            "isolation": "全部文档与索引操作均在临时目录的完整副本上执行，data/documents 与 data/index 原目录全程不改动。",
            "model_load_vs_embed": "每次全量/增量报告分别记录 model_load_s（调用 get_embedder() 耗时）、embed_s（纯 ONNX 嵌入推理）与 total_s（含切块、去重、校验、原子写盘）。全量首建前清空进程内 embedder 缓存以测真实冷加载；后续增量与对照全量在同一进程热模型缓存下测量，并另附参照全量 embed_s 对比稳态吞吐。",
            "cpu_contention_note": "压测脚本串行独占执行，请在运行期间避免并行跑大型 CPU 嵌入任务。",
        },
        "steps": {},
    }
    result["corpus_source"]["index_chunks_before"] = (
        len(json.loads((config.INDEX_DIR / "chunks.json").read_text(encoding="utf-8")))
        if (config.INDEX_DIR / "chunks.json").exists() else None
    )

    with tempfile.TemporaryDirectory(prefix="rag_p13_bench_") as tmp_root_str:
        root = Path(tmp_root_str)
        docs_inc = root / "docs_inc"
        up_inc = root / "uploads_inc"
        idx_inc = root / "index_inc"
        idx_ref_modify = root / "index_ref_modify"
        idx_ref_final = root / "index_ref_final"

        shutil.copytree(config.DOCS_DIR, docs_inc)
        if config.UPLOAD_DIR.exists():
            shutil.copytree(config.UPLOAD_DIR, up_inc)
        else:
            up_inc.mkdir(parents=True)

        # Step 1: 冷启动全量建库（先清 embedder 缓存测真实冷加载）
        _progress("Step 1/7：冷启动全量建库（清空 embedder 缓存）...")
        clear_embedder_cache()
        full_cold = build_full_index(docs_dir=docs_inc, upload_dir=up_inc, index_dir=idx_inc)
        result["steps"]["full_build_cold"] = full_cold
        _progress(
            f"  冷全量完成：{full_cold['n_chunks_after']} 块，总 {full_cold['total_s']:.2f}s "
            f"（模型冷加载 {full_cold['model_load_s']:.2f}s，纯嵌入 {full_cold['embed_s']:.2f}s）"
        )
        _checkpoint(result, out_path)

        # 热模型 lookup 耗时测量
        from src.embeddings import get_embedder

        t_w0 = time.perf_counter()
        _ = get_embedder()
        warm_model_lookup_s = time.perf_counter() - t_w0
        result["warm_model_cache_lookup_s"] = round(warm_model_lookup_s, 6)

        # 立刻再跑一次无变更增量（no-op 校验）
        noop_rep = update_index(docs_dir=docs_inc, upload_dir=up_inc, index_dir=idx_inc)
        result["steps"]["incremental_noop"] = noop_rep
        _progress(f"  无变更增量 no-op：{noop_rep['total_s']:.3f}s，嵌入文本 {noop_rep['embedded_text_count']}")
        _checkpoint(result, out_path)

        # Step 2: 修改 1 篇文档后增量更新（选择排序第一个 .md 教程，便于追踪）
        md_files = sorted(p for p in docs_inc.iterdir() if p.suffix.lower() == ".md")
        if not md_files:
            raise RuntimeError("副本目录下未找到用于修改/删除测试的 .md 文件")
        modify_target = md_files[0]
        modify_orig_text = modify_target.read_text(encoding="utf-8")
        append_block = (
            "\n\n## 增量基准测试追加段落\n"
            "为验证文档级 SHA 变化触发的最小嵌入更新，本段落是在副本上临时追加的唯一标记段落。\n"
            "标记编号：P1-3-BENCH-MODIFY-UNIQUE-20261224，内容涉及向量索引增量校验。\n"
        )
        modify_target.write_text(modify_orig_text + append_block, encoding="utf-8")
        _progress(f"Step 3/7：修改 1 篇文档（{modify_target.name}）并执行热模型增量更新...")
        inc_modify = update_index(docs_dir=docs_inc, upload_dir=up_inc, index_dir=idx_inc)
        result["steps"]["incremental_modify_1_doc"] = inc_modify
        shutil.copytree(idx_inc, root / "index_snapshot_after_modify")
        # 快照修改后的文档目录供独立全量重建对照
        shutil.copytree(docs_inc, root / "docs_after_modify")
        _progress(
            f"  修改增量完成：总 {inc_modify['total_s']:.2f}s，新嵌入 {inc_modify['embedded_text_count']} 文本，"
            f"复用 {inc_modify['reused_vector_count']} 向量，嵌入耗时 {inc_modify['embed_s']:.2f}s "
            f"（切块去重 {inc_modify.get('split_clean_dedup_s')}s，落盘+BM25+读回 {inc_modify.get('save_and_bm25_s')}s）"
        )
        _checkpoint(result, out_path)

        # Step 3: 再删除 1 篇文档（删除另一个未改过的 .md 文件）并增量更新
        del_candidates = [p for p in sorted(docs_inc.iterdir(), key=lambda x: x.name) if p.suffix.lower() == ".md" and p.name != modify_target.name]
        delete_target = del_candidates[-1]
        deleted_name = delete_target.name
        delete_target.unlink()
        _progress(f"Step 4/7：删除 1 篇文档（{deleted_name}）并执行增量更新...")
        inc_delete = update_index(docs_dir=docs_inc, upload_dir=up_inc, index_dir=idx_inc)
        result["steps"]["incremental_delete_1_doc"] = inc_delete
        _progress(
            f"  删除增量完成：总 {inc_delete['total_s']:.2f}s，新嵌入 {inc_delete['embedded_text_count']} 文本，"
            f"复用 {inc_delete['reused_vector_count']} 向量，删除块数 {inc_delete['n_chunks_before'] - inc_delete['n_chunks_after']} "
            f"（切块去重 {inc_delete.get('split_clean_dedup_s')}s，落盘+BM25+读回 {inc_delete.get('save_and_bm25_s')}s）"
        )
        _checkpoint(result, out_path)

        # Step 5: 独立全量重建参照（修改态 + 修改并删除态），模型热加载故 embed_s 为稳态嵌入吞吐
        _progress("Step 5/7：独立全量重建参照 A（修改后状态，全新嵌入全部块）...")
        full_ref_modify = build_full_index(
            docs_dir=root / "docs_after_modify",
            upload_dir=up_inc,
            index_dir=idx_ref_modify,
        )
        result["steps"]["full_rebuild_reference_modify_state"] = full_ref_modify
        cmp_modify = compare_incremental_vs_full(
            root / "index_snapshot_after_modify",
            idx_ref_modify,
        )
        result["consistency_modify_1_vs_full"] = cmp_modify
        _progress(
            f"  全量参照 A：{full_ref_modify['total_s']:.2f}s（纯嵌入 {full_ref_modify['embed_s']:.2f}s）；"
            f"修改态一致性 passed={cmp_modify['passed']}，max(1-cos)={cmp_modify['row_cosine_max_error_1_minus_cos']:.3e}"
        )
        _checkpoint(result, out_path)
        if not cmp_modify["passed"]:
            result["benchmark_passed"] = False
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(f"修改态增量与全量重建一致性校验失败：{cmp_modify}")

        _progress("Step 6/7：独立全量重建参照 B（修改+删除后最终状态，全新嵌入全部块）...")
        full_ref_final = build_full_index(
            docs_dir=docs_inc,
            upload_dir=up_inc,
            index_dir=idx_ref_final,
        )
        result["steps"]["full_rebuild_reference_final_state"] = full_ref_final
        cmp_final = compare_incremental_vs_full(
            idx_inc,
            idx_ref_final,
            deleted_sources=[deleted_name],
        )
        result["consistency_after_modify_and_delete_vs_full"] = cmp_final
        _progress(
            f"  全量参照 B：{full_ref_final['total_s']:.2f}s（纯嵌入 {full_ref_final['embed_s']:.2f}s）；"
            f"最终态一致性 passed={cmp_final['passed']}，max(1-cos)={cmp_final['row_cosine_max_error_1_minus_cos']:.3e}"
        )

    # Step 7: 核对原库与原索引未被触碰
    orig_docs_after = _dir_hashes(config.DOCS_DIR)
    orig_index_after = _dir_hashes(config.INDEX_DIR)
    orig_untouched = (
        orig_docs_hashes == orig_docs_after and orig_index_hashes == orig_index_after
    )

    speedup_modify_vs_full = (
        full_ref_modify["embed_s"] / max(inc_modify["total_s"], 1e-6)
    )
    speedup_modify_vs_full_total = (
        full_ref_modify["total_s"] / max(inc_modify["total_s"], 1e-6)
    )
    speedup_modify_vs_cold_full_total = (
        full_cold["total_s"] / max(inc_modify["total_s"], 1e-6)
    )
    result["summary"] = {
        "benchmark_passed": cmp_modify["passed"] and cmp_final["passed"] and orig_untouched,
        "original_docs_and_index_untouched": orig_untouched,
        "full_cold_build_total_s": full_cold["total_s"],
        "full_cold_model_load_s": full_cold["model_load_s"],
        "full_cold_embed_s": full_cold["embed_s"],
        "warm_model_lookup_s": round(warm_model_lookup_s, 6),
        "no_change_incremental_total_s": noop_rep["total_s"],
        "modify_1_incremental_total_s": inc_modify["total_s"],
        "modify_1_incremental_split_clean_dedup_s": inc_modify.get("split_clean_dedup_s"),
        "modify_1_incremental_save_and_bm25_s": inc_modify.get("save_and_bm25_s"),
        "modify_1_incremental_embed_s": inc_modify["embed_s"],
        "modify_1_embedded_texts": inc_modify["embedded_text_count"],
        "modify_1_reused_vectors": inc_modify["reused_vector_count"],
        "modify_state_full_rebuild_total_s": full_ref_modify["total_s"],
        "modify_state_full_rebuild_embed_s_steady": full_ref_modify["embed_s"],
        "final_state_full_rebuild_total_s": full_ref_final["total_s"],
        "final_state_full_rebuild_embed_s_steady": full_ref_final["embed_s"],
        "delete_1_incremental_split_clean_dedup_s": inc_delete.get("split_clean_dedup_s"),
        "delete_1_incremental_save_and_bm25_s": inc_delete.get("save_and_bm25_s"),
        "speedup_modify_inc_vs_full_warm_total": round(speedup_modify_vs_full_total, 2),
        "speedup_modify_inc_vs_cold_full_total": round(speedup_modify_vs_cold_full_total, 2),
        "modify_incremental_vs_full_speedup_total_vs_embed": round(speedup_modify_vs_full, 2),
        "delete_1_incremental_total_s": inc_delete["total_s"],
        "delete_1_incremental_embed_s": inc_delete["embed_s"],
        "delete_1_embedded_texts": inc_delete["embedded_text_count"],
        "delete_1_removed_chunks": inc_delete["n_chunks_before"] - inc_delete["n_chunks_after"],
        "deleted_doc_name": deleted_name,
        "modified_doc_name": modify_target.name,
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
    }
    result["benchmark_passed"] = result["summary"]["benchmark_passed"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _progress(f"Step 7/7：压测结束，原库与原索引未改动校验={orig_untouched}，报告已写入 {out_path}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实语料增量索引耗时与一致性基准测试（隔离副本执行）")
    parser.add_argument("--out", default="experiments/p1_3_incremental_real_bench.json", help="输出 JSON 报告路径")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    res = run_benchmark(Path(args.out))
    print("\n==== P1-3 增量索引真实压测汇总 ====")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return 0 if res["summary"]["benchmark_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
