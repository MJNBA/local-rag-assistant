# -*- coding: utf-8 -*-
"""按源文档原始文件 SHA256 的增量索引更新与全量建库共用装配逻辑。

核心设计（保证「增量索引」与「同目录全量重建」严格一致，同时不重算已有向量）：
1. 文档身份与排序：`origin_key` 为 `documents/<文件名>` 或 `uploads/<文件名>`（区分两目录同名文件），
   文件顺序严格为 `documents` 目录按文件名排序在前、`uploads` 目录按文件名排序在后，与历史全量加载顺序一致。
   `chunks.json` 中保留原有 `source = 文件名`、`page`、`chunk_index` 字段不变（兼容既有评测 ground truth）。
2. 全局去重等价性：`deduplicate_chunks` 是按候选列表顺序的贪心保留（只丢弃、不重排，前序保留块决定后序去留），
   其去留依赖跨文档近重复。若只对改动文档去重、对未变文档直接拼接，跨文档重复块或「前序删除后后续块恢复」
   会导致与全量重建的多重集合不一致。因此对全量与增量都构造**完全相同的候选块序列**
   （`load -> clean -> split` 是纯 CPU 字符串操作，59 篇约 4s，不调用嵌入模型），再统一做全局 `deduplicate_chunks`：
   由此数学上保证增量最终 `kept` 块序列与全量重建的 `kept` 块序列**逐元素完全相同**。
3. 向量复用与最小嵌入量：建库/更新后所有存活 chunk 的文本两两不同（相同文本 Jaccard=1 >= 阈值必被去重），
   因此可用旧索引 `text -> 已归一化向量行` 精确映射复用：凡旧索引已有向量的文本一律直接复用原向量行（0 次模型推理），
   只有「旧索引中不存在的存活新文本」才送入 `embedder.embed`（典型来自新增/修改文档；纯删除且无跨文档去重恢复时
   嵌入文本数为 0）。被删除文档的文本不再出现在 `kept` 中，向量矩阵与 BM25 同步重建，不残留脏数据。
4. 编号重编号规则：`id` 是全局向量矩阵行号，每次写盘都按最终 `kept` 顺序重编号为 `0..N-1`（与 `vectors.npy`
   行下标一一对应，因此 manifest 的 `row_indices` 与 `chunk_ids` 相同但分别显式记录）；`chunk_index` 保持
   splitter 在该页/该文档内的原始切分序号不变（与历史 schema 一致，供跨阶段 `chunk_index` 追溯）。
5. 原子落盘与 manifest 提交标记：`vectors.npy`、`chunks.json`、`manifest.json` 均先写同目录临时文件再
   `os.replace` 替换；`manifest.json` 记录 `vectors.npy` 与 `chunks.json` 的 SHA256 并**最后替换**，增量加载时
   校验这两个哈希与行数，能检测出跨文件替换中途断电/失败造成的不一致并拒绝继续增量（提示全量重建）。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .cleaner import clean_documents, deduplicate_chunks
from .embeddings import get_embedder
from .loader import SUPPORTED_SUFFIXES, load_pdf, load_text
from .splitter import Chunk, split_documents
from .vectorstore import VectorStore, _l2_normalize

MANIFEST_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
DEFAULT_DEDUP_THRESHOLD = 0.92


class IncrementalIndexError(RuntimeError):
    """增量索引无法安全执行（缺 manifest、指纹变化、哈希/行数不一致等）时抛出。"""


@dataclass
class FileEntry:
    key: str          # documents/<name> 或 uploads/<name>
    dir_role: str     # documents 或 uploads
    source: str       # 文件名 path.name（写入 chunks.json 的 source，保持不变）
    path: Path        # 磁盘文件路径（不写入 manifest，避免泄露本机绝对路径）
    sha256: str       # 原始文件字节 SHA256


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current_fingerprint() -> dict[str, Any]:
    """当前切块与嵌入配置指纹；任一变化意味着旧向量或旧切块不可直接复用。"""
    return {
        "embedding_kind": config.EMBEDDING_KIND,
        "embedding_model": (
            config.EMBEDDING_LOCAL_MODEL
            if config.EMBEDDING_KIND == "local"
            else config.EMBEDDING_DESC
        ),
        "embedding_dim": int(config.EMBEDDING_DIM),
        "chunk_size": int(config.CHUNK_SIZE),
        "chunk_overlap": int(config.CHUNK_OVERLAP),
        "dedup_threshold": DEFAULT_DEDUP_THRESHOLD,
    }


def _iter_source_files(docs_dir: Path, upload_dir: Path) -> list[FileEntry]:
    entries: list[FileEntry] = []
    for role, directory in (("documents", docs_dir), ("uploads", upload_dir)):
        if not directory.exists():
            continue
        files = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
        for p in files:
            entries.append(
                FileEntry(
                    key=f"{role}/{p.name}",
                    dir_role=role,
                    source=p.name,
                    path=p,
                    sha256=_sha256_file(p),
                )
            )
    return entries


def _entry_candidate_chunks(entry: FileEntry) -> list[Chunk]:
    """与 `load_documents` 单文件行为完全一致地加载单文件并切块，打上内部 `origin` 标签。"""
    raw_docs = load_pdf(entry.path) if entry.path.suffix.lower() == ".pdf" else load_text(entry.path)
    cleaned = clean_documents(raw_docs)
    chunks = split_documents(cleaned)
    for c in chunks:
        c.origin = entry.key
    return chunks


def _all_candidate_chunks(entries: list[FileEntry]) -> list[Chunk]:
    candidates: list[Chunk] = []
    for entry in entries:
        candidates.extend(_entry_candidate_chunks(entry))
    return candidates


def _build_chunks_meta(kept: list[Chunk]) -> list[dict]:
    return [
        {
            "id": i,
            "text": c.text,
            "source": c.source,
            "page": c.page,
            "chunk_index": c.chunk_index,
        }
        for i, c in enumerate(kept)
    ]


def _build_manifest_documents(
    entries: list[FileEntry], chunks_meta: list[dict], kept: list[Chunk]
) -> dict[str, dict]:
    docs_manifest: dict[str, dict] = {
        e.key: {
            "source": e.source,
            "dir_role": e.dir_role,
            "sha256": e.sha256,
            "row_indices": [],
            "chunk_ids": [],
            "n_chunks": 0,
        }
        for e in entries
    }
    for row_idx, (meta, c) in enumerate(zip(chunks_meta, kept)):
        d = docs_manifest[c.origin]
        d["row_indices"].append(row_idx)
        d["chunk_ids"].append(meta["id"])
    for d in docs_manifest.values():
        d["n_chunks"] = len(d["row_indices"])
    return docs_manifest


def _atomic_write_index_bundle(
    index_dir: Path,
    chunks_meta: list[dict],
    vectors: np.ndarray,
    manifest: dict,
) -> None:
    """先写全部临时文件，替换向量与元数据后再计算其哈希写入 manifest 并最后原子替换 manifest。"""
    index_dir.mkdir(parents=True, exist_ok=True)
    vec_path = index_dir / "vectors.npy"
    meta_path = index_dir / "chunks.json"
    man_path = index_dir / MANIFEST_FILENAME
    tmp_vec = vec_path.with_name(vec_path.name + ".tmp")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_man = man_path.with_name(man_path.name + ".tmp")

    with open(tmp_vec, "wb") as f:
        np.save(f, vectors.astype(np.float32))
        f.flush()
        os.fsync(f.fileno())
    with open(tmp_meta, "w", encoding="utf-8", newline="\n") as f:
        json.dump(chunks_meta, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_vec, vec_path)
    os.replace(tmp_meta, meta_path)

    manifest = dict(manifest)
    manifest["vectors_sha256"] = _sha256_file(vec_path)
    manifest["chunks_json_sha256"] = _sha256_file(meta_path)
    manifest["n_chunks"] = len(chunks_meta)
    manifest["vector_dim"] = int(vectors.shape[1])
    with open(tmp_man, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_man, man_path)


def _clear_runtime_cache() -> None:
    from .rag import clear_store_cache

    clear_store_cache()


def _resolve_dirs(
    docs_dir: Path | str | None,
    upload_dir: Path | str | None,
    index_dir: Path | str | None,
) -> tuple[Path, Path, Path]:
    return (
        Path(docs_dir) if docs_dir else config.DOCS_DIR,
        Path(upload_dir) if upload_dir else config.UPLOAD_DIR,
        Path(index_dir) if index_dir else config.INDEX_DIR,
    )


def build_full_index(
    docs_dir: Path | str | None = None,
    upload_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
    embedder=None,
) -> dict:
    """全量建库并写出 manifest.json，返回耗时与计数报告（`build_index` 取其 `n_chunks_after`）。"""
    t_start = time.perf_counter()
    docs_p, upload_p, index_p = _resolve_dirs(docs_dir, upload_dir, index_dir)
    n_before = None
    meta_before = index_p / "chunks.json"
    if meta_before.exists():
        try:
            n_before = len(json.loads(meta_before.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            n_before = None

    entries = _iter_source_files(docs_p, upload_p)
    if not entries:
        raise ValueError(f"未找到任何 txt/md/pdf 文档，请先放入 {docs_p} 或 {upload_p}")

    candidates = _all_candidate_chunks(entries)
    kept = deduplicate_chunks(candidates, threshold=DEFAULT_DEDUP_THRESHOLD)
    if not kept:
        raise ValueError("文档分块或去重后为空，请检查文档内容")

    # 拆开模型加载（冷/热）与真正向量化推理耗时
    t_m0 = time.perf_counter()
    if embedder is None:
        embedder = get_embedder()
    model_load_s = time.perf_counter() - t_m0

    t_e0 = time.perf_counter()
    vectors = _l2_normalize(embedder.embed([c.text for c in kept]).astype(np.float32))
    embed_s = time.perf_counter() - t_e0

    chunks_meta = _build_chunks_meta(kept)
    manifest = {
        "version": MANIFEST_VERSION,
        "fingerprint": current_fingerprint(),
        "documents": _build_manifest_documents(entries, chunks_meta, kept),
        "index_stats": {
            "mode": "full",
            "reused_vector_count": 0,
            "embedded_text_count": len(kept),
        },
    }
    t_s0 = time.perf_counter()
    _atomic_write_index_bundle(index_p, chunks_meta, vectors, manifest)
    save_s = time.perf_counter() - t_s0
    _clear_runtime_cache()

    return {
        "mode": "full",
        "n_chunks_before": n_before,
        "n_chunks_after": len(kept),
        "n_source_files": len(entries),
        "added_sources": [],
        "modified_sources": [],
        "deleted_sources": [],
        "unchanged_sources": sorted(e.key for e in entries),
        "reused_vector_count": 0,
        "embedded_text_count": len(kept),
        "model_load_s": round(model_load_s, 4),
        "embed_s": round(embed_s, 4),
        "save_and_manifest_s": round(save_s, 4),
        "total_s": round(time.perf_counter() - t_start, 4),
    }


def _load_validated_old_state(index_p: Path) -> tuple[dict, np.ndarray, list[dict]]:
    man_path = index_p / MANIFEST_FILENAME
    vec_path = index_p / "vectors.npy"
    meta_path = index_p / "chunks.json"
    if not man_path.exists():
        raise IncrementalIndexError(
            f"未找到 {man_path.name}（旧索引可能是无 manifest 的旧版全量建库生成）"
        )
    if not vec_path.exists() or not meta_path.exists():
        raise IncrementalIndexError("vectors.npy 或 chunks.json 缺失，索引不完整")
    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        vectors = np.load(str(vec_path))
        chunks_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise IncrementalIndexError(f"读取索引或 manifest 失败：{exc}") from exc

    if manifest.get("version") != MANIFEST_VERSION:
        raise IncrementalIndexError(f"manifest 版本不兼容：{manifest.get('version')}")
    expected_fp = manifest.get("fingerprint")
    actual_fp = current_fingerprint()
    if expected_fp != actual_fp:
        diff_keys = [k for k in actual_fp if (expected_fp or {}).get(k) != actual_fp[k]]
        raise IncrementalIndexError(
            f"嵌入/切块配置指纹已变化（字段：{diff_keys}），旧向量不可直接复用，需全量重建"
        )
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks_meta) or len(chunks_meta) != manifest.get("n_chunks"):
        raise IncrementalIndexError(
            f"manifest 记录块数 {manifest.get('n_chunks')} 与磁盘块数 {len(chunks_meta)} / "
            f"向量行数 {vectors.shape[0]} 不一致（可能上次写入中断），请全量重建"
        )
    if manifest.get("vectors_sha256") and manifest["vectors_sha256"] != _sha256_file(vec_path):
        raise IncrementalIndexError("vectors.npy 的 SHA256 与 manifest 记录不符，索引可能已损坏")
    if manifest.get("chunks_json_sha256") and manifest["chunks_json_sha256"] != _sha256_file(meta_path):
        raise IncrementalIndexError("chunks.json 的 SHA256 与 manifest 记录不符，索引可能已损坏")
    return manifest, vectors, chunks_meta


def update_index(
    docs_dir: Path | str | None = None,
    upload_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
    embedder=None,
) -> dict:
    """按源文档 SHA256 增量更新索引，返回增量统计报告；旧向量按文本精确复用，零残留删除。"""
    t_start = time.perf_counter()
    docs_p, upload_p, index_p = _resolve_dirs(docs_dir, upload_dir, index_dir)

    manifest, old_vectors, old_meta = _load_validated_old_state(index_p)
    old_docs = manifest["documents"]
    n_before = len(old_meta)

    entries = _iter_source_files(docs_p, upload_p)
    current_keys = {e.key for e in entries}
    old_keys = set(old_docs.keys())

    added = sorted(e.key for e in entries if e.key not in old_docs)
    modified = sorted(
        e.key for e in entries if e.key in old_docs and old_docs[e.key]["sha256"] != e.sha256
    )
    deleted = sorted(old_keys - current_keys)
    unchanged = sorted(current_keys - set(added) - set(modified))

    base_report = {
        "n_chunks_before": n_before,
        "n_source_files": len(entries),
        "added_sources": added,
        "modified_sources": modified,
        "deleted_sources": deleted,
        "unchanged_sources": unchanged,
    }

    # 无增/改/删：纯 no-op，不写磁盘、不加载模型
    if not added and not modified and not deleted:
        return {
            **base_report,
            "mode": "incremental_noop",
            "n_chunks_after": n_before,
            "reused_vector_count": n_before,
            "embedded_text_count": 0,
            "model_load_s": 0.0,
            "embed_s": 0.0,
            "save_and_manifest_s": 0.0,
            "total_s": round(time.perf_counter() - t_start, 4),
        }

    # 重建与全量完全相同的候选块序列并做全局贪心去重（保证 chunk 多重集合、顺序与 id 重编号严格一致）
    t_c0 = time.perf_counter()
    candidates = _all_candidate_chunks(entries)
    kept = deduplicate_chunks(candidates, threshold=DEFAULT_DEDUP_THRESHOLD)
    dedup_and_split_s = time.perf_counter() - t_c0
    if not kept:
        raise IncrementalIndexError("增量更新后存活块为空，已中止且未改动原索引")

    # 旧索引中已有文本 -> 向量行精确复用（存活块文本两两不同，key 无歧义）
    old_vec_by_text: dict[str, np.ndarray] = {}
    for row_idx, meta in enumerate(old_meta):
        old_vec_by_text[meta["text"]] = old_vectors[row_idx].astype(np.float32)

    missing_texts = [c.text for c in kept if c.text not in old_vec_by_text]

    # 统计未变文档存活块中有多少向量直接复用（预期 100% 或仅极少数跨文档去重恢复块需首次嵌入）
    unchanged_set = set(unchanged)
    unchanged_rows_total = 0
    unchanged_rows_reused = 0
    for c in kept:
        if c.origin in unchanged_set:
            unchanged_rows_total += 1
            if c.text in old_vec_by_text:
                unchanged_rows_reused += 1

    t_m0 = time.perf_counter()
    if missing_texts and embedder is None:
        embedder = get_embedder()
    model_load_s = (time.perf_counter() - t_m0) if missing_texts else 0.0

    t_e0 = time.perf_counter()
    new_vec_by_text: dict[str, np.ndarray] = {}
    if missing_texts:
        new_mat = _l2_normalize(embedder.embed(missing_texts).astype(np.float32))
        for text, vec in zip(missing_texts, new_mat):
            new_vec_by_text[text] = vec
    embed_s = time.perf_counter() - t_e0

    vectors = np.vstack(
        [old_vec_by_text[c.text] if c.text in old_vec_by_text else new_vec_by_text[c.text] for c in kept]
    ).astype(np.float32)

    chunks_meta = _build_chunks_meta(kept)
    new_manifest = {
        "version": MANIFEST_VERSION,
        "fingerprint": current_fingerprint(),
        "documents": _build_manifest_documents(entries, chunks_meta, kept),
        "index_stats": {
            "mode": "incremental",
            "reused_vector_count": len(kept) - len(missing_texts),
            "embedded_text_count": len(missing_texts),
        },
    }

    t_s0 = time.perf_counter()
    _atomic_write_index_bundle(index_p, chunks_meta, vectors, new_manifest)
    # 同步触发一次内存加载 + BM25 倒排重建校验（纯内存秒级，确保写盘后立即可检索且索引可读）
    store = VectorStore(index_p / "vectors.npy", index_p / "chunks.json")
    store.load()
    save_and_bm25_s = time.perf_counter() - t_s0
    _clear_runtime_cache()

    return {
        **base_report,
        "mode": "incremental",
        "n_chunks_after": len(kept),
        "split_clean_dedup_s": round(dedup_and_split_s, 4),
        "reused_vector_count": len(kept) - len(missing_texts),
        "embedded_text_count": len(missing_texts),
        "unchanged_surviving_chunks": unchanged_rows_total,
        "unchanged_chunks_vectors_reused": unchanged_rows_reused,
        "model_load_s": round(model_load_s, 4),
        "embed_s": round(embed_s, 4),
        "save_and_bm25_s": round(save_and_bm25_s, 4),
        "total_s": round(time.perf_counter() - t_start, 4),
    }
