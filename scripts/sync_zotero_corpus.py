# -*- coding: utf-8 -*-
"""从本机 Zotero 文献库只读同步精选原版论文文本到 data/documents，并支持离线哈希校验。

两种用法：
1) 离线校验（任何机器 clone 后即可跑，不需要 Zotero）：
   python scripts/sync_zotero_corpus.py
2) 从你的 Zotero 目录重新提取/复现语料（只读复制 sqlite 到临时目录，绝不修改 Zotero 原文件）：
   python scripts/sync_zotero_corpus.py --zotero-dir "你的 Zotero_Storage 路径"

语料说明：
- 只选父条目类型为 journalArticle / conferencePaper / preprint 且带正式标题的论文；
- 排除文件名含 .zh-CN. / .dual. / .mono. 的机器翻译衍生 PDF，优先原版 PDF；
- 按规范化父条目标题去重后，在本项目中固定精选 40 篇代表论文（含 S&P/CCS/NDSS/NeurIPS/ACL/AAAI/期刊与中文刊）；
- 每页文本前插入 [Page N] 页码标记，正文过半后遇到独立 References 标题则截去参考文献；
- 输出为 UTF-8 LF 换行 .txt（仓库只提交几 MB 文本而不提交上百 MB 二进制 PDF），SOURCES.json 记录元数据与哈希。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402

SPEC_VERSION = "zotero-pypdf-v1"
SOURCES_PATH = config.DOCS_DIR / "SOURCES.json"

# 固定精选的 40 个 Zotero 附件 key（顺序即编号 20..59 顺序，保证复现时文件名不变）
SELECTED_ATT_KEYS = [
    "J3Q2R775", "VSLWWFP7", "MZ3G3EHM", "VJSYQZ3M", "GKLD4GKZ", "L9GV6EKR",
    "XPSUGKJI", "DN5QNPLW", "UXCQZ3A3", "IHGJDC24", "X9QEKMGI", "I8KGBAJE",
    "SBA66AXP", "A8YGMN6P", "Y2MIK48G", "FLGVS7FV", "7NGUHUNH", "GZ5HBT6Y",
    "K24Q4VKZ", "N4R7SP3R", "JNEI5LJ9", "MTRD43VR", "NK2FAV9I", "2GMBQXTP",
    "ZRUIP7YG", "NN8HHA93", "3AIKP747", "7T4T7CKH", "4AC4BLE2", "42SJL9BF",
    "388W7RT9", "BHXQY85U", "4SAP82RM", "4S8CZJDN", "AXSKFL2M", "DCT9KPJV",
    "4BSZY5IU", "8RFET7TR", "L6NNK3K9", "87I42HHH",
]

ALLOWED_ITEM_TYPES = {"journalArticle", "conferencePaper", "preprint"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _read_zotero_rows(db_path: Path) -> dict[str, list[dict]]:
    """只读读取 Zotero sqlite（在临时目录操作副本），返回 att_key -> 元数据列表。"""
    with tempfile.TemporaryDirectory(prefix="zotero-ro-") as tmpdir:
        tmp_db = Path(tmpdir) / "zotero.sqlite"
        shutil.copy2(db_path, tmp_db)
        wal = db_path.parent / "zotero.sqlite-wal"
        if wal.exists():
            shutil.copy2(wal, Path(str(tmp_db) + "-wal"))
        conn = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                """
                SELECT i.key, ia.parentItemID, p.key, it.typeName
                FROM itemAttachments ia
                JOIN items i ON i.itemID = ia.itemID
                LEFT JOIN items p ON p.itemID = ia.parentItemID
                LEFT JOIN itemTypes it ON it.itemTypeID = p.itemTypeID
                WHERE ia.contentType = 'application/pdf' OR ia.path LIKE '%.pdf'
                """
            ).fetchall()
            item_rows = conn.execute(
                """
                SELECT d.itemID, f.fieldName, v.value
                FROM itemData d
                JOIN fields f ON f.fieldID = d.fieldID
                JOIN itemDataValues v ON v.valueID = d.valueID
                """
            ).fetchall()
        finally:
            conn.close()

    fields_by_item: dict[int, dict[str, str]] = {}
    for item_id, fname, val in item_rows:
        fields_by_item.setdefault(item_id, {})[fname] = val

    out: dict[str, list[dict]] = {}
    for att_key, parent_id, parent_key, type_name in rows:
        fmap = fields_by_item.get(parent_id, {}) if parent_id else {}
        title = (fmap.get("title") or "").strip()
        pub = (
            fmap.get("publicationTitle")
            or fmap.get("proceedingsTitle")
            or fmap.get("repository")
            or ""
        )
        out.setdefault(att_key, []).append(
            {
                "parent_key": parent_key or "",
                "item_type": type_name or "",
                "title": title,
                "date": fmap.get("date") or "",
                "publication": pub,
                "doi": fmap.get("DOI") or "",
                "extra": fmap.get("extra") or "",
            }
        )
    return out


def extract_pdf_pages(pdf_path: Path) -> tuple[str, int, bool]:
    """pypdf 逐页提取文本，插入 [Page N] 标记并在正文过半后截去 References。"""
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    pages: list[tuple[int, str]] = []
    for idx in range(n_pages):
        raw = reader.pages[idx].extract_text() or ""
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        raw = re.sub(r"[ \t]+", " ", raw)
        pages.append((idx + 1, raw.strip()))

    total_raw = sum(len(t) for _, t in pages) or 1
    acc = 0
    cut_done = False
    out_pages = []
    for idx, t in pages:
        if not cut_done and acc > total_raw * 0.5:
            m = re.search(r"\n\s*(?:References|REFERENCES)\s*\n", "\n" + t)
            if m:
                t = t[: m.start()]
                cut_done = True
        out_pages.append(f"[Page {idx}]\n{t}")
        acc += len(t)

    text = "\n\n".join(out_pages)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, n_pages, cut_done


def _infer_date_from_text(meta_date: str, extra: str, text: str) -> tuple[str, str]:
    if meta_date:
        return meta_date, "zotero"
    m = re.search(r"\b(20\d{2}|19\d{2})\s+年", text[:4000])
    if m:
        return m.group(1), "pdf_text"
    m2 = re.search(r"(?:\b20\d{4}\.\d{4,5}\b|arXiv[: ]+(\d{4})\d{4})", extra)
    if m2:
        token = m2.group(1) or m2.group(0)[-8:-4]
        m3 = re.search(r"(\d{4})\d{4}", token)
        if m3 and m3.group(1).startswith(("19", "20")):
            return m3.group(1), "zotero_extra_arxiv"
    m4 = re.search(r"\b(20\d{2}|19\d{2})\b", text[:2500])
    if m4:
        return m4.group(1), "pdf_text"
    return "", "missing"


def _slugify(title: str, max_chars: int = 42) -> str:
    s = title.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", s).strip("-")
    s = s[:max_chars].rstrip("-")
    return s or "paper"


def sync_from_zotero(zotero_dir: Path, docs_dir: Path = config.DOCS_DIR) -> list[dict]:
    db_path = zotero_dir / "zotero.sqlite"
    storage_dir = zotero_dir / "storage"
    if not db_path.exists() or not storage_dir.exists():
        raise FileNotFoundError(f"未在 {zotero_dir} 找到 zotero.sqlite 与 storage/ 目录")

    meta_by_att = _read_zotero_rows(db_path)
    missing_keys = [k for k in SELECTED_ATT_KEYS if k not in meta_by_att]
    if missing_keys:
        raise RuntimeError(f"当前 Zotero 库中找不到清单附件 key：{missing_keys}")

    # 若之前有清单，先收集旧的托管文件，同步后清理不在新清单里的旧托管文件（不动用户手工文件）
    old_managed: list[str] = []
    if SOURCES_PATH.exists():
        try:
            prev = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
            old_managed = list(prev.get("managed_files", []))
        except Exception:
            old_managed = []

    entries: list[dict] = []
    new_managed: set[str] = set()
    for idx, att_key in enumerate(SELECTED_ATT_KEYS, start=20):
        meta_list = meta_by_att[att_key]
        # 从附件目录挑非机翻 PDF（同一附件目录一般只有一个 PDF）
        folder = storage_dir / att_key
        pdfs = sorted(folder.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"附件目录为空或无 PDF：{folder}")
        orig_pdfs = [
            p for p in pdfs
            if not any(tag in p.name for tag in (".zh-CN.", ".dual.", ".mono."))
        ]
        pdf_path = (orig_pdfs or pdfs)[0]
        meta = meta_list[0]
        if meta["item_type"] not in ALLOWED_ITEM_TYPES:
            raise ValueError(f"{att_key} 父条目类型 {meta['item_type']} 不在允许发表类型内")
        title = meta["title"]
        if len(title) < 8:
            raise ValueError(f"{att_key} 缺少正式论文标题")

        text, n_pages, cut_refs = extract_pdf_pages(pdf_path)
        pdf_sha = _sha256_file(pdf_path)
        date_str, date_source = _infer_date_from_text(meta["date"], meta["extra"], text)

        language = "zh" if len(re.findall(r"[\u4e00-\u9fff]", title[:40])) >= 4 else "en"
        fname = f"{idx:02d}-{_slugify(title)}.txt"
        file_bytes = text.encode("utf-8")
        (docs_dir / fname).write_bytes(file_bytes)
        new_managed.add(fname)

        entries.append(
            {
                "source": fname,
                "zotero_att_key": att_key,
                "zotero_parent_key": meta["parent_key"],
                "title": title,
                "date": date_str,
                "date_source": date_source,
                "publication": meta["publication"],
                "doi": meta["doi"],
                "item_type": meta["item_type"],
                "language": language,
                "original_pdf_filename": pdf_path.name,
                "pdf_sha256": pdf_sha,
                "txt_sha256": _sha256_bytes(file_bytes),
                "pages": n_pages,
                "chars": len(text),
                "references_trimmed": cut_refs,
            }
        )

    # 只清理本项目此前托管、现已不在清单中的文件
    for old_name in old_managed:
        if old_name not in new_managed:
            old_path = docs_dir / old_name
            if old_path.exists() and old_path.name.startswith(tuple(f"{i:02d}-" for i in range(20, 100))):
                old_path.unlink()

    manifest = {
        "version": 1,
        "spec_version": SPEC_VERSION,
        "origin": {
            "kind": "local_zotero_library_pdf_extraction",
            "description": (
                "PDF 来自仓库维护者的本地 Zotero 文献库；只读复制 zotero.sqlite 读取父条目元数据，"
                "pypdf 逐页提取原版 PDF 文本（剔除机翻双语/纯中文衍生 PDF 并去重）。"
            ),
            "allowed_item_types": sorted(ALLOWED_ITEM_TYPES),
            "excluded_pdf_patterns": [".zh-CN.", ".dual.", ".mono."],
            "extraction_spec": "UTF-8 LF；每页前缀 [Page N]；正文过半后遇到独立 References 标题截去参考文献；[Page N] 保留用于页码溯源",
            "copyright_note": (
                "提取文本仅用于学术检索评测复现，版权归原论文作者与出版方所有；"
                "如需在其他公开场景再分发，请遵守原论文版权条款。"
            ),
        },
        "managed_files": sorted(new_managed),
        "documents": entries,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    SOURCES_PATH.write_bytes(manifest_bytes)
    return entries


def verify_sources(docs_dir: Path = config.DOCS_DIR) -> dict:
    if not SOURCES_PATH.exists():
        raise FileNotFoundError(f"缺少 {SOURCES_PATH}，请先运行 --zotero-dir 同步")
    manifest = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    docs = manifest.get("documents", [])
    bad = []
    total_chars = 0
    for d in docs:
        p = docs_dir / d["source"]
        if not p.exists():
            bad.append(f"missing: {d['source']}")
            continue
        raw = p.read_bytes()
        h = _sha256_bytes(raw)
        if h != d["txt_sha256"]:
            bad.append(f"sha256 mismatch: {d['source']}")
        total_chars += len(raw.decode("utf-8"))
    if bad:
        raise RuntimeError("语料完整性校验失败：\n" + "\n".join(bad))
    return {"n_external_docs": len(docs), "total_chars": total_chars}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zotero-dir", type=Path, default=None, help="Zotero 数据根目录（含 zotero.sqlite 与 storage/）")
    args = parser.parse_args()

    if args.zotero_dir is not None:
        entries = sync_from_zotero(args.zotero_dir)
        print(f"[OK] 已从 Zotero 同步 {len(entries)} 篇原版论文提取文本到 {config.DOCS_DIR}")

    result = verify_sources()
    print(
        f"[OK] 离线完整性校验通过：外部提取文档 {result['n_external_docs']} 篇，"
        f"总字符数 {result['total_chars']:,}"
    )


if __name__ == "__main__":
    main()
