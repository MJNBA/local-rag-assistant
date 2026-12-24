# -*- coding: utf-8 -*-
"""建库脚本：读取 data/documents 与 data/uploads 下的文档，生成本地向量索引。

用法：
    python scripts/build_index.py                 # 全量建库（重建全部向量并生成 manifest.json）
    python scripts/build_index.py --incremental   # 增量建库（按源文档 SHA256 复用未变向量）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让脚本能直接 import src 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.incremental import (  # noqa: E402
    IncrementalIndexError,
    build_full_index,
    update_index,
)
from src.rag import describe_mode  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地知识库向量索引构建/增量更新")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="按源文档 SHA256 增量更新（未变向量复用，删除清理，原子落盘；指纹或 manifest 不可用时自动回退全量重建）",
    )
    parser.add_argument(
        "--strict-incremental",
        action="store_true",
        help="与 --incremental 搭配：增量前置校验失败时直接报错退出，不自动回退全量重建",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 56)
    print("本地知识库 RAG · 建库")
    print("模式：", describe_mode())
    print("方式：", "增量更新" if args.incremental else "全量重建")
    print("=" * 56)

    try:
        if args.incremental:
            try:
                report = update_index()
            except IncrementalIndexError as exc:
                if args.strict_incremental:
                    print(f"\n[ERROR] 严格增量模式失败：{exc}")
                    return 2
                print(f"\n[WARN] 增量前置校验未通过（{exc}），自动回退全量重建。")
                report = build_full_index()
        else:
            report = build_full_index()
        print(f"\n[OK] 建库完成，共 {report['n_chunks_after']} 个文本块（模式：{report['mode']}）")
        print(
            f"新增文档 {len(report['added_sources'])}，修改 {len(report['modified_sources'])}，"
            f"删除 {len(report['deleted_sources'])}，未变 {len(report['unchanged_sources'])}"
        )
        print(
            f"向量复用 {report['reused_vector_count']}，新嵌入文本 {report['embedded_text_count']}；"
            f"模型加载 {report['model_load_s']:.2f}s，嵌入推理 {report['embed_s']:.2f}s，"
            f"总耗时 {report['total_s']:.2f}s"
        )
        print("索引已写入：data/index/vectors.npy、chunks.json、manifest.json")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"\n[ERROR] 建库失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
