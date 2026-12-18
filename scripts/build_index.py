# -*- coding: utf-8 -*-
"""建库脚本：读取 data/documents 与 data/uploads 下的文档，生成本地向量索引。

用法：
    python scripts/build_index.py
"""
import sys
from pathlib import Path

# 让脚本能直接 import src 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import build_index, describe_mode  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 52)
    print("本地知识库 RAG · 建库")
    print("模式：", describe_mode())
    print("=" * 52)

    try:
        count = build_index()
        print(f"\n[OK] 建库完成，共切分 {count} 个文本块")
        print("索引已写入：data/index/vectors.npy 与 data/index/chunks.json")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[ERROR] 建库失败：{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
