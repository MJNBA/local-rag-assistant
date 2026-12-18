# -*- coding: utf-8 -*-
"""提问脚本：对已建好的本地知识库进行检索问答。

用法：
    python scripts/ask.py "什么是 RAG"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import describe_mode, query  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("模式：", describe_mode())

    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('用法：python scripts/ask.py "你的问题"')
        sys.exit(0)

    try:
        answer, hits = query(question)
        print("=" * 60)
        print("问题：", question)
        print("-" * 60)
        print("回答：")
        print(answer)
        print("=" * 60)
        print("检索到的参考片段：")
        for i, hit in enumerate(hits, 1):
            chunk = hit["chunk"]
            print(f"\n[{i}] 来源 {chunk['source']}（相似度 {hit['score']:.3f}）")
            print(chunk["text"][:300])
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 提问失败：{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
