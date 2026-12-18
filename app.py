# -*- coding: utf-8 -*-
"""Streamlit 演示界面：上传文档 -> 建库 -> 提问。

启动方式：
    streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.rag import build_index, describe_mode, query  # noqa: E402

st.set_page_config(page_title="本地知识库 RAG 助手", layout="wide")
st.title("📚 本地知识库 RAG 助手")
st.caption(f"当前模式：{describe_mode()}")

with st.sidebar:
    st.header("1️⃣ 上传文档")
    uploaded_files = st.file_uploader(
        "支持 txt / md / pdf，可多选",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded in uploaded_files:
            (config.UPLOAD_DIR / uploaded.name).write_bytes(uploaded.getbuffer())
        st.success(f"已保存 {len(uploaded_files)} 个文件")

    if st.button("🔄 重新构建知识库", use_container_width=True):
        with st.spinner("正在切块并向量化..."):
            try:
                count = build_index()
                st.success(f"建库完成，共 {count} 个文本块")
            except Exception as exc:  # noqa: BLE001
                st.error(f"建库失败：{exc}")

st.divider()
st.subheader("💬 提问")
question = st.text_input("请输入你的问题", placeholder="例如：什么是 RAG？")

if st.button("搜索并回答", type="primary"):
    if not question.strip():
        st.warning("请先输入问题")
    else:
        with st.spinner("检索中..."):
            try:
                answer, hits = query(question)
                st.markdown("### 回答")
                st.write(answer)
                with st.expander("查看检索到的参考片段"):
                    for i, hit in enumerate(hits, 1):
                        chunk = hit["chunk"]
                        st.markdown(
                            f"**[{i}] {chunk['source']}**（相似度 {hit['score']:.3f}）"
                        )
                        st.write(chunk["text"])
            except Exception as exc:  # noqa: BLE001
                st.error(f"出错了：{exc}（若提示索引不存在，请先在左侧重建知识库）")
