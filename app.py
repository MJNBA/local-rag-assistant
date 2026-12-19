# -*- coding: utf-8 -*-
"""Streamlit 演示界面：上传文档 -> 建库 -> 多轮提问（支持 Agent 模式）。

启动方式：
    streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.agent import Agent  # noqa: E402
from src.rag import build_index, describe_mode, query  # noqa: E402

st.set_page_config(page_title="本地知识库 RAG 助手", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = Agent()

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
        with st.spinner("正在清洗、切块并向量化..."):
            try:
                count = build_index()
                st.success(f"建库完成，共 {count} 个文本块")
            except Exception as exc:  # noqa: BLE001
                st.error(f"建库失败：{exc}")

    st.divider()
    agent_mode = st.checkbox("🧠 Agent 模式（工具调用 + 多轮）", value=False)
    if st.button("🗑 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent.reset()

st.divider()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("请输入你的问题")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("处理中..."):
            try:
                if agent_mode:
                    answer, trace = st.session_state.agent.run_turn(question)
                    st.markdown(answer)
                    if trace:
                        with st.expander("查看工具调用轨迹"):
                            st.json(trace)
                else:
                    answer, hits = query(question)
                    st.markdown(answer)
                    with st.expander("查看检索到的参考片段"):
                        for i, hit in enumerate(hits, 1):
                            chunk = hit["chunk"]
                            st.markdown(
                                f"**[{i}] {chunk['source']}**（得分 {hit['score']:.3f}）"
                            )
                            st.write(chunk["text"])
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:  # noqa: BLE001
                st.error(f"出错了：{exc}（若提示索引不存在，请先在左侧重建知识库）")
