# -*- coding: utf-8 -*-
"""本地知识库 RAG 助手 —— 全局配置。

参考 llm-universe 的思路：用“个人知识库 + 大模型”搭建检索增强问答。
这里把关键参数集中管理，便于学习和改动。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：src/config.py 的上两级目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 读取 .env 配置（没有 .env 也能跑，只是进入离线演示模式）
load_dotenv(BASE_DIR / ".env")

# 数据目录
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "documents"   # 示例知识库文档
UPLOAD_DIR = DATA_DIR / "uploads"   # 通过界面/脚本上传的文档
INDEX_DIR = DATA_DIR / "index"      # 生成的本地向量索引

# 阿里云百炼 API Key：留空则自动进入“离线演示模式”，无需 Key 也能跑通全流程
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()

# 百炼 OpenAI 兼容接口地址（也可换成其他 OpenAI 兼容服务，如 DeepSeek 等）
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 模型与参数（均可通过 .env 覆盖）
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")

# 检索与分块参数
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# 是否配置了真实 API Key
HAS_API_KEY = bool(DASHSCOPE_API_KEY)

# 确保目录存在，避免首次运行报“目录不存在”
for _d in (DATA_DIR, DOCS_DIR, UPLOAD_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)
