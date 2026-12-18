# -*- coding: utf-8 -*-
"""本地知识库 RAG 助手 —— 全局配置。

支持三种运行模式（MODE）：
- deepseek  : 用 DeepSeek 对话模型（默认）；向量化用百炼 text-embedding-v3
- dashscope : 对话与向量化都用阿里云百炼
- offline   : 完全离线演示，无需任何 API Key

说明：DeepSeek 目前不提供文本向量化（embedding）接口，因此即使 MODE=deepseek，
向量化仍优先使用百炼；没有百炼 Key 时自动回退为“离线哈希向量”。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：src/config.py 的上两级目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 读取 .env 配置（没有 .env 也能跑，只是进入离线演示）
load_dotenv(BASE_DIR / ".env")

# 数据目录
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "documents"   # 示例知识库文档
UPLOAD_DIR = DATA_DIR / "uploads"   # 通过界面/脚本上传的文档
INDEX_DIR = DATA_DIR / "index"      # 生成的本地向量索引

# ===== 运行模式 =====
MODE = os.getenv("MODE", "deepseek").strip().lower()

# ===== API Key =====
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()

# ===== OpenAI 兼容接口地址 =====
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# ===== 对话模型（按 MODE 自动选择默认值，可用 LLM_MODEL 覆盖）=====
_DEFAULT_LLM_MODELS = {
    "deepseek": "deepseek-flash",
    "dashscope": "qwen-plus",
    "offline": "offline",
}
LLM_MODEL = (
    os.getenv("LLM_MODEL", "").strip()
    or _DEFAULT_LLM_MODELS.get(MODE, "deepseek-flash")
)

if MODE == "deepseek":
    LLM_BASE_URL = DEEPSEEK_BASE_URL
    LLM_API_KEY = DEEPSEEK_API_KEY
elif MODE == "dashscope":
    LLM_BASE_URL = DASHSCOPE_BASE_URL
    LLM_API_KEY = DASHSCOPE_API_KEY
else:  # offline
    LLM_BASE_URL = ""
    LLM_API_KEY = ""

LLM_ENABLED = bool(LLM_API_KEY)

# ===== 向量化模型（DeepSeek 无 embedding 接口，固定走百炼）=====
EMBEDDING_BASE_URL = DASHSCOPE_BASE_URL
EMBEDDING_API_KEY = DASHSCOPE_API_KEY
EMBEDDING_ENABLED = bool(DASHSCOPE_API_KEY)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

# ===== 检索与分块参数 =====
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# 确保目录存在，避免首次运行报“目录不存在”
for _d in (DATA_DIR, DOCS_DIR, UPLOAD_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)
