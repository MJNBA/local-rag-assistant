# -*- coding: utf-8 -*-
"""本地知识库 RAG 助手 —— 全局配置。

支持三种运行模式（MODE）：
- deepseek  : 用 DeepSeek 对话模型（默认）
- dashscope : 对话与向量化都用阿里云百炼
- offline   : 完全离线演示，无需任何 API Key

向量化（EMBEDDING_PROVIDER）默认使用本地开源 BGE 中文向量模型（离线可用），
也可切换为百炼 text-embedding-v3 或离线哈希。DeepSeek 目前不提供 embedding 接口。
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
# 实测 2026-12-24：deepseek-flash 默认开启推理（reasoning_tokens 占满 max_tokens 导致输出为空或延迟 6~10s）；
# deepseek-chat 为非推理通用对话模型（reasoning_tokens=0，单次响应约 0.5s），更适合 RAG 生成与结构化评测。
_DEFAULT_LLM_MODELS = {
    "deepseek": "deepseek-chat",
    "dashscope": "qwen-plus",
    "offline": "offline",
}
LLM_MODEL = (
    os.getenv("LLM_MODEL", "").strip()
    or _DEFAULT_LLM_MODELS.get(MODE, "deepseek-chat")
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

# ===== 向量化方案 =====
# local（默认）：本地开源 BGE 中文向量模型（fastembed + ONNX，首次联网下载后离线可用）
# dashscope   ：阿里云百炼 text-embedding-v3（需 DASHSCOPE_API_KEY）
# hash        ：离线特征哈希（无任何外部依赖，仅用于演示）
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
EMBEDDING_LOCAL_MODEL = os.getenv("EMBEDDING_LOCAL_MODEL", "BAAI/bge-small-zh-v1.5")
# 本地 ONNX 嵌入批大小：实测英文长块在 CPU 上 batch=64/256 会把峰值内存推到 2.1GB/4.6GB，
# batch=16 峰值约 0.66GB 且吞吐更高，故默认 16（可通过环境变量调整）
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

# dashscope 方案使用的百炼向量模型（OpenAI 兼容接口）
EMBEDDING_BASE_URL = DASHSCOPE_BASE_URL
EMBEDDING_API_KEY = DASHSCOPE_API_KEY
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")

# 本地 BGE 模型输出维度
_LOCAL_EMBEDDING_DIMS = {
    "BAAI/bge-small-zh-v1.5": 512,
    "BAAI/bge-base-zh-v1.5": 768,
}


def _resolve_embedding():
    """解析最终使用的向量化方案，返回 (kind, desc, dim)。"""
    provider = EMBEDDING_PROVIDER
    if provider == "dashscope":
        if DASHSCOPE_API_KEY:
            return "dashscope", EMBEDDING_MODEL, int(os.getenv("EMBEDDING_DIM", "1024"))
        provider = "local"  # 没有百炼 Key 时回退本地模型
    if provider == "local":
        return (
            "local",
            EMBEDDING_LOCAL_MODEL,
            _LOCAL_EMBEDDING_DIMS.get(EMBEDDING_LOCAL_MODEL, 512),
        )
    return "hash", "离线哈希向量", 512


EMBEDDING_KIND, EMBEDDING_DESC, EMBEDDING_DIM = _resolve_embedding()
EMBEDDING_ENABLED = EMBEDDING_KIND != "hash"

# ===== 检索与分块参数 =====
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# ===== 检索优化策略 =====
# RETRIEVAL_STRATEGY: dense（纯稠密向量）| hybrid（稠密 + BM25 词法，RRF 融合）
RETRIEVAL_STRATEGY = os.getenv("RETRIEVAL_STRATEGY", "hybrid").strip().lower()
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.0"))
MMR_ENABLED = os.getenv("MMR_ENABLED", "1") == "1"
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.7"))
CANDIDATE_POOL = int(os.getenv("CANDIDATE_POOL", "20"))

# 第二层拒答阈值（作用于 src/rag.py retrieve 最终 Top-K 的最大 dense 余弦，严格 < 才拒答）：
# 0.52 由 dev（61 库内 + 10 OOD）在预注册网格 0.10~0.70 步长 0.02 上按最大 Youden J 选出（J=0.9836，唯一峰值无平局）；
# 第一层候选过滤阈值 SIM_THRESHOLD 在 src/vectorstore.py 生效（全过滤回退 CANDIDATE_POOL，不直接拒答）。
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.52"))

# ===== Cross-Encoder Reranker（P1-2）=====
# 默认策略：RERANK_ENABLED 默认关闭（0），原因是 bge-reranker-base ONNX 权重约 1GB，
# 首次开启需额外下载且 CPU 交叉编码精排增加显著端到端延迟；保持默认零额外模型下载可复现 P1-1 基线。
# 开启方式：设环境变量 RERANK_ENABLED=1，或代码调用 store.search(q, use_rerank=True) / retrieve(q, use_rerank=True)。
# 固定精排顺序：先对 CANDIDATE_POOL 候选池做 Cross-Encoder Rerank，再按 rerank 分数做 MMR（先 Rerank 后 MMR）。
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "0") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base").strip()
# CPU 实测（2026-12-24，本机 20 候选）：batch_size=1 + threads=4 最快且最稳
#（中文候选约 9.7s/20 候选，优于 batch=4 的 ~14.5s 与默认全核线程的 ~13.3~20s 长尾）；
# Cross-Encoder 每对 (query, doc) 独立注意力计算，批大小不改变排序数学逻辑。
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "1"))
RERANK_THREADS = int(os.getenv("RERANK_THREADS", "4"))

# ===== 答案引用片段定位（P1-2）=====
# 默认开启：要求模型为关键论断标注 [1]、[2] 引用并做代码层合法性校验与片段映射；
# 设为 CITATION_ENABLED=0 时恢复 P1-1 无引用 Prompt 与上下文格式，完全向后兼容。
CITATION_ENABLED = os.getenv("CITATION_ENABLED", "1") == "1"

# 确保目录存在，避免首次运行报“目录不存在”
for _d in (DATA_DIR, DOCS_DIR, UPLOAD_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)
