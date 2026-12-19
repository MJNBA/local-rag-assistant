# 本地知识库 RAG 助手

一个从零复现、可直接跑通的本地知识库 **RAG（检索增强生成）助手**，参考开源项目
[datawhalechina/llm-universe](https://github.com/datawhalechina/llm-universe) 的实现思路，
用于学习「大模型 + 个人知识库」应用开发。

> 学习笔记性质：代码刻意保持简洁、加中文注释，便于阅读 RAG 每一环在做什么。

---

## 一、这是什么

RAG 的核心理念：**在大模型回答之前，先从你自己的知识库检索相关资料，把资料一起交给模型**，
从而让回答有依据、减少“一本正经地胡说八道”。

本项目完整实现了下面这条链路：

```text
文档(txt/md/pdf)
   │  ① 文档加载
   ▼
文本分块（保留重叠）
   │  ② 分块
   ▼
向量化（转成数值向量）
   │  ③ 向量化
   ▼
本地向量库（NumPy 矩阵）
   │  ④ 相似度检索
   ▼
拼接上下文 → ⑤ 大模型生成答案
```

支持三种运行模式（`MODE`）：

| 模式 | 对话（LLM） | 向量化（Embedding） | 是否需要 Key |
|---|---|---|---|
| `deepseek`（默认） | DeepSeek `deepseek-flash` | 本地 BGE 模型（默认） | DeepSeek Key（向量无需 Key） |
| `dashscope` | 百炼 `qwen-plus` | 百炼 `text-embedding-v3` | 百炼 Key |
| `offline` | 回显检索原文 | 本地特征哈希向量 | 无需 Key |

> 说明：向量化默认使用**本地开源 BGE 中文模型**（首次联网下载，之后离线运行，无需 API Key）；
> 也可通过 `EMBEDDING_PROVIDER` 切换为百炼 `text-embedding-v3` 或离线哈希。DeepSeek 不提供 embedding 接口，
> 因此对话走 DeepSeek、向量化独立选型。

---

## 二、项目结构

```text
RAG_system/
├── app.py                     # Streamlit 图形界面
├── requirements.txt           # 依赖清单
├── .env.example               # 配置模板（复制为 .env 使用）
├── scripts/
│   ├── build_index.py         # 建库脚本
│   └── ask.py                 # 提问脚本
├── src/
│   ├── config.py              # 全局配置与运行模式判断
│   ├── loader.py              # 文档加载（txt/md/pdf）
│   ├── splitter.py            # 文本分块（LangChain 递归分块器）
│   ├── embeddings.py          # 向量化（本地 BGE / 百炼 / 离线哈希）
│   ├── vectorstore.py         # 本地向量库（NumPy 实现）
│   ├── llm.py                 # 大模型生成（DeepSeek / 百炼 / 离线回显）
│   └── rag.py                 # 主流程编排
└── data/
    ├── documents/             # 示例知识库文档
    ├── uploads/               # 界面/脚本上传的文档
    └── index/                 # 生成的本地索引（不提交 Git）
```

---

## 三、环境要求

- Python 3.9 及以上（推荐 3.9 / 3.10 / 3.11 / 3.12）
- Windows / macOS / Linux 均可

---

## 四、快速开始

### 1. 创建虚拟环境并安装依赖

```bash
cd D:\SSSS\RAG_system

# 创建虚拟环境
python -m venv .venv

# 激活（Windows PowerShell）
.venv\Scripts\Activate.ps1

# 安装依赖（国内可加阿里云镜像）
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

### 2. 配置（不配置也能跑）

```bash
# 复制配置模板
copy .env.example .env
```

编辑 `.env`。**默认模式是 DeepSeek**，最少只需要填一个 DeepSeek Key：

```ini
MODE=deepseek
DEEPSEEK_API_KEY=sk-你的DeepSeek密钥
```

- DeepSeek Key 申请：https://platform.deepseek.com/api_keys
- 向量化默认用**本地 BGE 模型**，无需任何 Key；想改用百炼再设 `EMBEDDING_PROVIDER=dashscope` 并填 `DASHSCOPE_API_KEY`
- 不填 DeepSeek Key 时，对话自动回退为离线回显，整条流程也能跑通

> 首次运行会自动下载 BGE 向量模型到本地缓存（约 100MB）；国内网络可先执行
> `$env:HF_ENDPOINT='https://hf-mirror.com'` 再跑，下载成功后即为离线可用。

### 3. 建库

```bash
python scripts/build_index.py
```

脚本会读取 `data/documents/` 与 `data/uploads/` 下的文档，切块、向量化后写入 `data/index/`。

### 4. 提问

```bash
python scripts/ask.py "什么是 RAG？它的流程是什么？"
```

### 5. 启动图形界面（可选）

```bash
streamlit run app.py
```

浏览器会自动打开页面：左侧上传文档并「重建知识库」，右侧输入问题提问。

---

## 五、与 llm-universe 的对应关系

| llm-universe 章节 | 本项目对应模块 |
|---|---|
| 知识库搭建 / 文档加载 | `src/loader.py` |
| 文档切分 | `src/splitter.py`（LangChain `RecursiveCharacterTextSplitter`） |
| 向量数据库 | `src/vectorstore.py`（NumPy 极简实现） |
| 构建 RAG 应用 | `src/rag.py`（检索 + 拼接 + 生成） |
| Streamlit 部署 | `app.py` |

两点说明：

1. 原项目通过 `dashscope` SDK 与 LangChain 封装调用百炼；本项目为降低依赖安装风险，
   **对话直接调用 DeepSeek OpenAI 兼容接口**（`https://api.deepseek.com`），
   **向量化默认用本地 BGE 模型**（fastembed + ONNX Runtime，离线可用），可选百炼。
2. 原项目使用专业向量库；本项目为便于理解与跑通，**用 NumPy 矩阵内积实现向量检索**，
   公式直观。数据量大后，可平滑替换为 FAISS / Milvus。

---

## 六、常见问题

**Q1：没有 API Key 能跑吗？**
能。把 `MODE` 设为 `offline`，或直接不填任何 Key，整条「加载 → 分块 → 向量化 → 检索 → 回答」流程都能跑通。

**Q2：向量化默认用什么？**
默认用本地开源 BGE 中文模型（`bge-small-zh-v1.5`），首次联网下载后离线运行；DeepSeek 没有 embedding 接口，所以对话与向量化分开选型。

**Q3：如何切换模式？**
修改 `.env` 里的 `MODE`（`deepseek` / `dashscope` / `offline`）。切换模式后建议重新运行一次建库脚本。

**Q4：切换向量化方案后提示“向量维度不匹配”？**
请重新运行 `python scripts/build_index.py` 重建索引。

**Q5：想让回答更聚焦？**
可调整 `.env` 中的 `TOP_K`（召回数量）、`CHUNK_SIZE`（块大小）、`CHUNK_OVERLAP`（重叠长度）。

**Q6：怎么切换向量化方案？**
在 `.env` 里改 `EMBEDDING_PROVIDER`：`local`（本地 BGE，默认）/ `dashscope`（百炼）/ `hash`（离线哈希）。切换后重新建库。

---

## 七、参考与致谢

- [datawhalechina/llm-universe](https://github.com/datawhalechina/llm-universe)：本项目学习并参考其 RAG 实现思路。
- [DeepSeek API Docs](https://api-docs.deepseek.com/zh-cn/)：对话模型接口。
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)：本地中文向量模型（默认）。
- [fastembed](https://github.com/qdrant/fastembed)：本地向量模型推理运行时（ONNX）。
- [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)：文本分块。
- [阿里云百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/)：可选云端向量化服务。

> 本项目为学习笔记，仅供学习交流使用。
