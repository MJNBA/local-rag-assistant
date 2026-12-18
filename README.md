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

支持两种运行模式：

| 模式 | 触发条件 | 向量化 | 生成答案 |
|---|---|---|---|
| 百炼模式 | 配置了 `DASHSCOPE_API_KEY` | 百炼 `text-embedding-v3` 语义向量 | 百炼 `qwen-plus` 生成式回答 |
| 离线演示模式 | 未配置 Key（默认） | 本地特征哈希向量 | 回显检索到的原文片段 |

**没配置 API Key 也能跑通全流程**，适合先看效果、验证代码；配置 Key 后即切换为真实语义检索与生成。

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
│   ├── embeddings.py          # 向量化（百炼 / 离线哈希）
│   ├── vectorstore.py         # 本地向量库（NumPy 实现）
│   ├── llm.py                 # 大模型生成（百炼 / 离线回显）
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

### 2. 配置（可选，不配置也能跑）

```bash
# 复制配置模板
copy .env.example .env
```

编辑 `.env`，填入阿里云百炼 API Key：

```ini
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx
```

> 获取方式：登录阿里云百炼控制台，创建 API Key。
> 不填 Key 则自动进入**离线演示模式**。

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
   **直接调用百炼的 OpenAI 兼容接口**（`https://dashscope.aliyuncs.com/compatible-mode/v1`）。
2. 原项目使用专业向量库；本项目为便于理解与跑通，**用 NumPy 矩阵内积实现向量检索**，
   公式直观。数据量大后，可平滑替换为 FAISS / Milvus。

---

## 六、常见问题

**Q1：没有 API Key 能跑吗？**
能。默认进入离线演示模式，完整跑通「加载 → 分块 → 向量化 → 检索 → 回答」全流程。

**Q2：离线模式的检索结果看起来不准？**
正常。离线模式用的是轻量特征哈希向量，只用于演示流程；配置百炼 Key 后使用真实语义向量，检索效果会明显提升。

**Q3：切换模式后提示“向量维度不匹配”？**
请在配置 Key 后重新运行一次 `python scripts/build_index.py` 重建索引。

**Q4：想让回答更聚焦？**
可调整 `.env` 中的 `TOP_K`（召回数量）、`CHUNK_SIZE`（块大小）、`CHUNK_OVERLAP`（重叠长度）。

**Q5：能换其他 OpenAI 兼容服务吗？**
可以。在 `.env` 中修改 `DASHSCOPE_BASE_URL` 与 `LLM_MODEL` / `EMBEDDING_MODEL` 即可
（例如 DeepSeek、Moonshot 等兼容接口）。

---

## 七、参考与致谢

- [datawhalechina/llm-universe](https://github.com/datawhalechina/llm-universe)：本项目学习并参考其 RAG 实现思路。
- [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)：文本分块。
- [阿里云百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/)：大模型与向量化服务。

> 本项目为学习笔记，仅供学习交流使用。
