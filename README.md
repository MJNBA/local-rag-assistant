# 本地知识库 RAG 助手（Local RAG Assistant）

一个可运行、可评测、可演示的本地知识库检索增强生成（RAG）助手：支持本地/云端 Embedding、DeepSeek 对话、混合检索 + RRF + MMR、轻量 Agent 工具调用与多轮对话，内置评测体系与单元测试。项目默认**离线可跑**，零 API Key 也能完成「加载 → 清洗 → 切块 → 向量化 → 检索 → 生成」全链路演示。

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Tests](https://img.shields.io/badge/Tests-pytest-brightgreen)

> 亮点：检索层自实现 BM25 词法检索 + 稠密向量，RRF 融合 + MMR 去重；在 40 题评测集上，**hybrid 策略相比 dense 的 Hit@4 提升 15.0 个百分点（0.775 → 0.925，相对 +19.4%，n=40）**，并完整支持知识库外拒答。

## 界面演示

![本地知识库 RAG 助手界面](docs/images/demo.png)

## 架构

```mermaid
flowchart LR
    A[本地文档<br/>txt / md / pdf] --> B[清洗<br/>cleaner]
    B --> C[切块<br/>splitter]
    C --> D[向量化<br/>BGE / 百炼 / 哈希]
    C --> E[词法索引<br/>BM25]
    D --> F[检索<br/>dense / hybrid]
    E --> F
    F --> G[RRF 融合<br/>阈值 + MMR]
    G --> H{LLM 模式}
    H -->|DeepSeek| I[生成回答]
    H -->|离线回显| J[检索片段回显]
    I --> K[Agent 工具调用<br/>search / calculator / time]
```

## 核心特性

- **RAG 全链路**：文档加载、数据清洗、分块、向量化、混合检索、生成，模块解耦，方便替换与评测。
- **检索优化**：稠密向量 + 自实现 BM25 词法检索，RRF 融合；支持相似度阈值过滤与 MMR 多样性重排。
- **评测体系**：内置 46 题评测集（40 道知识库内 + 6 道知识库外拒答题），检索指标（Hit@k、Recall@k、MRR、延迟 P50/P95）与生成指标（关键词覆盖率、拒答率、LLM-as-Judge 相关性与忠实度）齐备，可 A/B 对比不同检索策略。
- **轻量 Agent**：工具调用（知识库检索 / 计算器 / 当前时间）+ 多轮对话，简化 ReAct 循环。
- **多模式可插拔**：DeepSeek（默认）/ 阿里云百炼 / 离线回显；Embedding 本地 BGE（默认）/ 百炼 / 离线哈希。
- **可演示界面**：Streamlit 支持上传文档、重建索引、多轮提问，可视化展示检索片段与工具调用轨迹。
- **工程规范**：pytest 冒烟测试、MIT License、`.env.example` 配置说明、分层模块结构。

## 运行模式

| 场景 | LLM（对话） | Embedding（向量） | 说明 |
|------|-------------|-------------------|------|
| 默认 | DeepSeek | 本地 BGE | 对话走 `deepseek-flash`，向量本地推理、离线可用 |
| 百炼 | 百炼 qwen | 百炼 text-embedding-v3 | 对话 + 向量都走阿里云百炼 |
| 离线 | 离线回显 | 离线哈希 | 零 Key 跑通全链路，适合快速验证 |

> DeepSeek 目前不提供 embedding 接口，因此「默认模式」的向量化仍由本地 BGE 完成；没有安装/下载 BGE 时会自动回退为离线哈希向量。

## 快速开始

```powershell
# 1. 克隆
git clone https://github.com/MJNBA/local-rag-assistant.git
cd local-rag-assistant

# 2. 建虚拟环境并安装依赖（Windows）
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 3. 配置（可选）：复制模板并填 Key，不填则离线演示
Copy-Item .env.example .env

# 4. 建库（自动清洗 -> 切块 -> 向量化 -> 建 BM25 索引）
.venv\Scripts\python.exe scripts\build_index.py

# 5. 命令行提问
.venv\Scripts\python.exe scripts\ask.py "RAG 的流程有哪些步骤？"

# 6. 打开图形界面
streamlit run app.py
```

首次使用本地 BGE 时会自动下载 `BAAI/bge-small-zh-v1.5`（约 90 MB），之后完全离线可用；网络受限时可设置镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## 项目结构

```
local-rag-assistant/
├── app.py                      # Streamlit 演示界面（多轮 + Agent 模式）
├── scripts/
│   ├── build_index.py          # 建库入口
│   ├── ask.py                  # 命令行提问
│   ├── eval_retrieval.py       # 检索评测
│   └── eval_rag.py             # 端到端生成评测
├── src/
│   ├── config.py               # 配置解析与环境变量
│   ├── loader.py               # 文档加载（txt/md/pdf）
│   ├── cleaner.py              # 数据清洗（空白/乱码/去重）
│   ├── splitter.py             # 文本分块
│   ├── embeddings.py           # 本地 BGE / 百炼 / 哈希向量
│   ├── retrieval.py            # BM25 / RRF / 阈值 / MMR
│   ├── vectorstore.py          # 稠密 + 词法混合检索
│   ├── metrics.py              # 评测指标
│   ├── llm.py                  # DeepSeek / 百炼 / 离线回显
│   ├── agent.py                # 轻量 Agent（工具调用 + 多轮）
│   └── rag.py                  # 管线编排
├── data/
│   ├── documents/              # 示例文档（19 篇，覆盖 RAG/检索/Agent/微调等主题）
│   ├── uploads/                # 界面/脚本上传的文档
│   ├── index/                  # 本地索引（不提交 Git）
│   └── eval/questions.jsonl    # 评测集（46 题：40 内 + 6 拒答）
├── tests/                      # pytest 冒烟测试
├── experiments/                # 评测结果与基线
├── requirements.txt            # 运行依赖
├── requirements-dev.txt        # 开发/测试依赖
└── .env.example                # 配置模板
```

## 检索优化

默认 `RETRIEVAL_STRATEGY=hybrid`，在稠密向量之上叠加自实现 BM25 词法检索，用 RRF（Reciprocal Rank Fusion）融合两路分数，再经相似度阈值过滤与 MMR 去重，缓解纯向量检索对专有名词/精确短语的召回不足。

在 40 道知识库内题上的 Top-4 检索对比（`scripts/eval_retrieval.py`，`n=40`）：

| 策略 | Hit@4 | Recall@4 | MRR | 延迟 P50 / P95 |
|------|-------|----------|-----|----------------|
| dense（纯稠密） | 0.775 | 0.762 | 0.652 | 4.6 / 6.7 ms |
| **hybrid（默认）** | **0.925** | **0.912** | **0.767** | 14.8 / 21.8 ms |

> hybrid 通过词法匹配召回 dense 漏掉的专有名词/概念题（如「BM25 相比 TF-IDF」「Bi-Encoder 与 Cross-Encoder」「Hit@K 与 Recall@K」「LLM-as-Judge」）；代价是延迟上升（叠加 BM25 计算）。仍有少量近似概念/多跳题检索失败，见「已知局限」。

## 评测

```powershell
# 检索评测（切换 RETRIEVAL_STRATEGY 做 A/B，生成 JSON 报告）
$env:RETRIEVAL_STRATEGY = "dense"
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split all
$env:RETRIEVAL_STRATEGY = "hybrid"
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split all

# 端到端生成评测：关键词覆盖率 + 拒答率 +（配置 LLM Key 后）LLM-as-Judge
.venv\Scripts\python.exe scripts\eval_rag.py --split all --max-judge 20
```

- 检索指标只统计知识库内题；知识库外题（OOD）用于验证「阈值 + 拒答」是否生效，不计入检索指标。
- 生成评测同时输出 `experiments/manual_review_*.jsonl`，供人工抽检回答与拒答质量。
- 结果基线见 `experiments/baseline.json`，评测设计与指标说明见 `experiments/README.md`。

## 轻量 Agent

配置 LLM Key 后，界面开启「Agent 模式」即可体验工具调用与多轮对话：

- `search_knowledge_base(query)`：检索本地知识库
- `calculator(expression)`：算术计算（AST 白名单，禁止任意表达式求值）
- `current_time()`：当前时间

Agent 使用 DeepSeek 原生 Function Calling（`tools` 参数 + `tool_calls` 循环）解析工具调用，模型按「思考 → 行动 → 观察」循环，最多 4 步内给出答案；对话历史保留最近 10 条消息以控制 token 开销。离线时自动退化为「检索 + 回显」。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

覆盖数据清洗、分块、检索（含 MMR 尺度归一化回归）、评测指标（含拒答检测）与 Agent 工具调用等核心纯函数，当前 **20 passed**。

## 配置说明

主要环境变量见 `.env.example`，核心项如下：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODE` | `deepseek` | 运行模式：`deepseek` / `dashscope` / `offline` |
| `DEEPSEEK_API_KEY` | - | DeepSeek API Key |
| `DEEPSEEK_MODEL` | `deepseek-flash` | 对话模型（可选 `deepseek-v4-pro`） |
| `EMBEDDING_PROVIDER` | `local` | 向量方案：`local` / `dashscope` / `hash` |
| `EMBEDDING_LOCAL_MODEL` | `BAAI/bge-small-zh-v1.5` | 本地向量模型（512 维） |
| `RETRIEVAL_STRATEGY` | `hybrid` | 检索策略：`dense` / `hybrid` |
| `SIM_THRESHOLD` | `0.0` | 相似度阈值（低于该值不召回） |
| `RELEVANCE_THRESHOLD` | `0.30` | 拒答阈值（召回结果最高相关度低于该值则拒答） |
| `MMR_ENABLED` | `1` | 是否开启 MMR 去重 |
| `MMR_LAMBDA` | `0.7` | MMR 相关性与多样性权衡 |
| `CANDIDATE_POOL` | `20` | 融合前候选池大小 |
| `TOP_K` | `4` | 最终召回条数 |
| `CHUNK_SIZE` | `500` | 分块大小（字符） |
| `CHUNK_OVERLAP` | `80` | 分块重叠（字符） |

## 已知局限 / 下一步

当前实现是**可演示、可评测的教学级项目**，距离生产级还有明显差距，投简历/面试时建议如实说明：

- **数据规模小**：示例库 19 篇文档、46 个文本块，评测集 40 道知识库内题 + 6 道拒答题。Hit@4=0.925 是在这一小规模集上的结果，样本量有限，不能外推到大规模知识库。
- **暴力检索上限**：向量检索用 NumPy 全量扫描（O(N)），未接 FAISS/向量数据库的 ANN 索引，百万级文档会出现明显延迟。
- **未接 Reranker**：检索只有「召回 + 阈值 + MMR」，没有 Cross-Encoder 精排，Top-K 精度仍有提升空间。
- **Agent 未系统评测**：工具调用与多轮对话有单元测试与冒烟验证，但缺少端到端 benchmark（成功率/步数/工具调用准确率）。
- **生成指标偏乐观**：关键词覆盖率是离线轻量代理，离线回显会把检索原文整段贴回导致虚高；LLM-as-Judge 的 faithfulness 也因检索上下文本身含答案而偏高，需人工抽检校准（脚本已输出 `manual_review_*.jsonl`）。
- **拒答依赖阈值 + 提示词**：`RELEVANCE_THRESHOLD` 只能确定性拦截相关性很低的题，处于边界的问题主要靠提示词约束模型拒答，存在被绕过/误拒的空间。

下一步优先级建议：接入向量数据库（ANN）与 Reranker → 扩大文档库与评测集（100+ chunks、100+ 题）→ 建立 Agent 端到端评测 → 引入 RAGAS 等成熟评测框架做忠实度/相关性交叉验证。

## 参考

本项目在实现思路上参考了 [datawhalechina/llm-universe](https://github.com/datawhalechina/llm-universe) 的 RAG 教学项目，并在检索、评测、Agent 与工程化上做了扩展：

- [DeepSeek API Docs](https://api-docs.deepseek.com/zh-cn/)：对话模型接口。
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)：本地中文向量模型（默认）。
- [fastembed](https://github.com/qdrant/fastembed)：本地向量模型推理运行时（ONNX）。
- [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)：文本分块。
- [阿里云百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/)：可选云端向量化服务。

## License

[MIT](./LICENSE) © MJNBA
