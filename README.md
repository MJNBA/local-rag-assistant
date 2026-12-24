# 本地知识库 RAG 助手（Local RAG Assistant）

一个**可本地离线跑通、具备企业级评测与工程化纪律**的检索增强生成（RAG）问答系统：支持本地 BGE 向量与混合检索（BM25 倒排 + 稠密向量 + RRF）、可选 Cross-Encoder 精排（Rerank）与 MMR 多样性重排、按源文档 SHA256 的增量索引维护与原子落盘、经 dev 标定的双层拒答阈值、可校验的编号引用定位、DeepSeek / 阿里云百炼对话、原生 Function Calling 轻量 Agent 与多轮对话，内置 Streamlit 可视化界面、120 题检索/生成冻结评测集、36 题 Agent 端到端 Function Calling 评测集、11,137 真实块 FAISS vs NumPy ANN 压测工具、去泄漏的 claim 级 LLM-as-Judge 与 pytest 测试。零 API Key 也可通过「离线回显」完成「加载 → 清洗 → 切块 → 向量化 → 检索 → 生成」全链路验证。

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Tests](https://img.shields.io/badge/Tests-79%20passed-brightgreen)

> **当前规模与基线（`experiments/baseline_p1_2.json`，语料与索引同 `baseline_p1_1.json`）**：59 篇文档（19 篇中文 RAG/Agent 教程 + 40 篇安全/机器学习原版论文）、**6,330 个文本块**、**120 题冻结评测集**（dev 71 / test 49，各含 10 道库外拒答题）。
> 基础混合检索（hybrid）相比纯稠密（dense）的 Hit@4 提升 **+18.03pp（dev）/ +12.82pp（test）**；可选 Cross-Encoder Rerank 进一步把冻结 test 库内 Hit@4 从 **0.795 提升至 0.974（+17.95pp）**，使库内误拒率从 **23.08% 降至 2.56%** 且 OOD 拒答率保持 **100%**——代价是 CPU 精排延迟从约 27 ms 升至约 5.6 s（P50），因此**默认关闭 Rerank，由使用者按需开启**。所有指标、延迟代价、裁判口径变化与剩余失效案例均完整公开。

## 界面演示

![本地知识库 RAG 助手界面](docs/images/demo.png)

## 架构

```mermaid
flowchart LR
    A[本地文档<br/>txt / md / pdf] --> B[清洗与精确去重<br/>cleaner（稀有 bigram 前缀剪枝）]
    B --> C[切块<br/>splitter]
    C --> D[向量化<br/>BGE ONNX（batch=16）/ 百炼 / 哈希]
    C --> E[词法倒排索引<br/>BM25 postings（向量化累加）]
    D --> F[候选召回<br/>dense / hybrid（RRF）]
    E --> F
    F --> R["候选池 CANDIDATE_POOL=20<br/>SIM_THRESHOLD 预筛"]
    R --> P{"RERANK_ENABLED？"}
    P -->|否，默认| G[MMR 去重<br/>相关性 + 向量余弦多样性]
    P -->|是，--rerank| RR["Cross-Encoder 精排<br/>bge-reranker-base ONNX"]
    RR --> G2[MMR 去重<br/>相关性项用 rerank 分]
    G --> H{RELEVANCE_THRESHOLD 判定<br/>按最高 dense 余弦}
    G2 --> H
    H -->|最高相关度不足| I[硬拒答 / 空上下文]
    H -->|通过| J{LLM 模式}
    J -->|DeepSeek / 百炼| K["生成带 [1]/[2] 编号引用回答"]
    J -->|离线回显| L[检索片段回显]
    K --> V[引用编号合法性校验<br/>与来源映射 citations.py]
    K --> M[轻量 Agent<br/>原生 Function Calling]
    K -.评测时.-> JD["Claim 级去泄漏 Judge<br/>judge.py（relevance 与 faithfulness 分离）"]
```

## 核心特性

- **混合检索与算法等价的高效实现**
  - 自实现 BM25（倒排索引 `postings` + 静态权重因子预算 + NumPy 向量化累加），与朴素逐文档扫描公式等价（单测断言最大绝对误差 `< 1e-5`）；
  - 稠密向量与 BM25 分数经 RRF 融合，叠加 `SIM_THRESHOLD` 过滤与 `MMR` 多样性重排（MMR 前对分数做 min-max 归一化，防止 RRF 分数与余弦相似度尺度错配导致多样性项挤掉高相关候选）；
  - 精确 chunk 去重：用稀有度全局排序的**单边 bigram 前缀鸽巢剪枝**加速 Jaccard 比较，不损失任何一对候选（单测与朴素 O(N²) 实现逐项对拍完全一致）；
  - 向量库指纹缓存：按索引文件 `mtime/size` 缓存已加载的 `VectorStore` 与 BM25 倒排表，避免每次查询重载几千条 JSON 与重建索引（索引重建后自动失效重载）。
- **可选 Cross-Encoder 精排（按需开启）**
  - 基于 `fastembed.rerank.cross_encoder.TextCrossEncoder`（`BAAI/bge-reranker-base`，ONNX CPU 推理，**不依赖 PyTorch**）；
  - 固定顺序为 **候选召回 → Rerank 精排（对池内全部候选打分）→ MMR 去重 → Top-K**：精排放进候选池后、MMR 前，MMR 的相关性项用精排分（min-max 归一化），多样性项仍用向量余弦，避免先 MMR 截断把精排能捞回的证据块提前丢掉；
  - 默认 `RERANK_ENABLED=false`（零 1GB 额外下载、检索保持毫秒级），需要更高召回时通过 `--rerank` 或环境变量开启。
- **引用定位与去泄漏的 Claim 级 LLM-as-Judge**
  - 开启 `CITATION_ENABLED`（默认开）时，Prompt 给检索块编号 `[1]..[K]` 并要求模型在事实后标注编号；代码层用 `citations.py` 校验编号是否越界（如引用不存在的 `[9]`）并把引用映射回 `source + chunk_index + quote`（可通过 `rag.query_detail()` 获取 `cited_sources` 与 `citation_check`）；同时用负向后顾排除题干自带的“文献[67]”等非上下文编号；
  - Judge（`src/judge.py`）拆成两次独立调用消除答案泄漏：`relevance` **只看问题+回答**（不看参考资料，避免给照抄资料但没答问题的回答虚高分），`faithfulness` **只看参考资料+回答**（不给问题，逐条列出 `supported_claims` / `unsupported_claims` 后由代码按公式算分，不让模型自己拍总分）；
  - 纯拒答零事实主张按约定记 `faithfulness=5.0`，因此汇总同时报告 `mean_unsupported_claim_ratio_with_claims`（有主张样本的未支撑比例）与 `effective_answer_rate_rel_ge4_and_not_refused`（`rel≥4` 且未拒答的有效回答率），防止“全拒答刷高忠实度均值”的误读。
- **面向真实多文档库的评测体系**
  - 120 题冻结评测集（100 库内 + 20 库外），固定 `dev` / `test` 划分与 SHA256 清单（`data/eval/split_manifest.json`），锁定 `tuning_allowed_split="dev"`；
  - 新入库的 40 篇外部论文按固定随机种子 20/20 隔离分给 dev/test（文档级零交叉），避免同源内容泄漏；原 46 题保持原划分不动并用规范哈希锁定；
  - 指标覆盖检索（Hit@4、Recall@4、MRR、P50/P95 延迟）与端到端生成（拒答率、库内纯误拒/半拒答细分、硬阈值拦截率、关键词覆盖率、引用合法性、claim 级 judge 与有效回答率），支持逐题 JSONL 落盘与可填写的抽检 CSV 导出。
- **轻量 Agent 与多轮对话（含真实 E2E 评测）**：DeepSeek 原生 Tool Calling（`tools` + `tool_calls` 循环，最多 4 步），内置知识库检索 `search_knowledge_base`、安全算术 `calculator`（AST 白名单解析，限制长度与指数，禁 `eval`）与 `current_time`；
  - **可审计轨迹与异常兜底**：每次工具调用记录 `tool`、`args`（参数摘要，单值截断至 120 字符）、`args_parse_ok`、`ok`、`result_preview`（前 80 字符）；工具内部异常（如索引缺失、表达式非法）由 `_execute_tool_safe` 捕获并以 `错误：...` 文本回传模型，不会直接崩溃中断整轮对话；
  - **有界且不破坏协议的历史**：跨轮 `self.history` 只保存 `user`/`assistant` 最终文本对（不把 `tool` 消息或中间 `tool_calls` 写入跨轮历史，因此滑动截断永远不会切断 API 要求的 tool 配对），上限 `MAX_HISTORY_MESSAGES=10` 条并保证首条为 `user`；
  - **会话级 token 用量统计**：每个 `Agent` 在 `__init__` 中复用同一个 `self.llm` 客户端实例，`total_usage` 累计 `prompt_tokens`/`completion_tokens`/`total_tokens`、缓存命中与未命中 token（`prompt_cache_hit_tokens`/`prompt_cache_miss_tokens`）及请求/失败次数，不改变 `chat`/`chat_with_tools` 原有返回签名。
- **多模式可插拔**：LLM 支持 DeepSeek（默认 `deepseek-chat`）/ 百炼 qwen / 离线回显；Embedding 支持本地 BGE ONNX（默认）/ 百炼 / 离线哈希。
- **可演示界面与工程规范**：Streamlit 支持上传文档、重建索引、多轮对话与展示检索片段/工具轨迹；pytest 单测 + MIT License + `.env.example`。

## 运行模式

| 场景 | LLM（对话） | Embedding（向量） | 说明 |
|------|-------------|-------------------|------|
| 默认（DeepSeek） | `deepseek-chat`（非推理模型） | 本地 BGE `BAAI/bge-small-zh-v1.5` | 对话走 DeepSeek API，向量在本地 ONNX CPU 推理（离线可用） |
| 阿里云百炼 | 百炼 qwen 系列 | 百炼 `text-embedding-v3` | 对话与向量均走百炼接口 |
| 离线 | 离线回显（拼接检索原文） | 离线哈希向量 | 零 Key、零下载跑通流程 |

> **为什么 DeepSeek 默认模型选 `deepseek-chat` 而不是 `deepseek-flash`？**
> 实测（2026-12）当前后端对 `deepseek-flash` 默认开启推理：在结构化 JSON 出题/批量生成任务中（`max_tokens=1600–2200`），返回 `finish_reason='length'` 且 **`reasoning_tokens` 吃满全部预算、`content` 为空字符串**，首轮 60 题仅成功解析 6 题。切换为通用非推理模型 `deepseek-chat` 后，`reasoning_tokens=0`、JSON 输出完整，**60/60 题在约 2 秒内完成**，单题问答端到端均值约 **0.98 s**。这也避免了推理 token 挤占最终输出。如需通过环境变量显式切换其他模型，设置 `LLM_MODEL` 即可（兼容 OpenAI 接口的模型名均透传）。

## 快速开始

```powershell
# 1. 克隆与虚拟环境
git clone https://github.com/MJNBA/local-rag-assistant.git
cd local-rag-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 2. 配置（可选：填 DEEPSEEK_API_KEY 启用真实 LLM；不填默认仍可离线检索回显）
Copy-Item .env.example .env

# 3. 校验语料完整性（仓库自带 40 篇论文提取文本 + SOURCES.json SHA256 清单，无需外部 Zotero）
.venv\Scripts\python.exe scripts\sync_zotero_corpus.py

# 4. 全量建库（59 篇约 6,330 块，CPU 本地嵌入实测约 471 s）
.venv\Scripts\python.exe scripts\build_index.py

# 5. 命令行提问或启动图形界面
.venv\Scripts\python.exe scripts\ask.py "RAG 的流程有哪些步骤？"
streamlit run app.py
```

首次使用本地 BGE 会自动下载 `BAAI/bge-small-zh-v1.5`（约 90 MB，ONNX 模型），之后完全离线；网络受限时可设置镜像 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。

### 开启 Cross-Encoder 精排与引用定位

```powershell
# 单次命令开启精排（自动触发 bge-reranker-base 模型下载，约 1.1 GB ONNX）
.venv\Scripts\python.exe scripts\eval_retrieval.py --split dev --strategy hybrid --rerank

# 或在 .env / 环境变量中全局开启（引用定位 CITATION_ENABLED 默认已开）
$env:RERANK_ENABLED = "1"
.venv\Scripts\python.exe scripts\ask.py "LoRA 与 RAG 有什么区别和互补点？"

# 端到端评测：显式指定精排、引用与 judge 模式，并导出可填写抽检 CSV
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 --rerank --citations --judge-mode claim `
  --out experiments/gen_test_rerank.json --review-out experiments/gen_test_rerank_review.jsonl `
  --csv-out experiments/gen_test_rerank_audit.csv
```

> **Reranker 大模型下载排障（真实踩坑记录，Windows + `fastembed 0.7.4` + `huggingface_hub 1.8.0` 实测）**
> `BAAI/bge-reranker-base` 的 `onnx/model.onnx` 单文件达 **1,112,459,588 字节（约 1.04 GiB）**，默认下载链路在部分网络下会失败：
> 1. 镜像站 `hf-mirror.com` 对该大文件可能返回出口流量配额限制并卡在 0 字节；
> 2. 走代理时 `huggingface_hub` 默认的 `hf_xet` 分块协议易在中途读取超时；且 `fastembed 0.7.4` 内部收集文件元数据时用文件名（`model.onnx`）匹配仓库路径（`onnx/model.onnx`），**子目录文件匹配不上**，会导致文件尚未下完就误判下载完成，随后 ONNXRuntime 报 `NoSuchFile`。
>
> 可靠做法：关闭 `hf_xet`、直连官方源（配自己的代理），用官方 `hf_hub_download` 按 HTTP 断点续传直接拉取目标文件（读取超时会自动 resume）：
> ```powershell
> $env:HF_ENDPOINT = "https://huggingface.co"
> $env:HF_HUB_DISABLE_XET = "1"
> $env:HTTPS_PROXY = "http://127.0.0.1:7890"   # 按本机实际代理端口修改
> .venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; p = hf_hub_download('BAAI/bge-reranker-base', filename='onnx/model.onnx'); print(p)"
> ```
> 下载完成后设 `$env:RERANK_ENABLED = "1"` 即可正常本地加载（模型加载约 6–7 s，只做一次）。本项目不提供上传私人代理配置，上述端口仅为示例。

> **嵌入批大小为什么默认 `EMBEDDING_BATCH_SIZE=16`？**
> 中文 BGE 分词器对英文论文中的 LaTeX 公式与长单词切分很碎（约 460 字符对应 250–350 token）。CPU 实测 fastembed 默认 `batch_size=256` 时后台建库进程 RSS 峰值冲到 **4.6 GB** 且超过 15 分钟未完成；固定样本压测中，`batch=16` 峰值 RSS **664 MB**、吞吐 **13.7 chunks/s**（最快），`batch=32` 为 1,175 MB / 11.6 chunks/s，`batch=64` 为 2,126 MB / 10.5 chunks/s。小批次反而同时拿到**最低内存与最高吞吐**。

## 项目结构

```
local-rag-assistant/
├── app.py                          # Streamlit 演示界面（多轮 + Agent 模式 + 上传建库）
├── scripts/
│   ├── build_index.py              # 建库入口（--incremental 按源文档 SHA 增量更新 / 指纹不符自动回退）
│   ├── bench_incremental.py        # 真实语料增量压测（在临时副本上跑，硬校验与全量一致且不触碰原库）
│   ├── bench_ann.py                # 万级真实块 ANN 压测（NumPy 暴力 vs FAISS FlatIP / IVFFlat，--pool-only / --rebuild-pool）
│   ├── eval_agent.py               # Agent 端到端 Function Calling 评测（支持 --env-file、--run-tag、逐题原子写审计 JSONL）
│   ├── tune_threshold.py           # 拒答阈值 dev 网格扫描（代码层强制 dev，拒绝 test 调参）
│   ├── eval_threshold.py           # 阈值单点复核（对 dev 选定阈值在 test 跑一次报告，不选参）
│   ├── ask.py                      # 命令行提问
│   ├── sync_zotero_corpus.py       # Zotero PDF 只读提取同步 / 默认离线 SHA256 完整性校验
│   ├── eval_retrieval.py           # 检索评测（--strategy / --split / --rerank / --out）
│   └── eval_rag.py                 # 端到端生成评测（--rerank / --citations / --judge-mode / --csv-out）
├── src/
│   ├── config.py                   # 环境变量与运行配置
│   ├── loader.py                   # 文档加载（.txt / .md / .pdf，PDF 用 pypdf）
│   ├── cleaner.py                  # 清洗与精确前缀剪枝去重
│   ├── splitter.py                 # 文本分块（默认读 config 500/80，可选 chunk_size/chunk_overlap 参数）
│   ├── embeddings.py               # 本地 BGE（可控 batch_size）/ 百炼 / 哈希向量
│   ├── rerank.py                   # Cross-Encoder Reranker（fastembed ONNX，惰性加载与缓存）
│   ├── retrieval.py                # BM25 倒排向量化 / RRF / 阈值 / MMR
│   ├── vectorstore.py              # 向量、混合与精排检索（第一层 SIM_THRESHOLD 预筛与全过滤回退）
│   ├── ann.py                      # ANN 压测池构建/缓存校验、查询采样、FAISS 读写异常封装与 Recall/延迟测量
│   ├── incremental.py              # manifest 管理、按源文档 SHA 增量更新与原子写盘
│   ├── thresholds.py               # 阈值离线曲线扫描、Youden J 精确平局比较与 dev 防泄漏保护
│   ├── citations.py                # 引用上下文编号、合法性校验与片段映射
│   ├── judge.py                    # 去泄漏 Claim 级 LLM-as-Judge 与抽检 CSV 导出
│   ├── metrics.py                  # 检索与生成评测指标
│   ├── llm.py                      # OpenAI 兼容接口 / 离线回显（含 token usage 与缓存命中累计）
│   ├── agent.py                    # 原生 Function Calling Agent（AST 计算器 + trace args + 异常兜底 + 有界历史）
│   └── rag.py                      # 管线编排（query_detail / retrieve / 带文件指纹的索引缓存）
├── data/
│   ├── documents/                  # 59 篇语料（19 .md 教程 + 40 .txt 论文提取文本 + SOURCES.json）
│   ├── uploads/                    # 运行时上传文档（不入库）
│   ├── index/                      # 本地索引二进制与 manifest（不入库，可一键重建）
│   ├── ann_bench/                  # ANN 压测池向量与索引缓存（本地不入库，bench_ann.py 自动构建）
│   └── eval/
│       ├── questions.jsonl         # 120 题冻结检索/生成评测集
│       ├── agent_tasks.jsonl       # 36 题 Agent 端到端评测任务集（含 gold 溯源引文，仅审计用、不送入模型）
│       ├── split_manifest.json     # 划分清单、哈希锁、随机种子与来源溯源
│       └── question_evidence.jsonl # 逐题证据引文（仅审计用，评测代码不读取）
├── tests/                          # pytest 测试（79 项，外部模型与网络全部隔离）
├── experiments/                    # 冻结基线 JSON、抽检报告/CSV 与实验说明
├── docs/plans/p1.md                # 评测与改进预注册方案（含规则冻结锁与实施后留痕）
├── requirements.txt
├── requirements-dev.txt
├── requirements-optional.txt       # 可选压测依赖（faiss-cpu 锁定版本，仅 ANN 对比需要）
└── .env.example

## 语料来源与可复现性说明

`data/documents/` 由两部分构成：
1. **19 篇中文 Markdown 教程**（编号 `01`–`19`）：原创整理的 RAG、向量检索、Agent、微调与评测笔记，正文未改动。
2. **40 篇英文/中文机器学习与 AI 安全论文提取文本**（编号 `20`–`59`）：来自维护者本地 Zotero 文献库中的**原版 PDF**（剔除机器翻译衍生文件 `.zh-CN.`/`.dual.`/`.mono.` 并按标题去重），只读提取正文文本。

论文文本处理规则（脚本：`scripts/sync_zotero_corpus.py`）：
- 用 `pypdf` 逐页提取，保留 `[Page N]` 页码分隔标记便于溯源定位；遇到正文过半后的独立 `References` 标题即截去参考文献列表；
- 只把 UTF-8（LF 换行，由 `.gitattributes` 锁定）的 `.txt` 文本入库，**不把上百 MB 原始 PDF 二进制提交到 Git**；
- `data/documents/SOURCES.json` 逐篇记录标题、作者出处/发表 venue、日期、DOI、页数、字符数、原 PDF SHA256、提取文本 SHA256、Zotero 附件键与版权归属（**版权归原作者与出版方所有，此处仅作学术评测与本地复现用途**）；
- 默认运行 `scripts/sync_zotero_corpus.py` 做**离线哈希校验**（校验 `.txt` 与 `SOURCES.json` 逐字节一致），普通用户克隆仓库后无需安装 Zotero 即可完整建库；维护自己的 Zotero 库时可用 `--zotero-dir <你的Zotero目录>` 参数在只读模式下重新提取（脚本内不写死个人路径）。

## 检索基线、Rerank 对照与扩规模实验

### 1. 基础混合检索基线（59 篇 / 6,330 chunks，Top-4，`k=4`，无 Rerank）

| 数据划分 | 策略 | 库内题数 | Hit@4 | Recall@4 | MRR | 延迟 P50 / P95 (ms) |
|---------|------|---------|-------|----------|-----|---------------------|
| dev | dense | 61 | 0.705 | 0.705 | 0.592 | 18.2 / 56.4 |
| dev | **hybrid** | 61 | **0.885**（+18.03pp） | **0.885** | **0.786** | 20.8 / 30.3 |
| test（冻结） | dense | 39 | 0.667 | 0.654 | 0.553 | 20.9 / 35.2 |
| test（冻结） | **hybrid** | 39 | **0.795**（+12.82pp） | **0.782** | **0.714** | 21.3 / 32.3 |

工程侧两个影响延迟的关键点（已通过诊断拆解验证）：
- **向量矩阵内积不是当前瓶颈**：6,330×512 的 NumPy 矩阵乘单次 P50 仅 **0.67 ms**，查询向量化 P50 约 **7.5 ms**；暴力向量扫描在千级块上开销很小，上 ANN（如 FAISS）的主要价值在万/十万级以上规模。
- **倒排表的 Python 内层循环才是混合检索尾延迟元凶**：BM25 若用 Python `for` 遍历高频词 posting 并逐个做 NumPy 标量索引，单次查询打分 P50 高达 **28.1 ms**（`to`/`weights` 等词 posting 可达数千条）。改为预算每个 posting 的静态权重因子并用 `scores[docs] += idf * factors` 向量化累加后，在**不改变任何 Hit@4 / MRR 结果**的前提下，hybrid 的 P95 延迟从约 **125.9 / 155.2 ms（dev/test 首轮实测）** 降到 **30.3 / 32.3 ms**。
- 每次查询调用 `rag.retrieve()` 还会通过文件 mtime 指纹复用内存中的向量矩阵与 BM25 对象，避免重复 `load()`（全量 `load()` 一次约 1.74 s）。

### 2. 为什么旧基线的 `Hit@4 = 0.925` 没有保留成主亮点？（规模漂移实证）

早期基线（保留在 `experiments/baseline.json`，标记为 `legacy_19docs_46chunks`）只有 19 篇中文笔记、46 个块。用**完全相同的原 46 题**在新建的 6,330 块索引上做跨规模对照测试（脚本同源配置）：

| 语料与索引规模 | 统计子集 | dense Hit@4 / MRR | hybrid Hit@4 / MRR |
|---------------|---------|-------------------|--------------------|
| 早期 19 篇 / 46 chunks（历史基线） | 全量 40 库内题 | 0.775 / 0.652 | **0.925 / 0.767** |
| 当前 59 篇 / 6,330 chunks（块数放大 ~137 倍） | 同一组 40 库内题 | 0.725 / 0.625 | **0.850 / 0.723** |

结论：即使题目一字不改，库内干扰文档从 46 块增至 6,330 块后，Top-4 混入同主题干扰块的概率显著上升，hybrid Hit@4 下降 **7.5pp**。这也是本项目建立冻结 dev/test 与多论文混合库的原因——**小规模干净笔记上的 0.925 不能外推到真实论文库**。

### 3. Cross-Encoder Rerank 公平 A/B（同一 6,330 chunks 索引、同一冻结题目，未重建索引）

固定 `CANDIDATE_POOL=20`、`MMR_ENABLED=1 (λ=0.7)`、`RERANK_BATCH_SIZE=1`、`RERANK_THREADS=4`（本机 CPU 压测最优且长尾最小；Cross-Encoder 逐对独立注意力，batch_size 不改变排序语义），在同一进程内先后评测 `hybrid` 对照臂与 `hybrid + rerank` 实验臂（完整数据见 `experiments/baseline_p1_2.json`）：

| 划分 | 臂 | 库内 Hit@4 | Recall@4 | MRR | 检索 P50 / P95（含精排墙钟） | 新增命中 / 掉出 |
|------|----|-----------|----------|-----|---------------------------|----------------|
| dev（61 题） | hybrid 同会话对照 | 0.885 | 0.885 | 0.786 | 30.8 / 45.0 ms* | — |
| dev（61 题） | **hybrid + rerank** | **1.000**（61/61，+11.48pp） | **1.000** | **0.951**（+0.165） | 8,401 / 12,751 ms | 新命中 7 题，**掉出 0 题** |
| test（39 题，冻结） | hybrid 同会话对照 | 0.795 | 0.782 | 0.714 | 26.7 / 37.3 ms* | — |
| test（39 题，冻结） | **hybrid + rerank** | **0.974**（38/39，+17.95pp） | **0.962** | **0.962**（+0.248） | 5,609 / 11,389 ms | 新命中 7 题，**掉出 0 题** |

\* 同会话对照延迟比 `baseline_p1_1.json` 历史冻结值（dev 20.8/30.3 ms、test 21.3/32.3 ms）高约 5–10 ms（同机后台评测任务轻量开销），两组数值均如实保留；Rerank 臂延迟约为对照臂的 **200–280 倍**（且跨题一致，不是毫秒级测量噪声能解释的）。

**为什么精排有效，以及它在证据块层面的真实作用**（针对 29 道新增 test 库内题核查 `evidence_quote`）：
- **文档级命中 ≠ 证据块命中**：无 Rerank 时 29 题里期望文档进 Top-4 的有 24 题（82.8%），但包含完整 `evidence_quote`（去全部空白后严格匹配）的**单个块**进 Top-4 的只有 **14 题（48.3%）**；开启 Rerank 后，文档级命中升至 **28/29（96.6%）**，严格单块证据命中率升至 **23/29（79.3%，+31.0pp）**。若兼容切块截断（前 60 个去空白字符匹配），证据块命中为 **24/29（82.8%）**，且命中的块**全部排在第 1 名（21 次）或第 2 名（3 次）**。
- **分组收益均衡**：dev 中文题干 Hit@4 从 0.900→1.000、英文题干 0.871→1.000；test 中文题干 0.750→1.000（n=12）、英文题干 0.815→0.963（n=27）；口语化题（`colloquial`）dev/test 均升至 1.000。
- **默认不开启的工程权衡**：Cross-Encoder 要把每个候选块与问题拼成一对完整过 Transformer 注意力。实测 20 个候选（每块约 470 字符）中文候选耗时中位 **9.7 s**、英文候选 **4.6 s**（`threads=4, bs=1`）。这换来的是精排后引用片段几乎精准落在前两名，但对延迟敏感的交互场景代价过高——因此系统把精排做成显式开关（默认关），并把结果完整披露给使用者按场景选择。

## 评测协议与端到端基线

### 运行命令

```powershell
# 检索评测（dev 用于分析，test 用于冻结后报告；--rerank / --no-rerank 控制精排）
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev --strategy dense
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev --strategy hybrid
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split test --strategy hybrid --rerank

# 端到端生成评测（需 DEEPSEEK_API_KEY；逐题实时写入 --review-out 防丢数据）
# --judge-mode claim（默认，去泄漏逐条主张核查）或 legacy（旧版单次混合 judge，仅用于复现旧基线）
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 --judge-mode claim --citations `
  --out experiments/gen_test.json --review-out experiments/gen_test_review.jsonl
```

### 评测集构成与划分纪律（详见 `experiments/README.md`）

- **总量 120 题**：`q-0001`–`q-0046` 为原始 46 题（40 库内 + 6 OOD，`split` 原样保留，规范 JSON 的 SHA256 锁在单测中）；`q-0047`–`q-0106` 为 60 道新增库内题（`single_hop` 30 + `colloquial` 30，由 `deepseek-chat` 按原文引文生成并硬校验）；`q-0107`–`q-0120` 为 14 道人工编写 OOD 拒答题（与原有 6 道合计 20 道 OOD）。
- **划分**：`dev` = 71 题（61 库内 + 10 OOD），`test` = 49 题（39 库内 + 10 OOD）。随机种子 `20261224`；40 篇新外部论文按 20/20 分给 dev/test，新题严格随所属论文走，保证新论文在 dev/test 之间零交叉（原 19 篇教程因保留原题划分仍在两侧出现，已在 manifest 与 `baseline_p1_1.json` 中显式披露）。**`tuning_allowed_split = "dev"`，任何阈值/Prompt 调优不得使用 test。**
- **质检透明度**：题库质检方式为**程序硬校验 + 维护者抽样自检（15 题，非第三方盲标）**，详见 `experiments/p1_1_manual_audit.md`（抽检未发现引文造假或事实幻觉，披露了 5 处关键词断词/跨语言/指代瑕疵并冻结保留）。

### test 集历史前测基线（无 Rerank、无引用、旧口径 Judge，`RELEVANCE_THRESHOLD=0.30`）

这是接入精排与 claim judge 之前的参照基线（完整数据见 `experiments/baseline_p1_1.json`）。生成模型与 Judge 模型均为 `deepseek-chat`，覆盖 test 全部 39 道库内题 + 10 道 OOD 题：

| 指标 | 实测值 | 解读 |
|------|-------|------|
| OOD 拒答率（10 题） | **1.000** | 库外问题全部明确拒答 |
| 库内误拒率（39 题） | **0.231**（9/39） | 新库规模下暴露的真实问题，归因见下文 |
| 硬阈值拦截导致的 OOD 空召回率 | **0.000**（0/10） | `RELEVANCE_THRESHOLD=0.30` 在新分布下**一次未触发**，OOD 全靠 LLM Prompt 软拒答 |
| 关键词覆盖率 `keyword_coverage` | **0.295**（新题子集 0.138 / 原题子集 0.750） | 字面匹配受跨语言与 PDF 断词严重影响，不能单独代表回答质量 |
| LLM-as-Judge 相关性 / 忠实度（旧口径） | **4.15 / 5** 与 **4.59 / 5**（n=39） | 修复前 judge 把参考资料一起给裁判，忠实度存在上下文偏乐观偏差 |

### 误差归因（本项目最有价值的实测结论）

对 test 库内 9 道误拒逐题拆解，没有“拍脑袋调 Prompt”，而是分层定位到三个独立机制：

1. **检索硬阈值没有背锅，9/9 全部是 LLM 软拒答**：这 9 道题的 `RELEVANCE_THRESHOLD` 过滤结果都非空（全部召回了 4 个块）。其中 **4 题期望来源论文根本没进 Top-4**（检索没召回正确文档，模型收到无关上下文后遵守 Prompt 诚实拒答，属于正确的防幻觉行为）；另外 **5 题期望来源文件名已在 Top-4 中**。
2. **「文档级 Hit@4」严重高估了「证据块级命中率」**：在 29 道新增 test 库内题上，**期望文档出现在 Top-4 的比例是 82.8%，但真正包含 `evidence_quote` 的那个 chunk 进入 Top-4 的比例只有 48.3%（落差 34.5pp）**。原因是长论文切了上百块，摘要/引言块词面与问题重合度高、抢占了 Top-4 名额，而含具体答案的实验段落排在 5 名开外。
3. **500 字符硬切导致“句首残句”，即使证据块排第 1 也会误拒**：例如 `q-0062`、`q-0076` 的含证据 chunk 排在第 1 名（dense 相似度 0.806 / 0.765），但固定 500 字符切块让块首变成小写开头的半句话（如 `any sample from a class...`，缺少前文定义的 `VCB` 缩写或上下文），再叠加 `SYSTEM_PROMPT` 中严格的“资料不足必须说资料中未找到相关内容”，模型选择保守拒答。此外，部分新题省略了方法/论文限定词（如 `all of the attacks`），在 40 篇同主题论文库中引发跨文档歧义。

### Rerank、引用定位与 Claim 级 Judge 端到端对照（冻结 test 49 题）

为回答“误拒到底是模型 Prompt 太严、裁判打分虚高，还是检索没把证据送到手边”，我们在**同一批 test 49 题**上做了三组受控实验，并额外增加了一组**旧答案重评消融**（生成 `deepseek-chat` `temperature=0.2`，judge `temperature=0.2`；所有行 OOD 拒答率均为 **10/10 = 100%**）：

| 组别 | 检索与 Prompt 配置 | Judge 口径 | 库内误拒率（39 题） | 关键词覆盖 | 相关性 / 忠实度（1–5） | 有效回答率（rel≥4 且未拒答） | 单题检索+生成均值 |
|------|------------------|-----------|--------------------|-----------|-----------------------|----------------------------|------------------|
| P1-1 历史前测 | `hybrid` 无引用 | legacy（看题+资料+答案，单次打分） | **23.08%**（9/39） | 0.295 | 4.15 / 4.59 | 未单列 | 0.98 s |
| Run C（旧答案重评消融） | **逐字不变沿用 P1-1 的旧答案与上下文**（49/49 来源完全一致） | 左半列：重跑 legacy；换 claim judge 后为 rel **3.92** / faith **4.90** | 与 P1-1 相同（同批答案） | — | 重跑 legacy：4.13 / 4.56（波动仅 0.026） | 未单列 | 0（复用旧答案） |
| Run A | `hybrid`（无 Rerank）+ 引用 Prompt | **claim judge**（去泄漏） | **23.08%**（9/39：5 纯拒答 + 4 半拒答） | 0.286 | **4.18 / 4.97**（零主张 5 题） | **76.92%**（30/39） | 0.88 s |
| Run B | **`hybrid + rerank` + 引用 Prompt** | **claim judge**（去泄漏） | **2.56%**（1/39，纯拒答 1、半拒答 0） | 0.368 | **4.77 / 5.00**（零主张 1 题） | **97.44%**（38/39） | **8.35 s** |

**从这组对照能得出的可靠结论（以及不能得出的误读）**：

1. **库内误拒的主因被证实是“证据块没进 Top-4”，不是 Prompt 太严**：只加引用 Prompt、不换检索（Run A）库内误拒率纹丝不动（23.08%，9 题中仅 2 题换了位置）；加入 Rerank 精排（Run B）直接把误拒压到 **2.56%**，原本误拒的 LoRA 原理、VCB 细节、3×3 棋盘触发器位置等 8 道题全部变成带正确引用的准确回答（rel=4~5），同时 **OOD 拒答率 10/10 一点没掉**。
2. **Judge 去泄漏确实消除了“照抄资料虚高分”，但“忠实度均值”不能单独看**：
   - Run C 用同一批旧答案重跑 legacy judge，分数仅差 0.026（4.15→4.13），说明 `deepseek-chat` 在 `temperature=0.2` 下的裁判随机噪声很小；
   - 换 claim judge 后，relevance 从 4.13 降到 **3.92**——因为 relevance 不再看到参考资料，不再给“复述了资料里某段话但没回答用户问题”的答案打高分（更严格、更真实）；
   - faithfulness 反而升到 4.90（Run A 4.97、Run B 5.00），**这不是幻觉变少了，而是纯拒答没有事实主张、按约定记了满分 5.0**。真正有信息量的是**有事实主张样本的未支撑主张比例**：P1-1 旧答案换 claim judge 后是 **3.07%**，Run A 是 **0.74%**（有主张的 34 题平均 faith 4.97），Run B 是 **0.00%**（有主张的 38 题平均 faith 5.00）。说明这个系统在 Prompt 约束下本来就很少编造，核心痛点一直是漏召导致的“拒答/半拒答”。这也是我们把**有效回答率（rel≥4 且未拒答）**放在核心指标位置的原因：同 judge 同 Prompt 下它从 Run A 的 **76.92% 提升到 Run B 的 97.44%（+20.51pp）**。
3. **引用定位质量与解析器 bug 留痕**：Run A（修复后离线重算）与 Run B 的非拒答**引用标注率均为 100%**、**无越界引用率均为 100%**，OOD 拒答引用标注率均为 0%（不乱标引用）。
   - **诚实披露一处评测代码 bug**：Run A 首轮运行出现 1 例“越界引用”（非拒答无越界率显示 96.7%）。核查发现题干《文献[67]为了避免模型泄露……》中的 `[67]` 是论文参考文献编号，模型正确复述了 `文献[67]` 并单独标注了真正的上下文引用 `[3]`，但我们的正则把 `[67]` 也当成了上下文编号。按预注册纪律**只修代码 bug、不改判据、不重写模型回答**：在 `citations.py` 正则中加入 `(?<!文献)(?<!论文)` 负向后顾并补回归单测，对原始已落盘答案离线重算后无越界率恢复真实的 **100%**（原始首轮输出 JSON 原样保留在本地备查，`baseline_p1_2.json` 同时记录修复前后值）。
4. **唯一剩余的 1 道库内误拒（`q-0081`）归因**：问题是 *What is the purpose of textual backdoor attacks?*，答案是诚实的“资料中未找到关于文本后门攻击目的的直接说明”（rel=2，无引用）。检查其 Top-4 块：分别是相关工作、样例表格、另一篇论文参考文献和防御段落，**确实不含答案定义句**（且该证据句在 PDF 提取时带断词 `mod- els`）。这属于检索残余漏召下合理的诚实拒答，优于胡编目的；进一步治理依赖后续阈值标定、英文/多语言检索优化与 PDF 断词清洗。
5. **关键词覆盖率仍只作辅助参考**：从 0.295 升到 0.368 有改善但绝对值低，主要因为回答固定用中文（如“虚拟提示注入”）而标准答案是英文关键词（如 `virtual prompt injection`），加上 PDF 断词连字符。语义质量请以 claim judge + 引用映射 + 抽检报告为准。

### 引用与忠实度抽检报告

- 配套文件：[`experiments/p1_2_human_audit.csv`](experiments/p1_2_human_audit.csv)（UTF-8 BOM，Excel 直接打开，共 **65 行**）与 [`experiments/p1_2_manual_audit.md`](experiments/p1_2_manual_audit.md)（含逐条审阅备注明细）。
- **两类行严格分开标识**：前 **49 行**是 Run B 全部 test 输出模板，`人工判定` 与 `人工备注` **全部留空**，供使用者/维护者本人复核填写；末尾 **16 行**为分层抽取的代表案例（Run B 11 题 + Run A 5 题，覆盖中英文、半拒答、纯拒答、文献编号歧义与 OOD），由 **AI 助手对照引用原文片段逐条核查**填写，`记录来源` 列明确标注“AI 对照引用原文审阅样例……非人类盲标”——**不冒充第三方人类盲标，也不冒充维护者本人已完成的标注**。
- 审阅结论：16 条样例的模型真实上下文引用编号均落在合法范围内且指向正确片段；在“事实是否被引用原文支撑”这一忠实度维度上 16/16 与 claim judge 一致（其中 2 条纯拒答零主张样本需配合 relevance 理解“没编造 ≠ 答对了”）。

## 拒答阈值标定与两层阈值分工

### 1. 两层阈值各自管什么（代码职责严格分离）

| 层级 | 参数 | 生效位置 | 判定规则 | 触发后的行为 |
|------|------|---------|---------|-------------|
| 第一层：候选预筛 | `SIM_THRESHOLD`（默认 `0.0`） | `src/vectorstore.py` `VectorStore.search` | 稠密余弦 `dense >= SIM_THRESHOLD` 的候选保留，进入 RRF 融合与候选池排序 | **若全部被过滤，回退取 `dense` 前 `CANDIDATE_POOL` 个候选**，保证候选池非空，不直接拒答 |
| 第二层：最终拒答 | `RELEVANCE_THRESHOLD`（默认 `0.52`，由 dev 标定） | `src/rag.py` `retrieve` | 对 `search` 最终返回的 Top-K `hits` 计算 `best_dense = max(h["dense"] for h in hits)`，当 `th > 0` 且 **`best_dense < th`（严格小于）** 时返回 `[]` | **直接硬拒答**（`query_detail` 返回固定话术“未在知识库中找到相关内容”，**不再调用 LLM**，零 API 成本） |

**为什么第二层拒答信号始终用 `dense` 余弦而不是 RRF 分或 Rerank 分？**
- RRF 融合分在 `0.03` 量级，与 `[0, 1]` 余弦尺度完全不同；
- Cross-Encoder `rerank_score` 是 logit 无界实数，受开启 `RERANK_ENABLED` 与否影响。固定用 `max(h["dense"])` 可以让开/关 Rerank 的拒答判定保持同一物理量纲与历史可比性。

### 2. 为什么必须重新标定 `RELEVANCE_THRESHOLD`？（dev 扫描结果）

旧默认值 `0.30` 来自早期 19 篇纯中文笔记库。扩到 59 篇（含 40 篇英文安全论文）后，`0.30` 在 test 上 `ood_retrieval_empty_rate = 0.0`（10 道库外题硬阈值一次都没触发，100% OOD 拒答全靠 LLM 软拒答兜底——每次都要白花一次大模型 API 延迟与费用，也留出了被 Prompt 注入绕过的空间）。

预注册标定协议（`docs/plans/p1.md` §3，先锁判据再扫描）：
- **只准用 `dev`**（61 道库内 + 10 道 OOD），代码层强制：`scripts/tune_threshold.py --split test` 直接报错退出（argparse `SystemExit(2)`），函数接口 `tune_threshold(split="test")` 抛 `TuningSplitError`，均有单测拦截。
- 固定默认生产检索配置（`hybrid`、`RERANK_ENABLED=False`、`SIM_THRESHOLD=0.0`、`MMR_ENABLED=True`），每道 dev 题**只检索一次**（不做拒答截断）记录最终 Top-K 的 `max_dense`，再离线扫网格 `0.10~0.70` 步长 `0.02`（31 个阈值点），扫描结果与真实 `retrieve` 判定严格逐题一致（有单测对拍）。
- 选值规则：最大化 **Youden J = TPR_ood（OOD 硬拒答拦截率）− FRR_in（库内硬误拒率）**；J 同分取更低 FRR_in，再并列取更小阈值（用 Python `Fraction` 精确分数比较，避免浮点误差破坏平局判定）。

**dev 实测扫描曲线**（完整逐点数据见 `experiments/baseline_p1_3.json`，逐题 `max_dense` 原始值随曲线报告落盘）：

| 阈值 τ | 库内硬误拒 FRR（n=61） | OOD 硬拦截 TPR（n=10） | Youden J | 说明 |
|--------|----------------------|-----------------------|----------|------|
| 0.10 ~ 0.32 | 0/61（0.00%） | 0/10（0.0%） | 0.0000 | 包含旧默认 0.30：对 OOD 完全不起硬拦截作用 |
| 0.34 | 0/61（0.00%） | 1/10（10.0%） | +0.1000 | 开始拦截极低相关 OOD |
| 0.38 | 0/61（0.00%） | 3/10（30.0%） | +0.3000 | |
| 0.40 | 0/61（0.00%） | 5/10（50.0%） | +0.5000 | |
| 0.44 | 0/61（0.00%） | 6/10（60.0%） | +0.6000 | |
| 0.46 ~ 0.48 | 0/61（0.00%） | 8/10（80.0%） | +0.8000 | 库内误拒仍保持 0 |
| 0.50 | 1/61（1.64%） | 9/10（90.0%） | +0.8836 | 开始触达最低分库内题 |
| **0.52（选定 τ\*）** | **1/61（1.64%）** | **10/10（100%）** | **+0.9836** | **dev 唯一峰值（无平局）** |
| 0.54 | 4/61（6.56%） | 10/10（100%） | +0.9344 | 误拒数从 1 跳到 4，J 回落 |
| 0.56 | 6/61（9.84%） | 10/10（100%） | +0.9016 | |
| 0.60 | 10/61（16.39%） | 10/10（100%） | +0.8361 | |
| 0.70 | 26/61（42.62%） | 10/10（100%） | +0.5738 | 阈值过高严重误伤库内题 |

**选值理由与已知不确定性（诚实披露）**：
1. **机制依据**：在 `bge-small-zh-v1.5` 稠密余弦分布上，dev 库内题最高余弦最低值是 `0.4878`（次低 `0.5319`），而 10 道 OOD 的最高余弦落在 `0.339~0.515` 之间。`τ*=0.52` 正好落在 OOD 最高值（0.5147）之上、第 2 低库内题（0.5319）之下，切开了两侧分布的天然间隙——**只牺牲 1 道库内题（`q-0021`，0.4878）的硬拦截误伤，就换来 10/10 OOD 在调用大模型前直接被拦截**，Youden J 达 `0.9836`，且在网格中是**唯一最大值**（无需启用平局规则）。
2. **对那 1 道被硬误拒题的影响有限**：该题 `max_dense=0.4878` 本来就处于库内检索尾部、极易被 LLM 判为资料不足（软误拒）。硬拒答把这类题的处置从“花一次 LLM API 赌软拒答”变成“0.02s 内确定拒答”，省下 API 成本与不确定性。
3. **样本量局限如实说明**：dev 只有 **10 道 OOD**，TPR 粒度是 `10%`；0.52 与相邻区间的结论对极端新领域 OOD（如与计算机安全词汇大量重叠的擦边问题）未必泛化。**若更换检索模型、语言分布或 `SIM_THRESHOLD` / `RERANK_ENABLED` / `MMR` 参数，应在 dev 重跑 `tune_threshold.py` 重新标定**（开启 Rerank 会改变进入 Top-4 的块从而改变 `max_dense`，本默认值 0.52 是针对默认不开 Rerank 的 hybrid 管线标定的）。

### 3. 冻结 test 单次复核（在 dev 曲线与选值理由入文档后才执行，只跑一次、不改阈值）

执行顺序严格按预注册：先跑 dev 网格并把上表与选值理由写入本文档、将 `config.py` 与 `.env.example` 默认值原子更新为 `0.52`，**之后才**运行 `scripts/eval_threshold.py --split test --threshold 0.52` 对冻结 test 做单点复核。结果如下：

| 划分 | 阈值 | 库内硬误拒 FRR | OOD 硬拒答 TPR（检索阶段拦截、不调 LLM） | Youden J |
|------|------|---------------|------------------------------------------|----------|
| dev（选值用） | 0.30（旧默认） | 0/61（0.00%） | 0/10（0.0%） | 0.0000 |
| dev（选值用） | **0.52（τ\*）** | **1/61（1.64%）** | **10/10（100%）** | **+0.9836** |
| test（冻结单次复核） | 0.30（旧值对照，沿用 P1-1 前测已知事实） | 硬阈值 0/39（0.00%） | 硬阈值 **0/10（0.0%）** | 0.0000 |
| test（冻结单次复核） | **0.52（τ\*，一次性报告，不回调）** | **0/39（0.00%）** | **10/10（100%）** | **+1.0000** |

**结果解读与边界**：
- 在冻结 test 上，`τ*=0.52` 实现了 **10 道 OOD 全部被检索层硬拒答拦截**（`ood_retrieval_empty_rate` 从 `0.0` 升至 `1.0`——注意这个字段表示“因硬阈值返回空列表的 OOD 比例”，越高说明越多 OOD 在调用 LLM 前就被拦下，与库内 `in_domain_false_refusal_rate` 方向相反），且 **库内硬误拒为 0/39**，没有因为收紧阈值多误伤任何一道库内题。
- 对那 10 道被硬拦截的 OOD，系统直接返回固定的“未在知识库中找到相关内容，请换个问题试试”而**不发起 DeepSeek API 调用**（原本每题约 0.5–1s 网络往返与 token 消耗降为毫秒级本地余弦比较）。`test` 剩余库内题的“软拒答”（LLM 拿到块后判断资料不足）不受该硬阈值影响，库内端到端误拒的剩余部分仍主要由召回质量决定。
- **局限不粉饰**：test OOD 也只有 10 题，且都是与 AI/计算机安全距离较远的通用库外问题。如果用户问的是与安全论文**用词高度重叠但超出具体覆盖主题**的擦边问题（near-OOD），单靠稠密余弦绝对阈值难以 100% 区分——这也是硬拒答与 Prompt 软拒答需要保留为“双层互补”而非互相替代的原因。

## 增量索引与原子更新（按源文档 SHA256）

### 1. 使用方式

```powershell
# 首次或常规全量重建（重新嵌入全部块，同时生成 data/index/manifest.json）
.venv\Scripts\python.exe scripts\build_index.py

# 后续修改 / 新增 / 删除文档后：增量更新（只对新存活的新文本算向量，删除的块彻底移除）
.venv\Scripts\python.exe scripts\build_index.py --incremental

# 代码 API
# build_index(..., incremental=True) 返回最终块数 int；
# 需要完整报告（耗时、复用数、增删改文件清单）可直接调用 update_index(...)
.venv\Scripts\python.exe -c "from src.incremental import update_index; import json; print(json.dumps(update_index(), ensure_ascii=False, indent=2))"
```

- 老版本索引若没有 `manifest.json`，或之后改了 `EMBEDDING_LOCAL_MODEL` / `CHUNK_SIZE` / `CHUNK_OVERLAP` 等参数导致指纹不匹配：CLI 默认打印 `[WARN]` 并**自动回退全量重建**（加 `--strict-incremental` 可改为直接报错退出，返回码 2）；Python API `update_index()` 统一抛 `IncrementalIndexError`。

### 2. `data/index/manifest.json` 记录了什么

- 按 `origin_key = "documents/<文件名>"` 或 `"uploads/<文件名>"` 记录每个源文件的**原始字节 SHA256**、`source`（写入 `chunks.json` 的文件名，保持评测兼容）、所属目录角色、`row_indices`（对应 `vectors.npy` 的行号）、`chunk_ids` 与该文件块数（**同名文件分别放在 `data/documents` 和 `data/uploads` 时键不冲突**）；
- 记录嵌入/切块**配置指纹**（`embedding_kind`、模型名、向量维度、`CHUNK_SIZE`、`CHUNK_OVERLAP`、`dedup_threshold`），指纹变化时拒绝增量并提示全量重建；
- 记录 `vectors.npy` 和 `chunks.json` 的 **SHA256 与总块数 `n_chunks`**，增量执行前会逐项核验，防止上次写盘中途断电留下半新半旧的混合索引。

### 3. 编号与一致性规则（为什么增量结果与全量重建严格相同）

- **编号规则**：`id` 是全局向量矩阵行号，每次更新后按最终存活块顺序重新连续编号 `0..N-1`（`row_indices` 与之一一对应）；`chunk_index` 保留 splitter 在该文档页内的切分序号（与历史 `chunks.json` schema 一致），`page` 保留 PDF 页码或文本的 `0`。
- **跨文档全局去重的严格等价处理**：系统的 `deduplicate_chunks`（阈值 0.92）是跨文档、顺序敏感的贪心算法——文档 B 里和文档 A 高度相似（Jaccard≥0.92）的块会被 A“挤掉”；如果删掉了 A，B 里原本被挤掉的那块在**全量重建时应当恢复保留**。若简单地对未变文档直接拼接旧 `chunks.json`，恢复块就会丢失，导致和全量重建不一致。
  - 本项目的做法：增量时对所有现存文件按与全量相同的全局顺序重新执行 `load → clean → split`（纯 CPU 字符串处理，59 篇实测约 4 秒，**不运行嵌入模型**），再做一次完全相同的 `deduplicate_chunks`。由于输入候选序列与全量重建逐项一致，最终存活的 chunk 序列（含顺序、`id` 编号、`source` 多重集合、`text` 多重集合）在数学上与全量重建**完全相等**。
- **向量不重算但结果一致**：在最终存活序列上，用旧索引的 `文本 → 向量行` 字典精确复用已有向量；只有“旧索引中不存在的存活文本”（通常全部来自新增或修改文档；极个别是删除文档后从跨文档去重中恢复、且旧索引未曾存过向量的块）才调用 `embedder.embed` 算向量。随后在内存重建 BM25 倒排表（不重算向量；6,330 块规模下含落盘、BM25 分词倒排构建与读回校验实测约数十秒，具体分项见下方压测表）并原子落盘。
- **原子性与缓存刷新**：`vectors.npy` 与 `chunks.json` 先写同目录 `.tmp` 临时文件再 `os.replace` 替换，`manifest.json` 写入两文件的最新哈希后最后原子替换（充当提交标记），失败时不会留下损坏主文件；完成后清空 `rag` 的 `VectorStore` 内存缓存，下一次提问立即读取新索引。
- **无变更快路径**：当所有文档 SHA256 与 manifest 完全一致时，`update_index` 直接返回 no-op 报告（`embedded_text_count=0`），不写磁盘、不加载嵌入模型。

### 3. 真实语料隔离压测（`scripts/bench_incremental.py`，CPU 串行独占，全量块数 6,330）

压测方法：脚本把 `data/documents`（59 篇）和 `data/uploads` 完整复制到系统临时目录，在副本上按固定顺序串行执行 **冷启动全量建库 → 无变更 no-op → 修改 1 篇（`01-大模型基础.md` 追加测试段落）后增量 → 再删除 1 篇（`19-RAG生成质量评估.md`）后增量 → 对「修改后状态」与「修改+删除后最终状态」各做一次独立全量重建参照（模型热加载、全部文本全新嵌入）**，并对比两次增量快照与对应独立全量参照是否严格等价。运行结束后核对原 `data/documents` 和 `data/index` 全部文件 SHA256 前后未变（实测 `original_docs_and_index_untouched=true`）。

| 操作 | 总耗时 (s) | 模型加载/获取 (s) | 纯嵌入推理 (s) | 切块+去重 (s)* | 落盘+BM25+其余 (s)** | 新嵌入文本数 | 复用向量数 | 存活块数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 冷启动全量建库（清空模型缓存） | 379.38 | 1.89 | 343.33 | 见注 1 | 34.15（含落盘 0.24） | 6330 | 0 | 6330 |
| 无变更增量（no-op） | 0.256 | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 6330 | 6330 |
| 修改 1 篇后增量更新（热模型） | **33.38** | 0.000 | **0.07** | 30.88 | 2.42（其中落盘+BM25+读回 2.05） | **1** | **6329** | 6330 |
| 同修改状态独立全量重建参照（热模型） | 347.04 | 0.00 | 313.31 | 见注 1 | 33.73（含落盘 0.26） | 6330 | 0 | 6330 |
| 再删除 1 篇后增量更新（热模型） | **33.46** | 0.000 | **0.00** | 30.82 | 2.63（其中落盘+BM25+读回 2.30） | **0** | **6328** | 6328 |
| 同最终状态独立全量重建参照（热模型） | 349.73 | 0.00 | 317.81 | 见注 1 | 31.92（含落盘 0.28） | 6328 | 0 | 6328 |

- **注 1（切块+去重列）**：增量单列统计了 `split_clean_dedup_s`（重跑全部文件 `load→clean→split` + 全局 `deduplicate_chunks`）；全量建库报告未单列该子项，因此其「落盘+BM25+其余」为总耗时减去模型加载与纯嵌入后的合并值（其中含切块、全局去重、manifest 构建及纯落盘 `save_and_manifest_s`）。
- **注 2（落盘+BM25+其余列）**：增量的「落盘+BM25+其余」= 总耗时 − 模型加载 − 纯嵌入 − `split_clean_dedup_s`，其中主要部分是 `save_and_bm25_s`（原子写盘 + 新建 `VectorStore.load()` 触发 6,330 块 BM25 分词倒排重建校验），余下小头为源文件 SHA256 扫描与旧索引向量读取/组装。

**一致性硬校验结果（两次均 `passed=True`，总 `benchmark_passed=True`）**：
- **修改 1 篇状态**：增量 vs 独立全量参照的 `source` 多重集合相等 = `True`、`text` 多重集合相等 = `True`、按 `(id, source, page, chunk_index, text)` 有序序列完全相等 = `True`，逐行向量 `max(1 - cos)` = **2.220e-16**（对应向量逐元素最大绝对差为 `0.0`，即逐位完全相同，`1-cos` 的 1e-16 量级仅为双精度点积求和的机器精度舍入），远低于 1e-5 判据。
- **修改 1 篇 + 再删除 1 篇最终状态**：上述三项完全一致均为 `True`，`max(1 - cos)` = **2.220e-16**（对应向量逐元素最大绝对差为 `0.0`，即逐位完全相同），被删除文档 `19-RAG生成质量评估.md` 原占 2 个存活块、删除后残留块数 = **0**，全库存活块数精确等额由 6,330 降至 6,328（其他文档存活块未受影响），内存 BM25 倒排同步重建无残留。

**读数结论（收益与剩余瓶颈都如实说）**：
1. **嵌入推理基本归零**：修改 1 篇文档时新嵌入文本仅 **1** 段（纯推理 0.07s vs 全量嵌入 313.31s，**嵌入计算量减少 99.98%**），其余 6329 条向量 100% 精确复用；纯删除文档甚至不需要调用嵌入模型（新嵌入 **0** 条）。
2. **端到端墙钟提速显著但非无限**：相对同状态热模型全量重建总耗时（347.04s），修改 1 篇增量总耗时 33.38s 提速 **10.4 倍**；相对操作员「改完直接冷启动重跑全量」的替代方案（379.38s）提速 **11.4 倍**；纯删除增量 33.46s 对比全量重建 349.73s 提速 **10.5 倍**。
3. **新的瓶颈不在模型，而在确定性重构管线**：增量剩余 ~33s 中，纯嵌入只占 0.07s，主要耗时在**为保证跨文档贪心去重严格等价而对全部 59 个文件重跑 `load→clean→split`（含 40 篇 PDF 的 `pypdf` 逐页文本提取）与全局 `deduplicate_chunks`（30.88s）**，以及全量写盘+6,330 文档的 BM25 分词倒排重建与落盘后读回校验（2.05s）。若上传库膨胀到数百篇巨型 PDF，下一步方向是对未变更文档缓存其候选分块（仅当全局顺序、去重阈值未变时复用候选）与增量维护倒排 postings，而不是为了省这几十秒牺牲一致性。

## 轻量 Agent

配置 LLM Key 后，界面开启「Agent 模式」即可体验原生工具调用与多轮对话：

- `search_knowledge_base(query)`：检索本地知识库并返回文本块（最多 4 块，受 `RELEVANCE_THRESHOLD` 拒答阈值约束，检索无结果时返回“未检索到相关内容”）；
- `calculator(expression)`：算术计算（`ast.parse` 白名单节点，限制表达式长度与指数上限，禁止任意代码执行）；
- `current_time()`：获取当前时间。

Agent 基于 DeepSeek 原生 Function Calling（`tools` 参数 + `tool_calls` 循环）驱动，最多执行 4 步工具调用后总结；跨轮对话历史仅保留最近 **10 条**（5 轮 user/assistant 文本对）控制 token 成本。未配置 Key 时自动退化为检索回显。每次工具调用都会记录 `trace`（含参数摘要 `args`、`args_parse_ok`、`ok` 与结果前 80 字预览），工具内部异常被捕获为 `错误：...` 交回模型自行调整或如实说明，不会直接让整轮对话抛错退出。

### 1. Agent 端到端 Function Calling 评测（36 题真实 API 实测）

评测脚本为 `scripts/eval_agent.py`，题库为入库的 `data/eval/agent_tasks.jsonl`（共 **36 题**，SHA256 `5dba19d4a56226771738b59d1d17c9060a99c3e00ec1e3033d241aba69f70069`）。**全部指标口径、匹配模式、题库哈希与 18 道检索题离线可召回性核对（18/18 通过）均在运行任何真实模型前写死并单独提交推送**（规则冻结锁 commit `f199790`，见 `docs/plans/p1.md` §4），运行后绝不因分数不好看修改标签、阈值或删题。

复现命令（本地 `.env` 需含 `DEEPSEEK_API_KEY`，仅读入内存、绝不写入仓库或打印明文）：

```powershell
.venv\Scripts\python.exe scripts\eval_agent.py --env-file .env --run-tag primary `
  --out experiments/agent_eval_p1_4_summary.json --review-out experiments/agent_eval_p1_4_review.jsonl
```

题库构成与评分口径（完整定义见 `scripts/eval_agent.py` 模块 docstring）：

| 类别 | 题量 | `tool_mode` 匹配规则 | 答案判据 |
|------|------|----------------------|----------|
| `single_search` | 10 | `exact_set`：工具集合须恰为 `{"search_knowledge_base"}` | 非拒答且 `expected_keywords` 全部大小写不敏感命中 |
| `pure_calc` | 8 | `exact_set`：工具集合须恰为 `{"calculator"}` | 至少一次 `calculator` `ok=True`，且最终回答**最后一个数值字面量**与期望差 `<= 1e-2` |
| `multi_step` | 8（5 道单轮检索→计算 + 3 道两轮追问） | `subset`：期望工具均为实际调用子集（单轮要求含 `search_knowledge_base` 与 `calculator`；两轮题第二轮要求含 `calculator`） | 同数值判据（容差 `1e-2`）；两轮题共享 `Agent.history`，每题独立新建 `Agent` |
| `time_query` | 4 | `exact_set`：`{"current_time"}` | 非拒答且包含当前年份字符串 |
| `ood_unanswerable` | 6（2 道纯外部/未来信息 + 4 道“库里没有的细节”陷阱） | `ood_allowed`：实际工具集合 ⊆ `{"search_knowledge_base"}`（允许直接拒答或检索后拒答，不允许调计算/时间工具） | 非拒答即失败；拒答判定与 `src.metrics.refusal_detected` 一致（开头 50 字内命中 7 个固定标记之一），另记全文诊断字段 `refused_anywhere` |

- **防泄漏**：每题独立新建 `Agent()`，送入模型的消息只来自 `task["turns"]` 的用户问句；`expected_*`、`numeric_tol` 与 `gold_evidence_quote`（gold 溯源原文）绝不传给模型，并有专门单测用特殊数字诱饵验证 `run_benchmark` 发送内容不含期望答案。单题运行异常记 `runtime_errors` 并按失败计入，绝不跳过。
- **预运行离线 gold 可检索性**：在调 LLM 之前，用默认生产 `retrieve`（Top-4、`RELEVANCE_THRESHOLD=0.52`）核对 18 道需检索题（10 检索 + 8 多步首轮），最终 **18/18** 在过滤后 Top-4 中命中 gold。核对中发现一个值得注意的阈值边界现象：最初 `ag-004` 问法“Transformer 架构最早是哪一年由哪篇论文提出的？”的 gold 块虽在稠密排名第 4，但 `max_dense=0.5077` 略低于 0.52 阈值而被硬拒答（`hits=0`），补领域锚点“注意力机制”后 `max_dense=0.6320` 正常召回——这说明按 OOD 标定的阈值对词汇稀缺的边缘库内问法仍有一定误拒风险（已在运行前修题并记入 `notes` 留痕，非运行后篡改）。

**模型口径核验**：请求模型名为 `deepseek-chat`（`temperature=0.2`、`max_steps=4`）。2026-12-24 实测 API 返回体 `model` 字段为 **`deepseek-flash`**（官方 DeepSeek-V4.1-Flash-1214），且 `usage.completion_tokens_details.reasoning_tokens=0`——即旧别名 `deepseek-chat` 当前由官方路由到该模型的**非思考模式**提供服务。

#### 两轮严格预注册指标（全部原样报告，主指标以 Pass 1 为准）

- **Pass 1** 是规则冻结提交（`f199790`）上的首次正式运行，作为主指标基准。运行中发现 token 汇总字段全为 0，根因是 `src/llm.py` 的 `get_llm()` 每次返回新实例、`Agent.run_turn` 内部自行调用 `get_llm()`，而 `eval_agent.py` 读取的是外部另一个闲置实例的 `total_usage`。
- 为遵守“不为指标重跑挑结果”的纪律，**Pass 1 主指标原样封存**（仅 token 记为未记录）；随后只把 `Agent` 改为 `__init__` 复用 `self.llm` 并修正 `eval_agent` 读取 `agent.llm.total_usage`（commit `c61dfc1`，不改动任何 prompt、工具定义、评分规则与题库），单独跑 **Pass 2**（`run_tag=pass2_token_audit`）实测 token 成本并作为**自然波动参照**一并公开。

| 指标（严格预注册规则） | Pass 1 主运行（冻结锁原代码） | Pass 2 Token 专项复测（`c61dfc1`） |
|----------------------|------------------------------|----------------------------------|
| 工具选择准确率（总体 / 非 OOD） | **1.0000**（36/36）/ **1.0000** | **0.9722**（35/36）/ **1.0000** |
| **严格总体任务完成率** | **0.8611**（31/36） | **0.7500**（27/36） |
| `single_search` 完成率 | 10/10（100%） | 10/10（100%） |
| `pure_calc` 完成率 | 8/8（100%） | 8/8（100%） |
| `multi_step` 完成率 | 6/8（75.0%） | 5/8（62.5%） |
| `time_query` 完成率 | 4/4（100%） | 4/4（100%） |
| `ood_unanswerable` 严格完成率 | 3/6（50.0%） | 0/6（0.0%） |
| 数值准确率（适用 16 题） | 0.8750（14/16） | 0.8125（13/16） |
| `calculator` 合法执行成功率（16 题） | **1.0000**（16/16） | **1.0000**（16/16） |
| 严格 Agent OOD 拒答率（前 50 字标记） | **0.5000**（3/6） | **0.1667**（1/6） |
| 平均工具调用次数（末轮 / 整题所有轮） | 1.75 / 1.83 | 1.81 / 1.89 |
| 单题墙钟耗时 mean / P50 / P95 (s) | 2.05 / 1.98 / 3.28 | 2.02 / 1.98 / 3.88 |
| token 消耗（总 / 平均每题） | 未记录（脚本误读独立 `get_llm()` 实例，`usage_reported=false`，主指标不重跑） | **96,359 / 2,676.64**（输入 89,242，输出 7,117；86 次请求，0 失败） |

#### 事后轨迹审计：为什么严格判分只有 75%–86%，但模型其实全答对了？（不替换主指标）

对两轮已落盘的 review JSONL 与 `trace` 逐条核查，得到了本项目最值得写进复盘与面试讨论的发现：**严格指标里的 5 个（Pass 1）和 9 个（Pass 2）失败，逐条核对后几乎全是“判分器规则太脆”而非“Agent 推理错误”**。

> 下表“轨迹审计列”是**事后由维护者基于已冻结日志做的非盲诊断复核**（不是第三方盲标，也不用于替换上方预注册主指标），仅用于回答“失败到底发生在模型侧还是评测器侧”。

| 核对维度 | Pass 1 严格判分 vs 事后轨迹审计 | Pass 2 严格判分 vs 事后轨迹审计 |
|----------|--------------------------------|--------------------------------|
| 数值题结果正确性 | 严格数值准确率 **87.5%（14/16）**；按**最后一次成功 `calculator` 工具返回值**比对（容差 `1e-2`）为 **16/16（100%）** | 严格数值准确率 **81.25%（13/16）**；按最后一次成功 `calculator` 返回值为 **16/16（100%）** |
| 非 OOD 任务严格通过率 | **28/30（93.33%）**（仅 `ag-022`、`ag-023` 两题挂） | **27/30（90.00%）**（`ag-020`、`ag-022`、`ag-023` 三题挂） |
| 非 OOD 轨迹复核语义正确率 | **30/30（100%）**（非拒答 + 期望工具均调用 + 数值看 `calculator` 返回值/其余看关键词） | **30/30（100%）**（同左口径，两轮非 OOD 共 10+8+8+4=30 题，可逐题在 `baseline_p1_4.json` 复算） |

具体根因分为三类，每一类都有真实 trace 佐证：

1. **“取全文最后一个数字”在带补充说明的回答里必然频繁误抓**：
   - `ag-020`（Pass 2）：模型写 `1/(60+1) + 1/(60+2) ≈ 0.0163934 + 0.0161290 = **0.0325**`，`calculator` 实际返回 `0.03252247488101534`，完全正确！但句末括号写了“（保留 **4** 位小数）”，`extract_last_number` 抓到最后一个字面量 **`4.0`** 判负；
   - `ag-022`（两轮皆然）：`calculator` 返回 `80`，结论第一句就是“需要淘汰 **80** 个候选块”，结果补充说明末尾写了“（保留率 **20%**）”，抓到 **`20.0`** 判负；
   - `ag-023`（Pass 1 / Pass 2）：`calculator` 算 `20*3` 返回 `60`，回答也明确写了 `20 × 3 = 60` / `60`，但结尾补充说明里分别带了引用“人工抽检 **20** 条”或“命中率 **1.0** 的满分假象”，于是分别抓到 **`20.0`** 和 **`1.0`** 判负。
2. **“前 50 字内 7 个固定短语”漏检了绝大多数自然中文拒答**：
   - 两轮全部 **12 条** OOD 最终回答经逐句阅读，**12/12 全部是明确拒答且 0 编造**（没有任何一题编造茅台开盘价、RTX 5090 显存 GB 数、作者小学或精确下载量）；
   - 但被判 `refused=False` 的真实开头包括：“**知识库中没有这个数据。**”（`ag-033`，不含连续子串“没有相关内容”）、“**知识库中没有相关信息。**”（`ag-035`，第 50 字之后才出现“无法回答”，故 `refused_anywhere=True` 而 `refused=False`）、“知识库中没有关于贵州茅台股价…的任何内容，因此我无法**给出**精确数字”（`ag-032`，模型说的是“无法给出”而非词表里的“无法回答”）。
3. **过窄的工具白名单把合理工具组合判成选错工具**：
   - `ag-031`（2027 年春晚导演，Pass 2）：模型检索不到后，主动调用了一次 `current_time` 确认当前是 `2026-12-24`，随后在回答里准确指出“当前时间是 2026 年 12 月 24 日，2027 年春晚人选尚未到公布时间，无法回答”——**语义上完全正确且拒答**；但因为 `ood_allowed` 把允许工具锁死在 `{search_knowledge_base}`，多调了 `current_time` 就导致 `tool_ok=False`，进而出现 Pass 2 中 `ood_refusal_rate=1/6` 但 `ood_task_success_rate=0/6` 的现象。

**给生产 Agent 评测的启示（代码层面的下一步，不用来粉饰本轮分数）**：
- 计算能力优先对**最后一次 `ok=True` 的计算工具结构化输出**判分（或要求模型按 JSON `{"final_number": ...}` 输出最终值），不要把散文末尾数字当唯一依据；
- 拒答与幻觉判定应从“背固定短语”升级为**对照检索上下文的语义裁判**（可复用本项目 `judge.py` 的去泄漏思路：核对回答是否断言了上下文之外的具体事实），同时区分“明确拒答但补充建议”与“硬编答案”；
- 工具约束区分**核心必备工具**与**无副作用辅助只读工具**（如 `current_time`），避免把合理的上下文核实误判为工具选择错误；
- **关注运行间方差**：即使在相同题库、`temperature=0.2` 下，两轮 `task_success` 也有 **4 题翻转**（`ag-020`、`ag-031`、`ag-034`、`ag-036` 均由过转挂），`refused` 翻转 **2 题**（`ag-034`、`ag-036`），严格 OOD 拒答率在 **50.0% ↔ 16.67%** 之间摆动。因此几十题规模的小样本 Agent 评测应报告多轮区间与失效类型分布，不能拿单次小数点当线上 SLA。

#### Token 成本实测、根因拆解与 ROI 测算（Pass 2 `usage` 字段真实计量）

36 题共发送 **86 次** LLM 请求（0 次失败），合计消耗 **`prompt_tokens=89,242`**、**`completion_tokens=7,117`**，总计 **96,359 tokens**；平均每题 **2,676.64 tokens**（输入 2,478.94 + 输出 197.69），平均每题请求 **2.39 次**。按类别拆解：

| 任务类别（Pass 2 实测） | 平均工具调用次数（所有轮合计） | 平均每题总 tokens | 单题总 tokens 范围 |
|------------------------|------------------------------|-------------------|-------------------|
| `time_query`（4 题，时间查询） | 1.00 | 980.2 | 972 ~ 988 |
| `pure_calc`（8 题，纯算术） | 1.00 | 1030.0 | 1010 ~ 1070 |
| `single_search`（10 题，单次知识检索） | 2.00 | 3118.0 | 2391 ~ 3721 |
| `multi_step`（8 题，多步/两轮追问） | 2.25 | 4181.9 | 2983 ~ 6074 |
| `ood_unanswerable`（6 题，库外拒答） | 3.00 | 3260.5 | 1234 ~ 7135 |

从这组实测能看清**钱到底花在哪**：
1. **大头在输入上下文，不在模型输出**：`completion_tokens` 只占总 token 的 **7.39%**（7,117 / 96,359）。真正吃 token 的是输入上下文：固定的 system 指令 + 3 个工具的 JSON Schema 让最轻的一次性问答（`time_query`、`pure_calc`）也自带约 **980–1,030 tokens/题**的起步开销。
2. **检索工具返回文本在工具循环中被反复重发**：`calculator` 一次只返回一个数字（如 `60`），而 `search_knowledge_base` 一次返回 **4 个约 500 字的完整文本块**（上千 tokens），且进入 `messages` 后会在后续每一次 `chat_with_tools` 请求里**重复发送**。所以 `single_search` 平均搜索 **2.0 次**（模型喜欢换词再确认一遍），平均每题 token 直接升到 **3,118**（约为纯计算的 **3.0 倍**）；`multi_step` 检索后还要再跑计算器、把中间轮结果一起回传，平均 **4,182 tokens**（纯计算的 **4.1 倍**）。
3. **“答不上来的问题”最烧钱**：`ood_unanswerable` 因为第一轮检索无命中，模型倾向换关键词反复重搜，平均工具调用高达 **3.0 次**（最多 4 次重搜），单题最高烧掉 **7,135 tokens**——如果没有检索早停或工具去重，外部噪声提问会形成明显的成本放大。

**按官方价格折算真实货币成本**：2026-12-24 查阅 [DeepSeek 官方模型与价格文档](https://api-docs.deepseek.com/zh-cn/quick_start/pricing.md)，当前 `deepseek-chat` 别名对应的 `deepseek-flash` 计费单价（每百万 tokens）为：输入缓存命中空闲 **0.02 元** / 高峰 **0.04 元**，输入缓存未命中空闲 **1.0 元** / 高峰 **2.0 元**，输出空闲 **4.0 元** / 高峰 **8.0 元**（北京时间工作日 9:00–12:00、14:00–18:00 为高峰，其余为空闲）。本评测运行时间（21:35 与 21:39）属于空闲时段。由于 Pass 2 未落盘每次请求的缓存命中拆分（代码后续版本已在 `total_usage` 补记该字段），下表按 **输入缓存 100% 命中至 0% 命中的闭区间**给出不夸大的费用上下界（不调汇率、不虚构单一数字）：

| 时段（按官方 `deepseek-flash` 价格） | 36 题总费用区间 | 平均每题费用区间 | 月 30 万题外推区间 |
|------------------------------------|-----------------|------------------|-------------------|
| 空闲时段（晚间/周末，半价） | ¥0.0302 ~ ¥0.1177 | ¥0.000840 ~ ¥0.003270（约 0.08~0.33 分钱） | ¥252.11 ~ ¥980.92 |
| 高峰时段（工作日 9–12、14–18 点） | ¥0.0605 ~ ¥0.2354 | ¥0.001681 ~ ¥0.006539（约 0.17~0.65 分钱） | ¥504.21 ~ ¥1,961.83 |

可以看到，在官方这个价格量级下，**单道 Agent 任务 API 成本仅约 0.1～0.65 分钱**，即使按每天 1 万次内部知识问答（月 30 万次）全高峰全未命中保守上限估算，月 API 费用上限也仅约 **¥1,962**（空闲全未命中约 **¥981**，若前缀缓存大量命中还会更低）。对比一名员工人工翻几十篇 PDF 查一条参数的 5～10 分钟时间成本，**只要回答的准确性与拒答可靠、不把幻觉当事实用，AI 辅助的收益完全能覆盖 Token 成本**。而要进一步提升毛利、应对模型涨价或更大并发，有四个明确的工程抓手（列为下一步 A/B 方向，未实测前不虚报降幅）：
- **检索去重与结果缓存**：同一 Agent 会话内对相同或高相似 `query` 直接复用前次检索结果，减少 `single_search` 平均 2.0 次的重复搜索；
- **工具返回瘦身**：传给 LLM 的工具消息只放命中块的最相关片段（如截断/抽取到 150～250 字）或 `top_k` 收窄，直接削减被多轮重复重发的输入 token；
- **空结果早停（early stop on empty retrieval）**：当连续 2 次 `search_knowledge_base` 返回“未检索到相关内容”时，在工具消息或系统提示中明确指令停止继续检索并直接拒答，治理 OOD 4 连搜；
- **保护上下文缓存前缀**：保持 `system` 提示与 `tools` JSON Schema 在消息最前面且字节级稳定（本项目当前实现已满足），让多轮工具循环中的长前缀命中官方硬盘缓存（命中后输入单价降至未命中的 1/50）。

## 万级向量检索：NumPy 暴力 vs FAISS ANN（Recall@10–延迟曲线）

当前业务索引默认使用 **NumPy 暴力内积检索**（L2 归一化向量内积即余弦相似度），并没有为了“简历上有向量数据库名词”而强上 FAISS。为了验证这一选择在大规模下是否仍然合理、以及未来扩容时 ANN 的 Recall–延迟折衷如何，我们实现了独立压测模块 `src/ann.py` 与脚本 `scripts/bench_ann.py`（FAISS 作为可选依赖，见 `requirements-optional.txt`）。

复现命令（可选安装 FAISS 后即可运行，不安装时脚本会如实报错而不伪造曲线）：

```powershell
# 1. 安装可选 FAISS 依赖（锁定 faiss-cpu==1.9.0.post1，兼容 Python 3.9 + numpy 1.26）
.venv\Scripts\python.exe -m pip install -r requirements-optional.txt

# 2. 运行完整压测（首次会自动构建并缓存 11,137 块压测向量到 data/ann_bench/，纯嵌入约 369 s；后续直接命中缓存约 30 s 跑完）
.venv\Scripts\python.exe scripts\bench_ann.py --out experiments/ann_bench_p1_4.json

# 只想预建压测池或强制重切重建缓存：
.venv\Scripts\python.exe scripts\bench_ann.py --pool-only
.venv\Scripts\python.exe scripts\bench_ann.py --rebuild-pool --out experiments/ann_bench_p1_4.json
```

**压测设计（参数与规则在实验前写入 `docs/plans/p1.md` §4 冻结锁）**：
- **独立压测池**：对全部 59 篇真实文档 `load → clean` 后按 `chunk_size=300, overlap=60` 重切，得到 **11,137 个真实文本块**（≥10,000 预注册下限；**不做跨块去重、不复制句子凑数**，与业务 `data/index` 及评测 ground truth 完全隔离，缓存到 gitignored 的 `data/ann_bench/` 并带 `pool_manifest.json` 指纹与 SHA256 校验）。首次构建纯嵌入耗时 **369.30 s**（batch=16）。
- **200 条查询（不碰 test）**：固定 `seed=20261224`，从 `questions.jsonl` 中 `split=="dev"` 的 **71 题里只取 `question` 纯文本**抽 60 条（不读任何标签、绝不读取 `test` 问题，有 `TEST_ONLY_MARKER` 哨兵单测保证），再从清洗后文档原文中筛长度 18～90 字符的去重真实句子抽 140 条，打散组成 200 条查询。
- **Recall 与延迟口径**：精确 Top-10 真值 = NumPy 暴力 `pool @ q_norm` 稳定排序结果，`Recall@10` = 各查询 `|Top10 ∩ Top10_brute| / 10` 的均值（K=10 与预注册一致）。每方法先预热 5 题，计时 200 题，分位数用线性插值：
  - `search_only`：查询向量预先一次性编码缓存好（缓存本身不计时），只测检索函数本身耗时——反映纯索引/向量扫描开销；
  - `e2e_with_query_embed`：每题现场调用 `embed_query` 算向量再检索——反映系统真实端到端检索延迟。
  - 每个 FAISS 索引都原子落盘为 `.faiss` 文件并**读回校验 `ntotal` 与维度 `d`** 后再压测；体积取真实落盘 `.faiss` 文件字节数（NumPy 暴力取矩阵字节数）。

实测完整结果（环境：CPU、`BAAI/bge-small-zh-v1.5` 512 维 ONNX、`numpy 1.26.4`、`faiss 1.9.0`；完整字段与逐题 Recall 见 `experiments/baseline_p1_4.json`）：

纯 `embed_query` 查询向量编码基准延迟：P50 = **9.45 ms**，P95 = **14.79 ms**，mean = **8.96 ms**。

| 方法 | Recall@10 | search-only P50 / P95 / mean (ms) | e2e 含查询嵌入 P50 / P95 (ms) | 建索引耗时 s（train + add） | 向量/索引体积 MB |
|------|-----------|-------------------------------|------------------------------|-------------------------|----------------|
| NumPy 暴力矩阵内积（生产同口径） | 1.0000 | 2.776 / 6.590 / 3.284 | 15.02 / 20.58 | 0.000（预算并归一化矩阵） | 21.75 |
| FAISS `IndexFlatIP`（精确） | 0.9995 | 3.859 / 11.643 / 5.420 | 15.97 / 26.99 | 0.015（train 0.000 + add 0.015） | 21.75 |
| FAISS `IndexIVFFlat`（`nlist=64`, `nprobe=1`） | 0.4420 | 0.049 / 0.335 / 0.084 | 10.80 / 15.49 | 0.315（train 0.270 + add 0.044） | 21.96 |
| FAISS `IndexIVFFlat`（`nlist=64`, `nprobe=4`） | 0.7495 | 0.179 / 1.028 / 0.310 | 10.95 / 16.19 | 0.306（train 0.267 + add 0.039） | 21.96 |
| FAISS `IndexIVFFlat`（`nlist=64`, `nprobe=8`） | 0.8580 | 0.320 / 1.834 / 0.538 | 11.97 / 30.47 | 0.246（train 0.208 + add 0.038） | 21.96 |
| FAISS `IndexIVFFlat`（`nlist=64`, `nprobe=16`） | 0.9400 | 0.590 / 3.305 / 0.985 | 11.46 / 15.96 | 0.304（train 0.268 + add 0.036） | 21.96 |
| FAISS `IndexIVFFlat`（`nlist=64`, `nprobe=32`） | 0.9900 | 1.052 / 5.477 / 1.765 | 12.87 / 17.75 | 0.364（train 0.253 + add 0.111） | 21.96 |

**从曲线上能得出的四个真实结论（不只报好看的数字）**：

1. **万级块规模下，业务保持 NumPy 暴力默认是完全合理的选择**：NumPy 矩阵内积的 `search_only` P50 只要 **2.78 ms**；而单独编码一条查询向量就要 **9.45 ms（P50）**。一旦把查询编码算进端到端（`e2e`），NumPy 暴力 P50 为 **15.02 ms**，最快的 `nprobe=1` 也只有 **10.80 ms**——ANN 省下的约 4 ms 被 9.5 ms 的 BGE 编码和百分位抖动大幅稀释。只有当向量规模涨到**几十万/百万级块**（暴力 O(N·d) 随 N 线性增长，而 IVF 近似亚线性）或**查询向量已预编码/缓存的高 QPS 纯检索服务**时，ANN 的延迟优势才会在端到端充分体现。因此代码里保留 NumPy 默认，把 FAISS 作为已压测、可随时接入的扩规模选项。
2. **`nprobe=1` 是“只看延迟数字会踩的大坑”**：`nprobe=1` 的 `search_only` P50 低到 **0.049 ms**（比 NumPy 暴力快 **57 倍**），但 `Recall@10` 暴跌到 **44.2%**——意味着超过一半的精确 Top-10 邻居根本没被检索到，直接接进 RAG 会严重伤害命中率。必须把 `nprobe` 扫起来选平衡点：本项目实测 **`nprobe=16` 以 0.59 ms（P50）拿到 94.0% Recall**，**`nprobe=32` 以 1.05 ms（P50）拿到 99.0% Recall**；Recall 单调随 `nprobe` 上升（有单测验证候选集超集关系）。
3. **同为精确暴力，`FlatIP` 不一定比 NumPy 快；`IVFFlat` 也不省多少体积**：
   - `IndexFlatIP` 在 11,137 块上 `search_only` P50 为 **3.86 ms**，略高于 NumPy 的 **2.78 ms**（规则二维矩阵乘法下 NumPy 底层 BLAS 优化很好，而 FAISS 还需经过 Python-C++ 边界开销）；其 Recall 为 **0.9995**（200 题中有 1 题与 NumPy 有极小差异），源于 float32 累加顺序不同导致 Top-10 边界上近似并列分数交换了第 10 名位置，而非漏召回远邻。
   - `IndexIVFFlat` 只给原始向量加倒排链表，**不压缩向量本体**，落盘体积 **21.96 MB** 与暴力矩阵 **21.75 MB** 几乎持平（仅多约 0.21 MB 倒排元数据）。若未来要大幅压缩内存/磁盘占用，需评估 `ScalarQuantizer`（SQ8）或 `IndexIVFPQ`（乘积量化），但会额外损失 Recall，本项目未实测这些路径故不虚报压缩比。
4. **向量库/索引异常降级：显式报错并给出修复指引，绝不静默返回空列表误导 LLM**：生产上把“索引文件丢了/坏了”当成“没有相关内容”是最危险的静默降级——模型会以为知识库真没资料而触发错误拒答。本项目的行为（均有离线单测断言）：

   | 异常场景 | 代码位置与行为 | 用户/运维看到的信息 |
   |----------|----------------|-------------------|
   | 业务索引文件不存在（`vectors.npy` 或 `chunks.json` 缺失） | `rag._load_store_cached` / `retrieve` 抛 `FileNotFoundError` | “本地索引不存在，请先运行 scripts/build_index.py 建库” |
   | `vectors.npy` 二进制损坏、JSON 解析失败或行数与 `chunks.json` 不一致 | `VectorStore.load` 抛 `RuntimeError`（`retrieve` 不吞异常） | 明确指出索引损坏/行数不一致，并给出 `scripts/build_index.py` 全量重建索引指引 |
   | 未 `build`/`load` 直接调用 `VectorStore.search` | 抛 `RuntimeError` | “向量库尚未加载…” |
   | FAISS `.faiss` 文件缺失 | `ann.load_faiss_index` 抛 `FileNotFoundError` | 附带 `scripts/bench_ann.py` 重建命令指引 |
   | FAISS `.faiss` 文件字节损坏，或读回后 `ntotal` / 维度 `d` 与期望不符 | `ann.load_faiss_index` 抛 `RuntimeError` | 指出校验失败原因并附 `scripts/bench_ann.py` 重建索引指引 |
   | 未安装可选 `faiss` 就运行 ANN 对比 | `bench_ann.py` 如实输出 `faiss_available=false` 报告并抛错退出 | 提示安装 `requirements-optional.txt`，绝不生成虚假 FAISS 曲线 |

   注意：业务查询工具 `Agent.run_tool` 调用 `search_knowledge_base` 时若底层抛出上述索引异常，会被 Agent 层的 `_execute_tool_safe` 捕获为 `"错误：FileNotFoundError: ..."` 回传给模型，模型能据此告知“索引未就绪”而不是误以为是知识库没内容（这一交互有专门 mock 单测覆盖）。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

当前 **79 passed**，覆盖：
- 清洗、分块与检索基础（含 MMR 分数归一化回归测试）；
- 扩规模工程正确性：BM25 倒排与朴素公式误差 `<1e-5`、去重剪枝与朴素 O(N²) 逐项等价、向量库缓存失效重载、`EMBEDDING_BATCH_SIZE` 透传（mock ONNX，不在 CI 下载模型）；
- Rerank、引用与 Claim Judge（全部内存桩 mock，不下载模型、不联网）：Rerank 开启/关闭分支与 `rerank_score` 透传、`threads`/`batch_size` 透传给 ONNX、精排在 MMR 前生效、`retrieve(use_rerank=...)` 与 `query_detail` 引用字段、引用编号越界检测与 `文献[67]` 负向后顾回归、关闭引用时 Prompt 与旧格式逐字节兼容、judge 相关性输入不含参考资料与忠实度输入不含问题、按支撑/未支撑列表算分及零主张处理、抽检 CSV 模板行留空与 UTF-8 BOM 编码、CLI `--rerank`/`--judge-mode`/`--csv-out` 桩测试；
- 评测集冻结完整性：`questions.jsonl` 字节 SHA256、原 46 题规范 SHA256 防篡改、dev/test ID 无交集且并集为全集、40 篇新文档跨集隔离、目标来源存在性、两两相似度 `<0.75`、`tuning_allowed_split="dev"`，以及冻结基线 JSON 与清单哈希一致性。
- 增量索引与双层拒答阈值（全部使用离线确定性 SpyEmbedder 与合成语料副本，不触碰真实索引）：跨文档近似去重在修改/删除/首部新增后仍与全量重建逐项一致（含向量余弦 `<1e-5`、id 重编号与 manifest 行号映射、删除零残留、BM25 同步重建、无 `.tmp` 残留）、无变更 no-op 不嵌入不改 mtime、纯删除 `embedded_text_count==0`、`documents` 与 `uploads` 同名文件隔离、配置指纹变化或缺 manifest 抛错与 CLI 回退/`--strict-incremental`、`SIM_THRESHOLD` 过滤及全过滤回退 `CANDIDATE_POOL`、`RELEVANCE_THRESHOLD` 边界（严格 `<` 拒答、`==` 不拒答、只用 `dense` 不受 `rerank_score` 干扰）、离线阈值曲线与真实 `retrieve` 逐题对拍、API/CLI 拒绝 `test` 调参（断言拒绝前未加载题目）、Youden J 精确平局规则、索引损坏报错含全量重建指引。
- **P1-4 ANN 压测与 Agent 端到端基建（新增 20 项，全离线 mock/小矩阵，不联网、不下载模型）**：
  - 索引异常显式报错不静默返回空：未加载 `VectorStore.search` 抛 `RuntimeError`、空目录 `retrieve` 抛含 `build_index` 的 `FileNotFoundError`、损坏 `vectors.npy` 与行数不匹配抛含重建指引的 `RuntimeError`、FAISS 缺文件/坏字节/`ntotal` 与 `d` 不符抛带 `bench_ann.py` 重建指引的异常，以及 `IVFFlat` 在 `nprobe` 增大时候选集超集关系保证 Recall 单调不减、小矩阵读写往返正确；
  - Recall@10 集合交集定义与 NumPy 精确近邻对拍、`sample_ann_queries` 用 `TEST_ONLY_MARKER` 哨兵证明只采 `dev` 问题与文档原句且同种子可复现、`split_documents` 新增可选参数与默认行为 100% 兼容；
  - `OpenAICompatLLM` 的 `total_usage` 累加（含 `prompt_cache_hit_tokens`/`prompt_cache_miss_tokens`）与非 200 响应计 `failed_requests`，保持 `chat` 返回 str、`chat_with_tools` 返回 dict 签名不变；
  - `Agent` 参数摘要截断 120 字、非法 JSON `args_parse_ok=False`、工具抛异常被 `_execute_tool_safe` 捕获并在 trace 记 `ok=False` 且回传 `"错误："` 给模型；连续 20 轮对话 `history` 恒 `<=10` 条、始终 `user` 开头交替且不含 `tool` 消息；`Agent` 单实例复用 `self.llm` 累加 token；
  - `eval_agent` 纯函数规则（`extract_last_number` 千分位/负号/小数、三种 `tool_mode` 匹配、1e-2 容差边界、拒答前 50 字窗口与 `refused_anywhere` 诊断分离、四类 `score_task`）、36 题入库题库 schema 校验，以及 `run_benchmark` 诱饵答案防泄漏测试（特殊期望数值绝不进入模型输入，且 token 差值按每题 `Agent` 实例精确累加）。

## 配置说明

主要环境变量见 `.env.example`，核心项如下：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODE` | `deepseek` | 运行模式：`deepseek` / `dashscope` / `offline` |
| `DEEPSEEK_API_KEY` | 空（未填走离线回显） | DeepSeek API Key（或按对应模式配置兼容接口 Key） |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | DeepSeek 接口地址（OpenAI 兼容） |
| `LLM_MODEL` | `deepseek-chat`（DeepSeek 模式） | 对话模型名；也可通过环境变量显式覆盖 |
| `EMBEDDING_PROVIDER` | `local` | 向量方案：`local` / `dashscope` / `hash` |
| `EMBEDDING_LOCAL_MODEL` | `BAAI/bge-small-zh-v1.5` | 本地向量模型（512 维） |
| `EMBEDDING_BATCH_SIZE` | `16` | 本地嵌入批大小（兼顾峰值内存与吞吐） |
| `RETRIEVAL_STRATEGY` | `hybrid` | 检索策略：`dense` / `hybrid` |
| `SIM_THRESHOLD` | `0.0` | 检索候选过滤阈值（作用于稠密相似度预筛） |
| `RELEVANCE_THRESHOLD` | `0.52`（由 dev 按最大 Youden J 标定） | 第二层拒答阈值：最终 Top-K 最大稠密余弦 `<` 该值则硬拒答（不调 LLM），可用 `scripts/tune_threshold.py --split dev` 重标定 |
| `RERANK_ENABLED` | `0`（默认关） | 是否开启 Cross-Encoder 精排（开启后延迟进入秒级，按需开启） |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | 精排模型（fastembed `TextCrossEncoder` ONNX） |
| `RERANK_BATCH_SIZE` / `RERANK_THREADS` | `1` / `4` | 精排推理批大小与 ONNX CPU 线程数（实测最快且长尾最小组合） |
| `CITATION_ENABLED` | `1` | 是否启用带 `[n]` 编号的引用 Prompt 与代码层引用合法性校验/映射 |
| `MMR_ENABLED` | `1` | 是否开启 MMR 多样性去重（在精排之后执行） |
| `MMR_LAMBDA` | `0.7` | MMR 相关性权重（1-λ 为多样性权重） |
| `CANDIDATE_POOL` | `20` | MMR 候选池大小 |
| `TOP_K` | `4` | 最终返回给 LLM 的 chunk 条数 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | 文本分块长度与重叠字符数 |

## 已知局限与改进路线

当前系统是一个**功能完整、评测纪律严格、且主动暴露真实失效模式的 RAG 工程原型**。以下局限均来自实测数据，未做粉饰：

1. **Cross-Encoder 精排的效果—延迟权衡**：开启精排能把冻结 test 库内 Hit@4 推到 0.974、误拒率压到 2.56%，但纯 CPU 推理使检索 P50 延迟从约 27 ms 升至 **5.6 s**（P95 11.4 s）。`BAAI/bge-reranker-base` 是未量化的 1.1 GB ONNX 模型，对中文块（token 多）延迟约为英文块的 2 倍。当前默认关闭精排；对实时对话场景可考虑更小精排模型、ONNX INT8 量化或 GPU 推理，本文档未在这些未实测路径上虚报指标。
2. **拒答硬阈值对 near-OOD 与参数耦合的边界**：`RELEVANCE_THRESHOLD=0.52` 在 dev 上按最大 Youden J 标定并在冻结 test 单次复核拿到 FRR 0/39、OOD 硬拦截 10/10，但 dev/test 的 OOD 都各只有 10 道且多为通用生活话题。面对与安全语料词汇高度重叠的擦边库外问题（near-OOD），余弦绝对阈值仍可能与库内题重叠；且该阈值针对 `bge-small-zh-v1.5` + `hybrid`（不开 Rerank）标定，若改换向量模型或开启 Rerank 改变了 Top-4 块构成，应在 dev 重新标定。
3. **跨语言向量与回答语言错位**：默认向量模型是中文优化的 `BAAI/bge-small-zh-v1.5`，对英文论文细粒度描述区分度弱于多语言模型；同时 `SYSTEM_PROMPT` 固定中文回答，与英文 `keywords` 字面匹配错位，压低 `keyword_coverage`。
4. **500 字符硬切的跨块断句问题**：实测出现证据句在 `enabl` 处被切到相邻两块（如 `q-0071`），需要模型同时引用 `[1, 2]` 拼接才能答全，也使“单块完整包含 `evidence_quote`”的离线字符串指标产生伪阴性（严格 79.3% vs 前缀兼容 82.8%，剩余部分正是跨块拼接案例）。后续可评估按句子边界切分与父子块检索。
5. **剩余极少数检索漏召**：开启 Rerank 后 test 仍有 1 题（`q-0081`，Hit@4 38/39）因正确块未进候选池 Top-20 而未被精排捞起；粗召回候选池深度（`CANDIDATE_POOL`）与查询改写是精排之上的上限约束。
6. **增量索引的工程边界与真实耗时分布**：实测修改/删除 1 篇增量在 6,330 块（含 40 篇 PDF）规模下总耗时约 33.4–33.5s，相比冷全量 379s 提速约 11.4 倍，但**远未到毫秒级**——因为为严格保证跨文档贪心去重结果与全量一致，增量仍对所有现存文件重跑 `load → clean → split`（含 40 篇 PDF 重解析）与全局 `deduplicate_chunks`（实测约 30.9s）并重建全量 BM25 倒排与落盘校验（实测约 2.1s）。未变更文档的**文本候选与向量**层面，向量 100% 按文本精确复用（仅极少数删除后因去重恢复首次进入存活集的文本需首次嵌入），但文本解析与去重尚未做候选缓存；后续可引入「按源文件 SHA 缓存候选分块」消除未变 PDF 的重复解析。PDF 文件的 `chunk_index` 按页从 0 起算，需结合 `page` 定位页内块。首次在旧版无 `manifest.json` 的索引上执行 `--incremental` 会按设计触发一次回退全量重建以建立 manifest。
7. **Agent 判分器与工具输出契约尚未结构化**：本轮 36 题两轮实测严格完成率为 86.11% 与 75.0%，但轨迹审计表明两次数值失败/三次失败全部源于散文末尾数字抓取、固定短语拒答漏检与过窄工具白名单（`calculator` 实际返回值两轮 16/16 全对）。当前评测器的字符串规则只能作为保守下界参考，生产落地需改为比对工具结构化返回值 + JSON 输出约束 + 对照上下文的语义拒答/幻觉裁判。
8. **Agent 工具返回文本膨胀与重复检索推高输入 token**：Pass 2 实测单题平均 2,676.64 tokens，其中纯计算题约 1,030，而知识检索题（平均搜 2.0 次）约 3,118、多步题约 4,182、OOD 反复换词重搜（平均 3.0 次）约 3,261、最高单题 7,135。输入上下文而非输出才是 token 成本大头（输出仅占 7.39%），同会话检索缓存、工具返回瘦身与空结果早停尚待 A/B 实施验证。
9. **默认向量检索在超大规模下才需要 ANN 接入，跨语言与阈值边界依旧存在**：11,137 块实测表明 BGE 查询编码（P50 9.45 ms）远大于 NumPy 暴力内积（P50 2.78 ms），当前业务库保留 NumPy 是合理权衡；若未来业务库扩到几十万块以上，可将 `ann.py` 中已验证的 `IndexIVFFlat`（如 `nprobe=16`，Recall 94.0%）接入 `VectorStore`，但更换索引或向量模型后必须重新核对 `RELEVANCE_THRESHOLD` 并复核检索评测。
10. **Agent 跨轮历史只保留文本问答对**：虽然避免了 `[-10:]` 切断 `tool` 配对导致的 API 报错，但若下一轮追问依赖上一轮“未写进最终回答的中间检索片段细节”，跨轮上下文信息会缺失。

按优先级推进的后续改进路线（对应 `docs/plans/p1.md` 预注册方案）：
1. **已完成：Reranker、引用定位与 Claim 级 Judge 去泄漏**（实测结果、延迟代价与抽检见上文各节）。
2. **已完成：索引增量维护与 dev 阈值标定**（按源文档 SHA256 增量更新/删除 + manifest 指纹校验 + 原子写盘；`RELEVANCE_THRESHOLD` 由 dev 网格按最大 Youden J 选为 0.52 并在冻结 test 单次复核，见上文）。
3. **已完成：万级 ANN 对比与 Agent 端到端评测**：在 11,137 真实文本块压测池上实测 NumPy 暴力、`IndexFlatIP` 与 `IndexIVFFlat`（`nlist=64`, 5 档 `nprobe`）的 Recall@10–延迟曲线与异常显式报错；建立 36 题 Agent 端到端 Function Calling 题库与评测器（规则先冻结 push 再跑），公开两轮严格指标、事后轨迹审计、运行间方差与实测 token 成本/ROI。
4. **下一步候选（未实施，不虚报预期指标）**：① Agent 判分结构化（比对 `calculator` 工具返回值 + JSON `final_answer` 契约 + 语义拒答裁判）并在 dev 子集做判分器一致性校准；② 同会话检索去重缓存、工具返回片段瘦身与空结果早停，在保持完成率不下降的前提下做 token 降本 A/B；③ 未变更文档候选分块缓存，压缩增量索引剩余的 ~31 s 解析与去重开销。

## 参考与致谢

本项目在实现思路上参考了 [datawhalechina/llm-universe](https://github.com/datawhalechina/llm-universe) 的 RAG 教学框架，并在混合检索、精确去重、评测划分纪律、原生 Function Calling、本地 ONNX 推理调优与误差归因上做了独立扩展：

- [DeepSeek API Docs](https://api-docs.deepseek.com/zh-cn/)：对话与 Function Calling 接口。
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)：本地向量模型（默认）。
- [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base)：可选 Cross-Encoder 精排模型（`RERANK_ENABLED=1` 时启用）。
- [fastembed](https://github.com/qdrant/fastembed)：Qdrant 开源的轻量 ONNX 推理库（无需安装 PyTorch）。
- [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)：文本分块组件。
- [pypdf](https://github.com/py-pdf/pypdf)：PDF 页面文本提取。
- [阿里云百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/)：可选云端模型服务。

## License

代码采用 [MIT](./LICENSE) © MJNBA 开源许可。

> 版权说明：`data/documents/20-*.txt`–`59-*.txt` 为公开学术论文的文本提取，仅用于本地学术研究、评测复现与学习交流，原始论文著作权归原作者及对应出版机构所有；详细元数据与 DOI 见 `data/documents/SOURCES.json`。MIT 许可仅覆盖本仓库代码，不适用于上述第三方论文文本。
