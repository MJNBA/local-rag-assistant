# 本地知识库 RAG 助手（Local RAG Assistant）

一个**可本地离线跑通、具备企业级评测与工程化纪律**的检索增强生成（RAG）问答系统：支持本地 BGE 向量与混合检索（BM25 倒排 + 稠密向量 + RRF）、可选 Cross-Encoder 精排（Rerank）与 MMR 多样性重排、可校验的编号引用定位、DeepSeek / 阿里云百炼对话、原生 Function Calling 轻量 Agent 与多轮对话，内置 Streamlit 可视化界面、120 题冻结评测集、去泄漏的 claim 级 LLM-as-Judge 与 pytest 测试。零 API Key 也可通过「离线回显」完成「加载 → 清洗 → 切块 → 向量化 → 检索 → 生成」全链路验证。

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Tests](https://img.shields.io/badge/Tests-49%20passed-brightgreen)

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
- **轻量 Agent 与多轮对话**：DeepSeek 原生 Tool Calling（`tools` + `tool_calls` 循环，最多 4 步），内置知识库检索 `search_knowledge_base`、安全算术 `calculator`（AST 白名单解析，禁 `eval`）与 `current_time`；对话历史仅保留最近 10 条消息防止上下文无限膨胀。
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
│   ├── build_index.py              # 建库入口
│   ├── ask.py                      # 命令行提问
│   ├── sync_zotero_corpus.py       # Zotero PDF 只读提取同步 / 默认离线 SHA256 完整性校验
│   ├── eval_retrieval.py           # 检索评测（--strategy / --split / --rerank / --out）
│   └── eval_rag.py                 # 端到端生成评测（--rerank / --citations / --judge-mode / --csv-out）
├── src/
│   ├── config.py                   # 环境变量与运行配置
│   ├── loader.py                   # 文档加载（.txt / .md / .pdf）
│   ├── cleaner.py                  # 清洗与精确前缀剪枝去重
│   ├── splitter.py                 # 文本分块
│   ├── embeddings.py               # 本地 BGE（可控 batch_size）/ 百炼 / 哈希向量
│   ├── rerank.py                   # Cross-Encoder Reranker（fastembed ONNX，惰性加载与缓存）
│   ├── retrieval.py                # BM25 倒排向量化 / RRF / 阈值 / MMR
│   ├── vectorstore.py              # 向量、混合与精排检索
│   ├── citations.py                # 引用上下文编号、合法性校验与片段映射
│   ├── judge.py                    # 去泄漏 Claim 级 LLM-as-Judge 与抽检 CSV 导出
│   ├── metrics.py                  # 检索与生成评测指标
│   ├── llm.py                      # OpenAI 兼容接口 / 离线回显（含带引用 Prompt）
│   ├── agent.py                    # 原生 Function Calling Agent（AST 计算器 + 历史上限）
│   └── rag.py                      # 管线编排（query_detail / retrieve / 带文件指纹的索引缓存）
├── data/
│   ├── documents/                  # 59 篇语料（19 .md 教程 + 40 .txt 论文提取文本 + SOURCES.json）
│   ├── uploads/                    # 运行时上传文档（不入库）
│   ├── index/                      # 本地索引二进制（不入库，可一键重建）
│   └── eval/
│       ├── questions.jsonl         # 120 题冻结评测集
│       ├── split_manifest.json     # 划分清单、哈希锁、随机种子与来源溯源
│       └── question_evidence.jsonl # 逐题证据引文（仅审计用，评测代码不读取）
├── tests/                          # pytest 测试（49 项，外部模型全部内存桩隔离）
├── experiments/                    # 冻结基线 JSON、抽检报告/CSV 与实验说明
├── docs/plans/p1.md                # 评测与改进预注册方案（含语料来源变更留痕）
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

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

## 轻量 Agent

配置 LLM Key 后，界面开启「Agent 模式」即可体验原生工具调用与多轮对话：

- `search_knowledge_base(query)`：检索本地知识库并返回文本块；
- `calculator(expression)`：算术计算（`ast.parse` 白名单节点，限制表达式长度与指数上限，禁止任意代码执行）；
- `current_time()`：获取当前时间。

Agent 基于 DeepSeek 原生 Function Calling（`tools` 参数 + `tool_calls` 循环）驱动，最多执行 4 步工具调用后总结；对话历史保留最近 10 条消息控制 token 成本。未配置 Key 时自动退化为检索回显。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

当前 **49 passed**，覆盖：
- 清洗、分块与检索基础（含 MMR 分数归一化回归测试）；
- 扩规模工程正确性：BM25 倒排与朴素公式误差 `<1e-5`、去重剪枝与朴素 O(N²) 逐项等价、向量库缓存失效重载、`EMBEDDING_BATCH_SIZE` 透传（mock ONNX，不在 CI 下载模型）；
- Rerank、引用与 Claim Judge（全部内存桩 mock，不下载模型、不联网）：Rerank 开启/关闭分支与 `rerank_score` 透传、`threads`/`batch_size` 透传给 ONNX、精排在 MMR 前生效、`retrieve(use_rerank=...)` 与 `query_detail` 引用字段、引用编号越界检测与 `文献[67]` 负向后顾回归、关闭引用时 Prompt 与旧格式逐字节兼容、judge 相关性输入不含参考资料与忠实度输入不含问题、按支撑/未支撑列表算分及零主张处理、抽检 CSV 模板行留空与 UTF-8 BOM 编码、CLI `--rerank`/`--judge-mode`/`--csv-out` 桩测试；
- 评测集冻结完整性：`questions.jsonl` 字节 SHA256、原 46 题规范 SHA256 防篡改、dev/test ID 无交集且并集为全集、40 篇新文档跨集隔离、目标来源存在性、两两相似度 `<0.75`、`tuning_allowed_split="dev"`，以及冻结基线 JSON 与清单哈希一致性。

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
| `RELEVANCE_THRESHOLD` | `0.30`（待按 dev 重新标定） | 拒答阈值（最终 Top-K 中最高稠密余弦低于该值则返回空，不被精排分污染） |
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
2. **拒答硬阈值 `RELEVANCE_THRESHOLD=0.30` 尚未在新分布标定**：目前 OOD 题的 `ood_retrieval_empty_rate = 0.000`（10 道 OOD 的硬阈值一次都没触发），100% OOD 拒答依赖 LLM 根据 Prompt 做的“软拒答”——每次白付一次 LLM API 延迟与 token 费用，且理论上存在被诱导绕过风险。同时 `SIM_THRESHOLD`（候选预筛）与 `RELEVANCE_THRESHOLD`（拒答判定）的职责边界需在代码与文档中进一步显式区分。
3. **跨语言向量与回答语言错位**：默认向量模型是中文优化的 `BAAI/bge-small-zh-v1.5`，对英文论文细粒度描述区分度弱于多语言模型；同时 `SYSTEM_PROMPT` 固定中文回答，与英文 `keywords` 字面匹配错位，压低 `keyword_coverage`。
4. **500 字符硬切的跨块断句问题**：实测出现证据句在 `enabl` 处被切到相邻两块（如 `q-0071`），需要模型同时引用 `[1, 2]` 拼接才能答全，也使“单块完整包含 `evidence_quote`”的离线字符串指标产生伪阴性（严格 79.3% vs 前缀兼容 82.8%，剩余部分正是跨块拼接案例）。后续可评估按句子边界切分与父子块检索。
5. **剩余极少数检索漏召**：开启 Rerank 后 test 仍有 1 题（`q-0081`，Hit@4 38/39）因正确块未进候选池 Top-20 而未被精排捞起；粗召回候选池深度（`CANDIDATE_POOL`）与查询改写是精排之上的上限约束。
6. **索引构建为全量重建，无增量与删除更新**：每次 `build_index.py` 都全量重嵌所有 6,330 块（CPU 约 471 s），新增/修改/删除单篇文档代价大，缺少按文档内容哈希的增量索引与 manifest 一致性保障。
7. **向量检索仍是 NumPy 暴力扫描，Agent 缺端到端 benchmark**：6,330 块规模下暴力矩阵乘仅 0.67 ms 尚可接受，但扩展到万/十万级块后需要 ANN（如 FAISS）索引并量化 Recall-延迟折衷；Agent 目前只有工具函数单测与冒烟测试，缺少工具选择准确率、多步任务完成率的端到端评测集。

按优先级推进的后续改进路线（对应 `docs/plans/p1.md` 预注册方案）：
1. **已完成：Reranker、引用定位与 Claim 级 Judge 去泄漏**（实测结果、延迟代价与抽检见上文各节）。
2. **下一步：索引增量维护与阈值标定**：按源文档 SHA256 做增量更新/删除并验证与全量重建的一致性；严格只在 `dev` 上扫描 `RELEVANCE_THRESHOLD` 曲线（兼顾库内误拒与 OOD 硬拦截，最大化 Youden J），选定后再到冻结 `test` 上一次性报告。
3. **后续：万级 ANN 对比与 Agent 端到端评测**：构建 ≥10,000 chunks 压测池对比 FAISS ANN 与暴力 NumPy 的 Recall@10–延迟曲线；为 Agent 建立多工具、多步任务与拒答场景的端到端评测集。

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
