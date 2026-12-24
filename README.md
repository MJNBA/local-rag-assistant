# 本地知识库 RAG 助手（Local RAG Assistant）

一个**可本地离线跑通、具备企业级评测与工程化纪律**的检索增强生成（RAG）问答系统：支持本地 BGE 向量与混合检索（BM25 倒排 + 稠密向量 + RRF + MMR）、DeepSeek / 阿里云百炼对话、原生 Function Calling 轻量 Agent 与多轮对话，内置 Streamlit 可视化界面、冻结评测集与 pytest 测试。零 API Key 也可通过「离线回显」完成「加载 → 清洗 → 切块 → 向量化 → 检索 → 生成」全链路验证。

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Tests](https://img.shields.io/badge/Tests-35%20passed-brightgreen)

> **当前规模与基线（冻结版 `experiments/baseline_p1_1.json`）**：59 篇文档（19 篇中文 RAG/Agent 教程 + 40 篇安全/机器学习原版论文）、**6,330 个文本块**、**120 题冻结评测集**（dev 71 / test 49，各含 10 道库外拒答题）。
> 在 6,330 chunks 上，**混合检索（hybrid）相比纯稠密（dense）的 Hit@4 提升 +18.03pp（dev：0.705 → 0.885）与 +12.82pp（test：0.667 → 0.795）**，hybrid 检索 P50 / P95 延迟约 **21 ms / 30–32 ms**。同时如实披露了扩规模后的真实失效模式（证据块级命中落差、跨语言关键词失真与软拒答归因），而非只展示小规模高分。

## 界面演示

![本地知识库 RAG 助手界面](docs/images/demo.png)

## 架构

```mermaid
flowchart LR
    A[本地文档<br/>txt / md / pdf] --> B[清洗与精确去重<br/>cleaner（稀有 bigram 前缀剪枝）]
    B --> C[切块<br/>splitter]
    C --> D[向量化<br/>BGE ONNX（batch=16）/ 百炼 / 哈希]
    C --> E[词法倒排索引<br/>BM25 postings（向量化累加）]
    D --> F[检索<br/>dense / hybrid]
    E --> F
    F --> G[RRF 融合 + 阈值过滤 + MMR 去重]
    G --> H{拒答阈值判定}
    H -->|最高相关度不足| I[明确拒答 / 空上下文]
    H -->|通过| J{LLM 模式}
    J -->|DeepSeek / 百炼| K[生成回答]
    J -->|离线回显| L[检索片段回显]
    K --> M[轻量 Agent<br/>原生 Function Calling]
```

## 核心特性

- **混合检索与算法等价的高效实现**
  - 自实现 BM25（倒排索引 `postings` + 静态权重因子预算 + NumPy 向量化累加），与朴素逐文档扫描公式等价（单测断言最大绝对误差 `< 1e-5`）；
  - 稠密向量与 BM25 分数经 RRF 融合，叠加 `SIM_THRESHOLD` 过滤与 `MMR` 多样性重排（MMR 前对分数做 min-max 归一化，防止 RRF 分数与余弦相似度尺度错配导致多样性项挤掉高相关候选）；
  - 精确 chunk 去重：用稀有度全局排序的**单边 bigram 前缀鸽巢剪枝**加速 Jaccard 比较，不损失任何一对候选（单测与朴素 O(N²) 实现逐项对拍完全一致）；
  - 向量库指纹缓存：按索引文件 `mtime/size` 缓存已加载的 `VectorStore` 与 BM25 倒排表，避免每次查询重载几千条 JSON 与重建索引（索引重建后自动失效重载）。
- **面向真实多文档库的评测体系**
  - 120 题冻结评测集（100 库内 + 20 库外），固定 `dev` / `test` 划分与 SHA256 清单（`data/eval/split_manifest.json`），锁定 `tuning_allowed_split="dev"`；
  - 新入库的 40 篇外部论文按固定随机种子 20/20 隔离分给 dev/test（文档级零交叉），避免同源内容泄漏；原 46 题保持原划分不动并用规范哈希锁定；
  - 指标覆盖检索（Hit@4、Recall@4、MRR、P50/P95 延迟）与端到端生成（拒答率、库内误拒率、硬阈值拦截率、关键词覆盖率、LLM-as-Judge 相关性与忠实度），支持逐题落盘与离线抽检。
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

首次使用本地 BGE 会自动下载 `BAAI/bge-small-zh-v1.5`（约 90 MB，ONNX 量化/蒸馏模型），之后完全离线；网络受限时可设置镜像 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。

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
│   ├── eval_retrieval.py           # 检索评测（支持 --strategy / --split / --out）
│   └── eval_rag.py                 # 端到端生成评测（逐题实时落盘 review JSONL）
├── src/
│   ├── config.py                   # 环境变量与运行配置
│   ├── loader.py                   # 文档加载（.txt / .md / .pdf）
│   ├── cleaner.py                  # 清洗与精确前缀剪枝去重
│   ├── splitter.py                 # 文本分块
│   ├── embeddings.py               # 本地 BGE（可控 batch_size）/ 百炼 / 哈希向量
│   ├── retrieval.py                # BM25 倒排向量化 / RRF / 阈值 / MMR
│   ├── vectorstore.py              # 向量与混合检索
│   ├── metrics.py                  # 检索与生成评测指标
│   ├── llm.py                      # OpenAI 兼容接口 / 离线回显
│   ├── agent.py                    # 原生 Function Calling Agent（AST 计算器 + 历史上限）
│   └── rag.py                      # 管线编排（含带文件指纹的索引缓存）
├── data/
│   ├── documents/                  # 59 篇语料（19 .md 教程 + 40 .txt 论文提取文本 + SOURCES.json）
│   ├── uploads/                    # 运行时上传文档（不入库）
│   ├── index/                      # 本地索引二进制（不入库，可一键重建）
│   └── eval/
│       ├── questions.jsonl         # 120 题冻结评测集
│       ├── split_manifest.json     # 划分清单、哈希锁、随机种子与来源溯源
│       └── question_evidence.jsonl # 逐题证据引文（仅审计用，评测代码不读取）
├── tests/                          # pytest 测试（35 项）
├── experiments/                    # 冻结基线 JSON、抽检报告与实验说明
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

## 检索基线与扩规模对照

### 1. 当前冻结基线（59 篇 / 6,330 chunks，Top-4，`k=4`）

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

## 评测协议与端到端基线

### 运行命令

```powershell
# 检索评测（显式指定策略与输出路径，dev 用于分析，test 用于冻结后报告）
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev --strategy dense
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev --strategy hybrid
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split test --strategy hybrid

# 端到端生成评测（需 DEEPSEEK_API_KEY；逐题实时写入 --review-out 防丢数据）
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 --out experiments/gen_test.json --review-out experiments/gen_test_review.jsonl
```

### 评测集构成与划分纪律（详见 `experiments/README.md`）

- **总量 120 题**：`q-0001`–`q-0046` 为原始 46 题（40 库内 + 6 OOD，`split` 原样保留，规范 JSON 的 SHA256 锁在单测中）；`q-0047`–`q-0106` 为 60 道新增库内题（`single_hop` 30 + `colloquial` 30，由 `deepseek-chat` 按原文引文生成并硬校验）；`q-0107`–`q-0120` 为 14 道人工编写 OOD 拒答题（与原有 6 道合计 20 道 OOD）。
- **划分**：`dev` = 71 题（61 库内 + 10 OOD），`test` = 49 题（39 库内 + 10 OOD）。随机种子 `20261224`；40 篇新外部论文按 20/20 分给 dev/test，新题严格随所属论文走，保证新论文在 dev/test 之间零交叉（原 19 篇教程因保留原题划分仍在两侧出现，已在 manifest 与 `baseline_p1_1.json` 中显式披露）。**`tuning_allowed_split = "dev"`，任何阈值/Prompt 调优不得使用 test。**
- **质检透明度**：题库质检方式为**程序硬校验 + 维护者抽样自检（15 题，非第三方盲标）**，详见 `experiments/p1_1_manual_audit.md`（抽检未发现引文造假或事实幻觉，披露了 5 处关键词断词/跨语言/指代瑕疵并冻结保留）。

### test 集生成端前测结果（59 篇 / 6,330 chunks，`hybrid`，`RELEVANCE_THRESHOLD=0.30`）

生成模型与 Judge 模型均为 `deepseek-chat`，覆盖 test 全部 39 道库内题 + 10 道 OOD 题（完整数据与归因见 `experiments/baseline_p1_1.json`）：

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

当前 **35 passed**，覆盖：
- 清洗、分块与检索基础（含 MMR 分数归一化回归测试）；
- 扩规模工程正确性：BM25 倒排与朴素公式误差 `<1e-5`、去重剪枝与朴素 O(N²) 逐项等价、向量库缓存失效重载、`EMBEDDING_BATCH_SIZE` 透传（mock ONNX，不在 CI 下载模型）；
- 评测集冻结完整性：`questions.jsonl` 字节 SHA256、原 46 题规范 SHA256 防篡改、dev/test ID 无交集且并集为全集、40 篇新文档跨集隔离、目标来源存在性、两两相似度 `<0.75`、`tuning_allowed_split="dev"`、CLI `--strategy/--out` 桩测试，以及冻结基线 JSON 与清单哈希一致性。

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
| `RELEVANCE_THRESHOLD` | `0.30`（待按 dev 重新标定） | 拒答阈值（召回结果中最高稠密相似度低于该值则返回空） |
| `MMR_ENABLED` | `1` | 是否开启 MMR 多样性去重 |
| `MMR_LAMBDA` | `0.7` | MMR 相关性权重（1-λ 为多样性权重） |
| `CANDIDATE_POOL` | `20` | MMR 候选池大小 |
| `TOP_K` | `4` | 最终返回给 LLM 的 chunk 条数 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | 文本分块长度与重叠字符数 |

## 已知局限与改进路线

当前系统是一个**功能完整、评测纪律严格、且主动暴露真实失效模式的 RAG 工程原型**。以下局限均来自实测数据，未做粉饰：

1. **跨语言与英文论文检索短板**：默认向量模型是中文优化的 `BAAI/bge-small-zh-v1.5`，对英文论文库中的细粒度英文实验描述，区分度不如英文/多语言检索模型；同时 `SYSTEM_PROMPT` 固定要求中文回答，与英文关键词字面指标错位。后续可评估多语言/英文 BGE 模型并支持随问题语言生成回答。
2. **证据块召回与切块边界问题（非 Reranker 不能解）**：文档级 Hit@4（0.828）与证据块级命中率（0.483）落差大；固定 500 字符硬切产生缺主语的残句块；检索后缺少 Cross-Encoder 精排，且部分问题缺少论文锚点。
3. **拒答阈值尚未在新规模上标定，双阈值职责待厘清**：`RELEVANCE_THRESHOLD=0.30` 在当前分布上完全未触发（OOD 拒答 100% 依赖 LLM 软拒答，这既贵又有被绕过风险），而 `SIM_THRESHOLD` 与 `RELEVANCE_THRESHOLD` 的过滤分工需要在代码与文档中写清并加边界测试。
4. **LLM-as-Judge 口径偏乐观与字面指标局限**：当前 judge 一次性看到“问题+参考资料+回答”，缺乏逐条主张（claim）的支撑/无支撑判定，存在答案泄漏偏差；`keyword_coverage` 在跨语言场景失真，应降为辅助参考指标，配合引用片段定位与 claim 级核查。
5. **索引构建为全量重建，无增量与删除更新**：当前每次 `build_index.py` 都全量重嵌所有 6,330 块（CPU 约 471 s），新增/修改/删除单篇文档代价大，缺少按文档内容哈希的增量索引与 manifest 一致性保障。
6. **向量检索仍是 NumPy 暴力扫描，Agent 缺端到端 benchmark**：6,330 块规模下暴力矩阵乘仅 0.67 ms 尚可接受，但扩展到万/十万级块后需要 ANN（如 FAISS）索引并量化 Recall-延迟折衷；Agent 目前只有工具函数单测与冒烟测试，缺少工具选择准确率、多步任务完成率的端到端评测集。

按优先级推进的改进路线（对应 `docs/plans/p1.md` 预注册方案）：
1. **Reranker 与生成可信化**：接入本地 Cross-Encoder（如 fastembed `TextCrossEncoder`）精排，报告 Hit@4/MRR 与新增延迟代价；生成端要求输出引用编号并做代码层编号合法性校验；将 judge 改为逐条 claim 核查以消除上下文泄漏，并附人工抽检对照表。
2. **索引增量维护与阈值标定**：按源文档 SHA256 做增量更新/删除并验证与全量重建的一致性；严格只在 `dev` 上扫描 `RELEVANCE_THRESHOLD` 曲线（兼顾库内误拒与 OOD 拦截），选定后再到冻结 `test` 上一次性报告。
3. **万级 ANN 对比与 Agent 端到端评测**：构建 ≥10,000 chunks 压测池对比 FAISS ANN 与暴力 NumPy 的 Recall@10–延迟曲线；为 Agent 建立多工具、多步任务与拒答场景的端到端评测集。

## 参考与致谢

本项目在实现思路上参考了 [datawhalechina/llm-universe](https://github.com/datawhalechina/llm-universe) 的 RAG 教学框架，并在混合检索、精确去重、评测划分纪律、原生 Function Calling、本地 ONNX 推理调优与误差归因上做了独立扩展：

- [DeepSeek API Docs](https://api-docs.deepseek.com/zh-cn/)：对话与 Function Calling 接口。
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)：本地向量模型（默认）。
- [fastembed](https://github.com/qdrant/fastembed)：Qdrant 开源的轻量 ONNX 推理库（无需安装 PyTorch）。
- [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)：文本分块组件。
- [pypdf](https://github.com/py-pdf/pypdf)：PDF 页面文本提取。
- [阿里云百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/)：可选云端模型服务。

## License

代码采用 [MIT](./LICENSE) © MJNBA 开源许可。

> 版权说明：`data/documents/20-*.txt`–`59-*.txt` 为公开学术论文的文本提取，仅用于本地学术研究、评测复现与学习交流，原始论文著作权归原作者及对应出版机构所有；详细元数据与 DOI 见 `data/documents/SOURCES.json`。MIT 许可仅覆盖本仓库代码，不适用于上述第三方论文文本。
