# 实验与基线说明

本目录归档评测结果与里程碑冻结基线，用于可复现的 A/B 对比与回归追踪。

## 文件与版本管理约定

- **入库跟踪**（不受 `experiments/*` 忽略规则影响）：
  - `baseline.json`：早期小规模历史基线（19 篇中文教程、46 chunks、46 题），文件内 `"status": "legacy_19docs_46chunks"`，仅作历史参照，不与新规模基线直接混用。
  - `baseline_p1_1.json`：**当前冻结基线**（59 篇文档、6,330 chunks、120 题冻结评测集），包含语料/索引构建耗时、配置快照、dev/test 划分哈希、dense/hybrid 检索指标、test 生成前测（含旧口径 judge 泄漏标记）、误拒归因与证据块可达性诊断。
  - `p1_1_manual_audit.md`：与 `baseline_p1_1.json` 配套的人工抽检报告（11 新库内 + 4 OOD，非第三方盲标）。
- **仅保留在本地（`.gitignore` 忽略）**：单次运行的 `details` 明细与逐题抽检清单（文件较大且含模型回答全文），如 `p1_1_retrieval_<strategy>_<split>.json`、`p1_1_gen_*.json`、`manual_review_*.jsonl`。汇总指标需手动归档进对应 `baseline*.json` 后才入库。

## 复现当前基线（在仓库根目录执行）

```powershell
# 1. 校验语料完整性（离线 SHA256 校验 SOURCES.json 与本地 .txt 一致）
.venv\Scripts\python.exe scripts\sync_zotero_corpus.py

# 2. 构建索引（全量；首次本地 BGE 会自动下载模型权重）
.venv\Scripts\python.exe scripts\build_index.py

# 3. 检索基线：dev 用于任何参数/策略分析，test 仅在配置冻结后评估一次
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev  --strategy dense  --out experiments/p1_1_retrieval_dense_dev.json
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev  --strategy hybrid --out experiments/p1_1_retrieval_hybrid_dev.json
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split test --strategy dense  --out experiments/p1_1_retrieval_dense_test.json
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split test --strategy hybrid --out experiments/p1_1_retrieval_hybrid_test.json

# 4. 端到端生成评测（需配置 DEEPSEEK_API_KEY；逐题实时落盘 review JSONL，防中途失败丢数据）
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 --out experiments/p1_1_gen_test.json --review-out experiments/p1_1_gen_test_review.jsonl
```

## 指标与字段说明

### 检索评测（`scripts/eval_retrieval.py`）

- **统计范围**：只统计 `type != "out_of_domain"` 的库内题（`dev` 61 题、`test` 39 题），OOD 题不混入 Hit/Recall/MRR。
- **命中口径**：按期望来源文件名是否出现在返回的 Top-K chunk `source` 中计算（单源题下 `hit@k` 与 `recall@k` 相等）。
- **主要字段**：
  - `hit@k` / `recall@k` / `mrr`：Top-K 命中率、召回率与平均倒数排名；
  - `latency_p50_ms` / `latency_p95_ms`：单次 `store.search` 墙钟延迟分位数（脚本先跑 1 次 warmup 预热 ONNX 会话，不计入分位数）；
  - `config_snapshot` / `strategy` / `split` / `k`：便于核对评测条件，避免跨配置误比。
- **`--strategy` 与 `--out`**：支持在命令行显式指定 `dense` 或 `hybrid`（脚本内部临时覆盖配置并在结束后恢复），无需反复改环境变量。

### 生成评测（`scripts/eval_rag.py`）

- `keyword_coverage`：标准关键词在答案文本中的字面包含比例。**局限**：Prompt 固定要求中文回答，英文关键词与断词连字符会导致字面匹配严重偏低，必须结合语义指标阅读。
- `refusal_rate`：OOD 题的拒答比例（越高越好）。
- `in_domain_false_refusal_rate`：库内题被误判为“拒答”的比例（越低越好；由答案头部是否命中拒答特征词判定）。
- `ood_retrieval_empty_rate`：OOD 题在检索阶段因 `RELEVANCE_THRESHOLD` 返回空列表的比例（用于区分硬阈值拦截与 LLM 软拒答）。
- `llm_judge_relevance` / `llm_judge_faithfulness`：1–5 分 LLM-as-Judge 打分。`baseline_p1_1.json` 中记录的是**修复前口径**（judge 同时看到问题、参考资料与模型答案，存在上下文/答案泄漏导致的乐观偏差），报告中已用 `judge_leakage_status` 显式标记，修复后的对照见后续版本基线。
- `mean_gen_latency_s`：包含检索与一次 LLM 调用的单题平均端到端耗时（含网络波动）。

## 划分与调参纪律

- 评测集文件：`data/eval/questions.jsonl`（120 题 = 100 库内 + 20 OOD）。
- 划分清单与哈希锁：`data/eval/split_manifest.json`（`seed=20261224`，`tuning_allowed_split="dev"`）。
- 证据溯源审计文件：`data/eval/question_evidence.jsonl`（保存 `evidence_quote` 供离线审计与证据块命中诊断，**生成与检索评测代码均不读取该文件**，避免答案泄漏）。
- 任何阈值、Reranker 参数或 Prompt 选择只允许依据 **`dev`** 结果调整；`test` 仅用于方案冻结后的最终报告。
