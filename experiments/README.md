# 实验与基线说明

本目录归档评测结果与冻结基线，用于可复现的 A/B 对比与回归追踪。

## 文件与版本管理约定

- **入库跟踪**（不受 `experiments/*` 忽略规则影响）：
  - `baseline.json`：早期小规模历史基线（19 篇中文教程、46 chunks、46 题），文件内 `"status": "legacy_19docs_46chunks"`，仅作历史参照，不与新规模基线直接混用。
  - `baseline_p1_1.json`：59 篇文档、6,330 chunks 语料与 120 题冻结评测集建立时的基线（语料/索引构建耗时、配置快照、划分哈希、dense/hybrid 检索指标、旧口径 test 生成前测与误拒归因）。
  - `baseline_p1_2.json`：**当前完整能力对照基线**（语料与索引与 `baseline_p1_1.json` 完全相同，未重建）：包含 Cross-Encoder Rerank 公平 A/B（dev/test 同进程对照臂 + 精排臂、分组指标、延迟代价）、CPU 精排 batch/threads 压测、1.1 GB ONNX 下载踩坑与解决方案、29 道新增 test 题证据块严格/前缀兼容命中率，以及生成端四组对照（P1-1 历史前测、Run C 同答案重评消融、Run A 无精排+引用+claim judge、Run B 精排+引用+claim judge）与引用解析器 bug 修复前后留痕。
  - `p1_1_manual_audit.md`：题库构建阶段的质量抽检报告（11 新库内 + 4 OOD，维护者抽样自检，非第三方盲标）。
  - `p1_2_manual_audit.md` / `p1_2_human_audit.csv`：引用定位与 claim judge 抽检报告及可填写 CSV（65 行 = **49 行人工判定留空模板** + **16 行 AI 对照原文审阅样例**，后者逐行注明非人类盲标）。
- **仅保留在本地（`.gitignore` 忽略）**：单次运行的 `details` 明细与逐题完整回答 JSONL（文件较大），如 `p1_*_retrieval_*.json`、`p1_*_gen_*.json`、`*_review.jsonl`、`p1_*_audit.csv` 中间副本。汇总指标与结论需手动归档进对应 `baseline*.json` 后才入库。

## 复现命令（在仓库根目录执行）

```powershell
# 1. 校验语料完整性（离线 SHA256 校验 SOURCES.json 与本地 .txt 一致）
.venv\Scripts\python.exe scripts\sync_zotero_corpus.py

# 2. 构建索引（全量；首次本地 BGE 会自动下载向量模型权重）
.venv\Scripts\python.exe scripts\build_index.py

# 3. 检索评测：dev 用于任何参数/策略分析，test 仅在配置冻结后评估一次
# --rerank / --no-rerank 显式控制精排（默认由环境变量 RERANK_ENABLED 决定，缺省为关）
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev  --strategy hybrid --no-rerank --out experiments/dev_hybrid.json
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split dev  --strategy hybrid --rerank    --out experiments/dev_rerank.json
.venv\Scripts\python.exe scripts\eval_retrieval.py --k 4 --split test --strategy hybrid --rerank    --out experiments/test_rerank.json

# 4. 端到端生成评测（需配置 DEEPSEEK_API_KEY；逐题实时落盘 review JSONL 防中途失败丢数据）
# 无精排 + 引用 + claim judge（对应 baseline_p1_2.json 的 Run A）：
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 `
  --no-rerank --citations --judge-mode claim `
  --out experiments/gen_run_a.json --review-out experiments/gen_run_a_review.jsonl `
  --csv-out experiments/gen_run_a_audit.csv

# 开启精排 + 引用 + claim judge（对应 Run B）：
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 `
  --rerank --citations --judge-mode claim `
  --out experiments/gen_run_b.json --review-out experiments/gen_run_b_review.jsonl `
  --csv-out experiments/gen_run_b_audit.csv

# 旧口径复现（关闭引用 + legacy judge，对齐 baseline_p1_1.json 前测）：
.venv\Scripts\python.exe scripts\eval_rag.py --split test --max-judge 100 `
  --no-rerank --no-citations --judge-mode legacy `
  --out experiments/gen_legacy.json --review-out experiments/gen_legacy_review.jsonl
```

> 开启 `--rerank` 首次运行需下载 `BAAI/bge-reranker-base` 的 `onnx/model.onnx`（约 1.11 GB）。若镜像配额报错或 `fastembed 0.7.4` 因子目录元数据 bug 提前判定下载完成，请参照根目录 `README.md`「Reranker 大模型下载排障」用 `HF_HUB_DISABLE_XET=1` + `hf_hub_download` 断点续传落盘。

## 指标与字段说明

### 检索评测（`scripts/eval_retrieval.py`）

- **统计范围**：只统计 `type != "out_of_domain"` 的库内题（`dev` 61 题、`test` 39 题），OOD 题不混入 Hit/Recall/MRR。
- **命中口径**：按期望来源文件名是否出现在返回的 Top-K chunk `source` 中计算（单源题下 `hit@k` 与 `recall@k` 相等）；文档级命中不等于包含证据原句的 `chunk` 进入 Top-K，证据块可达性需额外核对 `chunk_index` 或块文本。
- **主要字段**：
  - `hit@k` / `recall@k` / `mrr`：Top-K 命中率、召回率与平均倒数排名；
  - `latency_p50_ms` / `latency_p95_ms`：单次 `store.search` 墙钟延迟分位数（含精排推理，脚本先跑 1 次 warmup，不计入分位数）；
  - `rerank_enabled` / `rerank_model` / `rerank_batch_size` / `rerank_threads` / `rerank_order`（`rerank_then_mmr`）/ `strategy_label`；
  - `config_snapshot` / `strategy` / `split` / `k`：便于核对评测条件，避免跨配置误比。
- **精排与检索分数关系**：`VectorStore.search` 返回的每个结果含 `score`（原召回/RRF 分）、`dense`（原始稠密余弦）、`rerank_score`（未开精排为 `None`）。`RELEVANCE_THRESHOLD` 拒答阈值始终按 `max(h["dense"])` 判定，不会因开启精排而改变相似度量纲。

### 生成评测（`scripts/eval_rag.py`）

- `keyword_coverage`：标准关键词在答案文本中的字面包含比例。**局限**：Prompt 默认中文回答，英文关键词与 PDF 断词连字符会导致字面匹配偏低，只作辅助参考。
- `refusal_rate`：OOD 题被判拒答的比例（越高越好）。注意 `refusal_detected` 检查答案前 50 字符是否含拒答特征词，因此“开头先说未找到、后面补充周边引用资料”的**半拒答**也会命中；`in_domain_pure_refusal_no_citation_rate` 与 `in_domain_partial_refusal_with_citation_rate` 把纯拒答（无引用）与带引用的半拒答拆开报告。
- `in_domain_false_refusal_rate`：库内题 `refusal_detected` 为真的总比例。
- `ood_retrieval_empty_rate`：OOD 题在检索阶段因 `RELEVANCE_THRESHOLD` 返回空列表的比例（用于区分硬阈值拦截与 LLM 软拒答）。
- `--judge-mode`：
  - `claim`（默认，修复后口径）：调两次独立裁判——`build_relevance_messages` 只看问题+回答，`build_faithfulness_messages` 只看参考资料+回答并输出 `supported_claims` / `unsupported_claims`，代码按 `1 + 4 * n_sup / (n_sup + n_unsup)` 算 1–5 分，消除裁判直接照抄参考资料打高分的泄漏。零主张（纯拒答等）按约定记 `faithfulness=5.0` 并置 `no_factual_claims=True`。
  - `legacy`：保留修复前单次调用同时给问题、资料与答案的旧口径，**仅用于复现历史基线与 Run C 消融，不用于报告新结果**。
- 新增汇总字段：
  - `mean_unsupported_claim_ratio_with_claims`：有事实主张样本的平均未支撑主张比例（比含零主张满分均值的 faith 更能反映幻觉）；
  - `mean_faithfulness_on_claim_bearing_samples`：有事实主张样本的平均 faithfulness；
  - `effective_answer_rate_rel_ge4_and_not_refused`：库内题中 `relevance >= 4` 且未被判定为拒答的比例（综合衡量“既答对又没误拒”）。
- 引用字段（review JSONL 与 CSV）：`cited_ids`、`invalid_citation_ids`、`citation_valid`、`has_citation`、`cited_sources`（编号映射到 `source`、`chunk_index`、`quote`）、`hit_chunk_indices`。`citations.py` 用 `(?<!文献)(?<!论文)` 排除题干中复述的“文献[67]”等参考文献编号。
- CSV 列结构（17 列）：`记录来源`、`题号`、`题目类型`、`题目`、`模型答案`、`引用编号列表`、`越界引用编号`、`引用编号是否合法`、`是否含有效引用`、`引用片段映射（编号 -> 来源文件 / 片段摘录）`、`模型自评 supported_claims`、`模型自评 unsupported_claims`、`未支撑主张比例`、`judge_faithfulness_1_5`、`judge_relevance_1_5`、`人工判定（supported / partially_supported / unsupported / wrong_citation）`、`人工备注`。默认导出的模板行最后两列留空，供真实人工审阅填写。

## 划分与调参纪律

- 评测集文件：`data/eval/questions.jsonl`（120 题 = 100 库内 + 20 OOD）。
- 划分清单与哈希锁：`data/eval/split_manifest.json`（`seed=20261224`，`tuning_allowed_split="dev"`）。
- 证据溯源审计文件：`data/eval/question_evidence.jsonl`（保存 `evidence_quote` 供离线审计与证据块命中诊断，**生成与检索评测代码均不读取该文件**，避免答案泄漏）。若按 `split` 过滤证据块命中率统计，应以 `questions.jsonl` 中题目的 `split` 字段为准（`question_evidence.jsonl` 内的 `split` 字段含历史记录，不宜单独作为过滤依据）。
- 任何阈值、Reranker 参数或 Prompt 选择只允许依据 **`dev`** 结果调整；`test` 仅用于方案冻结后的最终报告。
