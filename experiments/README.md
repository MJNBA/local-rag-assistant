# 实验与基线说明

本目录归档评测结果与冻结基线，用于可复现的 A/B 对比与回归追踪。

## 文件与版本管理约定

- **入库跟踪**（不受 `experiments/*` 忽略规则影响）：
  - `baseline.json`：早期小规模历史基线（19 篇中文教程、46 chunks、46 题），文件内 `"status": "legacy_19docs_46chunks"`，仅作历史参照，不与新规模基线直接混用。
  - `baseline_p1_1.json`：59 篇文档、6,330 chunks 语料与 120 题冻结评测集建立时的基线（语料/索引构建耗时、配置快照、划分哈希、dense/hybrid 检索指标、旧口径 test 生成前测与误拒归因）。
  - `baseline_p1_2.json`：Cross-Encoder Rerank 公平 A/B 与生成/引用/judge 对照基线（语料与索引与 `baseline_p1_1.json` 完全相同，未重建）：包含 Cross-Encoder Rerank 公平 A/B、CPU 精排压测、下载踩坑记录、证据块严格命中率，以及 P1-1 历史前测、Run C 同答案重评消融、Run A、Run B 与引用解析器 bug 修复前后留痕。
  - `baseline_p1_3.json`：增量索引与阈值标定基线（语料、切块参数与冻结题库未改）：包含增量 vs 全量重建的真实语料隔离压测耗时（拆分模型冷/热加载与纯嵌入推理，增量修改 1 篇、删除 1 篇、无变更 no-op 及独立全量重建参照）与硬一致性校验（source/文本多重集合、有序序列、行余弦误差 `<1e-5`、删除清理、原库原索引未改动证明），两层阈值职责说明、`dev` 网格（0.10~0.70 步长 0.02）完整曲线与 `tau*` 选值过程，以及选定后在冻结 `test` 的单次阈值复核结果。
  - `baseline_p1_4.json`：P1-4 万级 ANN 压测与 Agent 端到端 Function Calling 评测基线。包含 11,137 真实块压测池 manifest 与完整 ANN 压测报告（7 个检索方法 Recall@10、search-only 与含查询嵌入双口径延迟分位数、建索引耗时与体积）；36 题 Agent 评测集 SHA256、规则冻结锁 commit（`f199790`）、运行前离线 gold 可检索性核对（18/18）；**Pass 1 主运行严格指标与 Pass 2 Token 专项复测严格指标完整 JSON**、事后非盲轨迹审计对照、运行间翻转统计、模型别名实测（`deepseek-chat`→`deepseek-flash` 非思考）以及按官方价格与缓存命中区间计算的成本上下界。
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

# 5. 阈值标定（纪律：只允许在 dev 网格选参；选定并写文档后再对 test 做单次复核）
# --split test 会直接报错退出（SystemExit code=2），不会加载题目或执行检索
.venv\Scripts\python.exe scripts\tune_threshold.py --split dev --no-rerank --out experiments/threshold_dev_curve.json
# 把 dev 选定阈值更新到 config.py 与 .env.example（也可手动改）：
.venv\Scripts\python.exe scripts\tune_threshold.py --split dev --no-rerank --apply
# 冻结 test 单点复核（不搜索、不写配置；--threshold 填 dev 选出的 tau*）：
.venv\Scripts\python.exe scripts\eval_threshold.py --split test --threshold 0.52 --out experiments/test_threshold_frozen_check.json

# 6. 增量索引更新与真实语料压测
# 正常更新（自动按 manifest SHA256 对比；无 manifest 或指纹不符时 CLI 默认告警并回退全量重建）：
.venv\Scripts\python.exe scripts\build_index.py --incremental
# 严格增量（manifest 缺失或指纹不符直接报错退出返回码 2，不回退）：
.venv\Scripts\python.exe scripts\build_index.py --incremental --strict-incremental
# 隔离压测（在系统临时目录复制全部文档操作，CPU 重负载、约 20 余分钟，期间勿并行重任务；不改动 data/documents 和 data/index）：
.venv\Scripts\python.exe scripts\bench_incremental.py --out experiments/p1_3_incremental_real_bench.json

# 7. 万级 ANN 压测（需先安装可选依赖 requirements-optional.txt）
.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
# 首次运行会构建并缓存 11,137 块压测池到 data/ann_bench/（纯嵌入约 369 s，后续命中缓存直接压测）
.venv\Scripts\python.exe scripts\bench_ann.py --out experiments/ann_bench_p1_4.json

# 8. Agent 端到端 Function Calling 评测（真实 DeepSeek API，规则口径先见 docs/plans/p1.md §4 冻结锁）
# 逐题独立新建 Agent；每题完成即原子重写 review JSONL；支持 --run-tag 区分正式跑与复测
.venv\Scripts\python.exe scripts\eval_agent.py --env-file .env --run-tag primary `
  --out experiments/agent_eval_p1_4_summary.json --review-out experiments/agent_eval_p1_4_review.jsonl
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

## 索引 manifest 与增量阈值相关口径

- **`data/index/manifest.json`（gitignored，本地生成）**：记录每个源文件的 `origin_key`（`documents/<name>` 或 `uploads/<name>`）、`sha256`（原始文件字节）、`row_indices` 与 `chunk_ids`、嵌入/切块 `fingerprint`，以及 `vectors.npy`、`chunks.json` 的 `sha256`（防写盘中断混写）。
- **增量一致性原理**：`deduplicate_chunks` 为跨文档顺序敏感贪心去重，因此增量对全量文件重算 `load→clean→split` 与全局去重（纯 CPU、不跑嵌入模型）以保证候选序列与全量一致，存活块序列与全量完全相等；向量层面按文本精确复用旧索引向量，只嵌入旧索引中没有的新存活文本。
- **两层阈值**：
  - `SIM_THRESHOLD`（`vectorstore.py`）：稠密余弦候选预筛，全部被过滤时回退取 dense 前 `CANDIDATE_POOL`（不拒答）。
  - `RELEVANCE_THRESHOLD`（`rag.py retrieve`）：最终 Top-K `max(h["dense"])` 严格小于阈值且阈值 `>0` 时返回空（硬拒答不调 LLM）。离线扫描用 `collect_max_dense_scores` 在无拒答截断下每题检索一次记录 `max_dense_raw`，逐阈值按同一谓词判定（有单测与真实 `retrieve` 对拍）。
- **阈值调参防泄漏**：`src.thresholds.run_dev_tuning` 与 `scripts/tune_threshold.tune_threshold` 对 `split != "dev"` 抛 `TuningSplitError`；`tune_threshold.py` 的 `--split` 参数非 `"dev"` 直接 `SystemExit(2)`。

## 划分与调参纪律

- 评测集文件：`data/eval/questions.jsonl`（120 题 = 100 库内 + 20 OOD）。
- 划分清单与哈希锁：`data/eval/split_manifest.json`（`seed=20261224`，`tuning_allowed_split="dev"`）。
- 证据溯源审计文件：`data/eval/question_evidence.jsonl`（保存 `evidence_quote` 供离线审计与证据块命中诊断，**生成与检索评测代码均不读取该文件**，避免答案泄漏）。若按 `split` 过滤证据块命中率统计，应以 `questions.jsonl` 中题目的 `split` 字段为准（`question_evidence.jsonl` 内的 `split` 字段含历史记录，不宜单独作为过滤依据）。
- 任何阈值、Reranker 参数或 Prompt 选择只允许依据 **`dev`** 结果调整；`test` 仅用于方案冻结后的最终报告。

## P1-4 ANN 与 Agent 评测口径说明

### ANN 压测（`scripts/bench_ann.py`、`src/ann.py`）

- **池与查询独立性**：压测池为 59 篇清洗文档以 `chunk_size=300, chunk_overlap=60` 重切的 11,137 个真实文本块（不去重凑数、不复制，业务索引保持 500/80 不变）。查询共 200 条，固定 `seed=20261224`：`from_dev_questions_n=60` 只读取 `questions.jsonl` 中 `split=="dev"` 的 `question` 字符串（绝不碰 `test`），`from_doc_sentences_n=140` 取自清洗后原文中长度 18～90 字符的去重句子。
- **`recall_at_10_vs_numpy_brute`**：以 L2 归一化内积（余弦）经 `np.argsort(-sims, kind="stable")` 得到的精确 Top-10 为真值，计算 Top-10 ID 集合交集比例后取均值。
- **延迟双口径**：`search_only_p50/p95/mean_ms` 仅对检索调用计时（查询向量预先算好，预热 5 题后测 200 题）；`e2e_with_query_embed_*_ms` 每题现场 `embed_query` 再检索。`query_embed_only_latency_ms` 单独给出查询编码本身的延迟基准，便于拆解瓶颈。
- **体积与构建**：`build_s`（`train_s + add_s`）含 `nlist=64` 聚类训练与加向量；`index_file_mb` 为 `save_faiss_index` 原子落盘后的真实 `.faiss` 文件 MB（读回校验 `ntotal` 与 `d` 通过后才压测），暴力法报告 `vector_matrix_mb`。
- **缓存校验**：`data/ann_bench/`（gitignored）中向量缓存需通过 `pool_manifest.json` 的 fingerprint、`n_chunks`/`dim` 与向量文件 SHA256 校验才复用；`--rebuild-pool` 强制重算。

### Agent E2E 评测（`scripts/eval_agent.py`）

- **冻结与诚实原则**：`docs/plans/p1.md` §4 的规则冻结锁在首次运行前单独 commit/push（`f199790`），包含题库 SHA256、18/18 离线 gold 可召回性核对结果和完整指标定义。`eval_agent.py` 的 `summary["metric_definitions"]` 字段内嵌完整 docstring，方便脱离 README 核验口径。
- **执行粒度**：每题新建 `Agent()`，题内多轮共享 `self.history`；`task_success` 与 `trace` 判分只看该题**最后一轮**（`final_trace` / `final_answer`），`avg_tool_calls_per_task` 与 token 统计覆盖该题所有轮次。单题异常记入 `runtime_errors` 并按失败计入，绝不删题。
- **严格判分 vs 轨迹审计**：`baseline_p1_4.json` 中 `pass1_primary_strict` 与 `pass2_token_audit_strict` 是预注册严格规则的原样结果（主指标看 Pass 1）。`post_hoc_trajectory_audit` 是事后非盲诊断（按最后一次成功 `calculator` 返回值比对、人工逐句核验 OOD 是否编造），只用于归因判分器失真，**任何时候不得用审计数字替换预注册严格指标**。
- **token 与成本**：`total_usage` 在每题 `Agent` 实例上读取开始/结束差值再累加（避免跨题实例混用导致计数丢失）。成本按官方 `deepseek-flash` 价格（以 README 所附官方 URL 当时有效价格为准）给出缓存全命中到零命中区间，单价变动后应重新查阅官方页更新，不在代码里硬编码永久单价。
