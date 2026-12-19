# 实验记录

本目录用于归档不同配置下的评测结果，方便做 A/B 对比。

命名约定：
- `retrieval_<策略>_<时间戳>.json`：检索评测（由 `scripts/eval_retrieval.py` 生成）
- `rag_<模式>_<时间戳>.json`：生成评测（由 `scripts/eval_rag.py` 生成）

每个 JSON 包含：
- `hit@k` / `recall@k` / `mrr` / `latency_p50_ms` / `latency_p95_ms`（检索指标与延迟）
- `keyword_coverage` / `refusal_rate` / `llm_judge_relevance` / `llm_judge_faithfulness`（生成指标，LLM-as-Judge 需配置 Key）
- `details`：逐题明细

建议对比维度：
- 检索策略：`dense` vs `hybrid`
- MMR：开启 / 关闭
- 相似度阈值：不同 `SIM_THRESHOLD`
- 拒答阈值：不同 `RELEVANCE_THRESHOLD`
- Top-K：不同 `TOP_K`
