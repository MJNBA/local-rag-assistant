# -*- coding: utf-8 -*-
"""两层阈值扫描与单点复核的核心逻辑（纯函数便于单测）。

预注册纪律（docs/plans/p1.md §3）：
- 阈值选择与网格扫描只允许在 `dev` 上进行；`tune_threshold` 遇到非 dev 划分直接抛 `TuningSplitError`。
- 离线扫描与 `rag.retrieve` 严格单调一致的数学依据：
  `rag.retrieve` 先调用 `store.search` 得到 Top-K `hits`，再判定 `th > 0 and max(h["dense"]) < th` 时返回 `[]`。
  因此只需在不做拒答截断的前提下对每个问题调用一次 `store.search`（与阈值 0 取候选等价），
  记录 `m = max(h["dense"])`，任意阈值 `tau` 的硬拒答判定 `tau > 0 and m < tau` 与真实 `retrieve` 逐题完全一致。
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from . import config, rag

TUNING_ALLOWED_SPLIT = "dev"


class TuningSplitError(ValueError):
    """在调参接口中请求非 dev 划分时抛出（防止测试集调参泄漏）。"""


def default_threshold_grid(start: float = 0.10, stop: float = 0.70, step: float = 0.02) -> list[float]:
    """生成闭区间阈值网格（默认 0.10 到 0.70 步长 0.02，共 31 个点）。"""
    if step <= 0:
        raise ValueError("step 必须大于 0")
    n = int(round((stop - start) / step))
    return [round(start + i * step, 6) for i in range(n + 1)]


def collect_max_dense_scores(
    questions: list[dict],
    index_dir: Path | str | None = None,
    k: int | None = None,
    use_rerank: bool | None = None,
    sim_threshold: float | None = None,
) -> list[dict]:
    """在不做 RELEVANCE_THRESHOLD 截断的情况下检索一次，记录每题最终 Top-K 的 max(dense)。"""
    index_dir = Path(index_dir) if index_dir else config.INDEX_DIR
    store = rag._load_store_cached(index_dir)
    top_k = k or config.TOP_K
    out: list[dict] = []
    for q in questions:
        hits = store.search(
            q["question"],
            k=top_k,
            use_rerank=use_rerank,
            sim_threshold=sim_threshold,
        )
        m = max((float(h["dense"]) for h in hits), default=0.0)
        out.append(
            {
                "id": q["id"],
                "type": q.get("type", "in_domain"),
                "split": q.get("split"),
                "question": q["question"],
                "max_dense": round(m, 6),
                "max_dense_raw": m,
                "n_hits": len(hits),
            }
        )
    return out


def is_hard_refused(max_dense: float, threshold: float) -> bool:
    """与 `rag.retrieve` 完全相同的硬拒答谓词：`threshold > 0 and max_dense < threshold`。"""
    return threshold > 0 and max_dense < threshold


def summarize_at_threshold(samples: list[dict], threshold: float) -> dict:
    in_items = [s for s in samples if s.get("type") != "out_of_domain"]
    ood_items = [s for s in samples if s.get("type") == "out_of_domain"]
    in_n = len(in_items)
    ood_n = len(ood_items)
    in_false_ref = sum(1 for s in in_items if is_hard_refused(s["max_dense_raw"], threshold))
    ood_true_ref = sum(1 for s in ood_items if is_hard_refused(s["max_dense_raw"], threshold))

    frr_in = (in_false_ref / in_n) if in_n else 0.0
    tpr_ood = (ood_true_ref / ood_n) if ood_n else 0.0
    return {
        "threshold": round(float(threshold), 6),
        "in_domain_n": in_n,
        "in_false_refused_n": in_false_ref,
        "in_false_refusal_rate_frr": round(frr_in, 6),
        "ood_n": ood_n,
        "ood_refused_n": ood_true_ref,
        "ood_refusal_tpr": round(tpr_ood, 6),
        "youden_j": round(tpr_ood - frr_in, 6),
        "frr_in": frr_in,
        "tpr_ood": tpr_ood,
        "youden_j_exact": tpr_ood - frr_in,
    }


def evaluate_curve(samples: list[dict], grid: list[float]) -> list[dict]:
    """在候选阈值网格上离线计算 FRR_in、TPR_ood 与 Youden J。"""
    if not any(s.get("type") != "out_of_domain" for s in samples):
        raise ValueError("样本中没有库内题，无法计算误拒率 FRR_in")
    if not any(s.get("type") == "out_of_domain" for s in samples):
        raise ValueError("样本中没有 OOD 题，无法计算 OOD 拒答召回率 TPR_ood")
    curve = []
    for tau in grid:
        row = summarize_at_threshold(samples, float(tau))
        row.pop("youden_j_exact", None)
        curve.append(row)
    return curve


def _selection_key(row: dict):
    """排序键（越小越优）：先最大化精确 Youden J，再最小化 FRR_in，再取更小阈值。"""
    j_frac = Fraction(row["ood_refused_n"], row["ood_n"]) - Fraction(
        row["in_false_refused_n"], row["in_domain_n"]
    )
    frr_frac = Fraction(row["in_false_refused_n"], row["in_domain_n"])
    return (-j_frac, frr_frac, float(row["threshold"]))


def select_best_threshold(curve: list[dict]) -> dict:
    """按预注册规则选 tau*：最大 Youden J -> 同分取更低 FRR_in -> 再并列取更小阈值。"""
    if not curve:
        raise ValueError("阈值曲线为空")
    best_key = min(_selection_key(r) for r in curve)
    best_j = -best_key[0]
    n_tied_max_j = sum(1 for r in curve if (-_selection_key(r)[0]) == best_j)
    n_tied_max_j_and_frr = sum(
        1 for r in curve if (-_selection_key(r)[0], _selection_key(r)[1]) == (best_j, best_key[1])
    )
    best_row = dict(min(curve, key=_selection_key))
    best_row.pop("frr_in", None)
    best_row.pop("tpr_ood", None)
    return {
        "threshold": best_row["threshold"],
        "metrics": best_row,
        "selection_rule": "最大化 Youden J = TPR_ood - FRR_in（Fraction 精确分数比较）；J 同分取更低 FRR_in；再并列取更小阈值",
        "n_grid_points_tied_at_max_j": n_tied_max_j,
        "n_grid_points_tied_at_max_j_and_min_frr": n_tied_max_j_and_frr,
    }


def run_dev_tuning(
    questions: list[dict],
    split: str = "dev",
    grid: list[float] | None = None,
    index_dir: Path | str | None = None,
    use_rerank: bool | None = None,
) -> dict:
    """执行 dev 阈值扫描。代码层强制 split == 'dev'，否则抛 TuningSplitError。"""
    if split != TUNING_ALLOWED_SPLIT:
        raise TuningSplitError(
            f"禁止在非 dev 划分上调参（请求 split={split!r}）。阈值调参只允许使用 --split dev，"
            "冻结 test 只能在 dev 选定阈值后通过 scripts/eval_threshold.py 做单点复核。"
        )
    dev_qs = [q for q in questions if q.get("split") == "dev"]
    if not dev_qs:
        raise ValueError("未加载到 split == 'dev' 的题目")

    grid = grid if grid is not None else default_threshold_grid()
    samples = collect_max_dense_scores(
        dev_qs, index_dir=index_dir, use_rerank=use_rerank, sim_threshold=config.SIM_THRESHOLD
    )
    # 注意：collect_max_dense_scores 内部保留了原始浮点 max_dense_raw 用于精确比较
    curve = evaluate_curve(samples, grid)
    selected = select_best_threshold(curve)
    use_rerank_effective = config.RERANK_ENABLED if use_rerank is None else bool(use_rerank)
    return {
        "split": "dev",
        "tuning_allowed_split": TUNING_ALLOWED_SPLIT,
        "n_questions": len(dev_qs),
        "n_in_domain": sum(1 for q in dev_qs if q.get("type") != "out_of_domain"),
        "n_ood": sum(1 for q in dev_qs if q.get("type") == "out_of_domain"),
        "config_snapshot": {
            "retrieval_strategy": config.RETRIEVAL_STRATEGY,
            "use_rerank": use_rerank_effective,
            "mmr_enabled": config.MMR_ENABLED,
            "mmr_lambda": config.MMR_LAMBDA,
            "top_k": config.TOP_K,
            "candidate_pool": config.CANDIDATE_POOL,
            "sim_threshold": config.SIM_THRESHOLD,
            "old_relevance_threshold": config.RELEVANCE_THRESHOLD,
            "embedding_model": config.EMBEDDING_LOCAL_MODEL,
        },
        "grid": {
            "start": grid[0],
            "stop": grid[-1],
            "n_points": len(grid),
            "thresholds": grid,
        },
        "selected": selected,
        "curve": curve,
        "per_question_max_dense": [
            {k: v for k, v in s.items() if k != "max_dense_raw"} for s in samples
        ],
    }
