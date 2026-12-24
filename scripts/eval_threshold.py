# -*- coding: utf-8 -*-
"""阈值单点复核脚本（只评估给定 threshold 的表现，不做网格搜索、不改配置）。

用途：在 dev 上选定 `tau*` 并写回 `config.py` 后，对冻结 `test` 运行一次单点复核。
用法：
    python scripts/eval_threshold.py --split test --threshold 0.52
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.thresholds import collect_max_dense_scores, summarize_at_threshold  # noqa: E402

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"


def evaluate_threshold_at(
    split: str,
    threshold: float,
    index_dir: str | Path | None = None,
    use_rerank: bool | None = None,
    out: str | Path | None = None,
) -> dict:
    if split not in ("test", "dev"):
        raise ValueError("单点复核仅支持 split='test' 或 'dev'")
    questions = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qs = [q for q in questions if q.get("split") == split]
    samples = collect_max_dense_scores(qs, index_dir=index_dir, use_rerank=use_rerank)
    summary = summarize_at_threshold(samples, float(threshold))
    res = {
        "mode": "single_point_frozen_check_only",
        "note": "仅评估给定阈值，不做任何网格搜索或参数选择；硬拒答由 max(dense) < threshold 触发且不调用 LLM。",
        "split": split,
        "use_rerank": config.RERANK_ENABLED if use_rerank is None else bool(use_rerank),
        "retrieval_strategy": config.RETRIEVAL_STRATEGY,
        "sim_threshold": config.SIM_THRESHOLD,
        "summary": summary,
        "hard_refused_in_domain_ids": [
            s["id"]
            for s in samples
            if s.get("type") != "out_of_domain" and threshold > 0 and s["max_dense_raw"] < threshold
        ],
        "hard_refused_ood_ids": [
            s["id"]
            for s in samples
            if s.get("type") == "out_of_domain" and threshold > 0 and s["max_dense_raw"] < threshold
        ],
        "per_question_max_dense": [
            {k: v for k, v in s.items() if k != "max_dense_raw"} for s in samples
        ],
    }
    if out is not None:
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(out_p.name + ".tmp")
        tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对指定 RELEVANCE_THRESHOLD 做单点复核（不选参、不改配置）")
    parser.add_argument("--split", choices=["test", "dev"], default="test", help="复核划分（默认 test）")
    parser.add_argument("--threshold", type=float, required=True, help="要复核的单一阈值，如 dev 选出的 tau*")
    parser.add_argument("--out", default=None, help="结果 JSON 保存路径（可选）")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    res = evaluate_threshold_at(args.split, args.threshold, out=args.out)
    s = res["summary"]
    print(
        f"[{res['split']}] 阈值 {s['threshold']}: "
        f"库内误拒 FRR = {s['in_false_refused_n']}/{s['in_domain_n']} ({s['in_false_refusal_rate_frr']:.4f})，"
        f"OOD 硬拒答 TPR = {s['ood_refused_n']}/{s['ood_n']} ({s['ood_refusal_tpr']:.4f})，"
        f"Youden J = {s['youden_j']:+.4f}"
    )
    if args.out:
        print(f"已保存：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
