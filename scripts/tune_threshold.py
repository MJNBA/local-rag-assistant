# -*- coding: utf-8 -*-
"""只在 dev 上扫描 RELEVANCE_THRESHOLD（严格禁止在 test 调参）。

用法：
    python scripts/tune_threshold.py --split dev
    python scripts/tune_threshold.py --split dev --apply   # 选 tau* 后更新 config.py 与 .env.example 默认值

防泄漏设计：
- 函数层：`tune_threshold(split=...)` 只要 `split != "dev"` 立即抛 `TuningSplitError`（在读题与检索前）；
- CLI 层：`--split` 使用自定义 argparse type 校验，非 `"dev"` 直接 `SystemExit(2)` 退出，不执行任何检索。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.thresholds import (  # noqa: E402
    TuningSplitError,
    default_threshold_grid,
    run_dev_tuning,
)

EVAL_PATH = config.BASE_DIR / "data" / "eval" / "questions.jsonl"


def load_questions() -> list[dict]:
    return [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def tune_threshold(
    split: str = "dev",
    grid: list[float] | None = None,
    out: str | Path | None = None,
    apply: bool = False,
    use_rerank: bool | None = None,
) -> dict:
    """执行 dev 阈值扫描并可选写回默认配置；非 dev 立即抛 TuningSplitError。"""
    if split != "dev":
        raise TuningSplitError(f"tune_threshold 仅允许 split='dev'，收到 {split!r}")
    result = run_dev_tuning(load_questions(), split=split, grid=grid, use_rerank=use_rerank)
    result["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["applied_to_config"] = False

    if apply:
        tau = result["selected"]["threshold"]
        apply_threshold_defaults(tau)
        result["applied_to_config"] = True

    if out is not None:
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(out_p.name + ".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)
    return result


def apply_threshold_defaults(tau: float) -> None:
    """把选定阈值写入 src/config.py 的默认 getenv 参数与 .env.example（精确单次匹配，原子写回）。"""
    tau_str = f"{tau:.2f}".rstrip("0").rstrip(".") if "." in f"{tau:.2f}" else f"{tau:.2f}"
    tau_repr = f"{tau:.2f}"

    cfg_path = Path(config.BASE_DIR) / "src" / "config.py"
    env_example_path = Path(config.BASE_DIR) / ".env.example"

    cfg_text = cfg_path.read_text(encoding="utf-8")
    import re

    new_cfg, n_cfg = re.subn(
        r'os\.getenv\("RELEVANCE_THRESHOLD",\s*"[^"]+"\)',
        f'os.getenv("RELEVANCE_THRESHOLD", "{tau_repr}")',
        cfg_text,
    )
    if n_cfg != 1:
        raise RuntimeError(f"config.py 中 RELEVANCE_THRESHOLD 默认值匹配次数异常：{n_cfg}（期望 1）")

    env_text = env_example_path.read_text(encoding="utf-8")
    new_env, n_env = re.subn(
        r"^RELEVANCE_THRESHOLD=.*$",
        f"RELEVANCE_THRESHOLD={tau_repr}",
        env_text,
        flags=re.MULTILINE,
    )
    if n_env != 1:
        raise RuntimeError(f".env.example 中 RELEVANCE_THRESHOLD 匹配次数异常：{n_env}（期望 1）")

    for target, content in ((cfg_path, new_cfg), (env_example_path, new_env)):
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=target.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(content)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)


def _dev_only_split(value: str) -> str:
    if value != "dev":
        raise argparse.ArgumentTypeError(
            f"阈值调参强制 --split dev，禁止输入 {value!r}（防止 test 集调参泄漏）。"
            "dev 选定阈值后请用 scripts/eval_threshold.py 做 test 单点复核。"
        )
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="仅在 dev 集上扫描 RELEVANCE_THRESHOLD（预注册网格 0.10~0.70）")
    parser.add_argument("--split", type=_dev_only_split, default="dev", help="强制为 dev（其他值直接报错退出）")
    parser.add_argument("--min", dest="t_min", type=float, default=0.10, help="网格下界（默认 0.10）")
    parser.add_argument("--max", dest="t_max", type=float, default=0.70, help="网格上界（默认 0.70）")
    parser.add_argument("--step", type=float, default=0.02, help="网格步长（默认 0.02）")
    parser.add_argument("--out", default="experiments/threshold_dev_curve.json", help="dev 曲线输出 JSON 路径")
    parser.add_argument("--apply", action="store_true", help="把选定 tau* 写入 config.py 与 .env.example 默认值")
    rerank_grp = parser.add_mutually_exclusive_group()
    rerank_grp.add_argument("--rerank", dest="use_rerank", action="store_true", help="扫描时开启 Rerank")
    rerank_grp.add_argument("--no-rerank", dest="use_rerank", action="store_false", help="扫描时关闭 Rerank（默认配置）")
    parser.set_defaults(use_rerank=None)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    grid = default_threshold_grid(args.t_min, args.t_max, args.step)
    try:
        res = tune_threshold(
            split=args.split,
            grid=grid,
            out=args.out,
            apply=args.apply,
            use_rerank=args.use_rerank,
        )
    except TuningSplitError as exc:
        parser.error(str(exc))
        return 2

    print(f"扫描划分：{res['split']}（库内 {res['n_in_domain']} 题，OOD {res['n_ood']} 题）")
    print("配置快照：", json.dumps(res["config_snapshot"], ensure_ascii=False))
    print("\nthreshold | FRR_in (误拒) | TPR_ood (OOD硬拦截) | Youden J")
    print("-" * 64)
    sel_tau = res["selected"]["threshold"]
    for row in res["curve"]:
        mark = " <-- tau*" if abs(row["threshold"] - sel_tau) < 1e-9 else ""
        print(
            f"{row['threshold']:8.2f} | {row['in_false_refused_n']:2d}/{row['in_domain_n']:<2d} "
            f"= {row['in_false_refusal_rate_frr']:.4f} | {row['ood_refused_n']:2d}/{row['ood_n']:<2d} "
            f"= {row['ood_refusal_tpr']:.4f} | {row['youden_j']:+.4f}{mark}"
        )
    print("\n选定结果：", json.dumps(res["selected"], ensure_ascii=False, indent=2))
    print(f"曲线已保存：{args.out}（写回配置：{res['applied_to_config']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
