"""
compare_models.py
=================
2 つの LLM の生成物（条件 none・memory_person）を比べる（手順 1：モデル差し替え）

    偏りの相関   none の時刻別行動者率の差（生成 − 公表）を 1 時間ごとに平均した 20 活動 × 24 時間の値の、
                 モデル間の相関。高ければ、2 つのモデルは同じ向きにずれている（混ぜても打ち消し合わない）
    混ぜる意味   none 100 本＋memory_person 100 本の 200 本を候補にし、コードが 100 人を選び直す。
                 A だけ・B だけ・半分ずつ（条件ごとに A と B から 50 本ずつ、mix_draws 通り）を比べる。
                 選び方は pool_coverage.select_people。目的は床（floor）と、時刻別だけ（sum・day_weight = 0）の 2 つ
    費用         jsonl の seconds と tries から、1 本あたりの所要時間・やり直しの回数・直して採用した割合

    .venv/bin/python src/compare_models.py --groups 5 0 \\
        --a outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42 outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_v2 \\
        --b outputs/llm_memory_trial/llm_qwen3.5-9b_N100_seed42_swap --name-a gemma4-12b --name-b qwen3.5-9b \\
        --tag gemma_vs_qwen

入力

    --a DIR / --b DIR   それぞれのモデルの llm_memory_trial の出力フォルダ（複数可）。条件ごとに、
                        group{d:02d}_{condition}.npz と .jsonl がある最初のフォルダを使う

出力（outputs/model_swap/{tag}/）

    bias.csv   群ごとの偏りの相関と、各モデルの none の時刻別 MAE
    mix.csv    群 × 候補の組 × 繰り返しごとの、選び直した集団の時刻別・日次 MAE（floor）と、
               時刻別だけで選んだときの時刻別 MAE（選び直し・最適な重み）
    cost.csv   モデル × 群 × 条件ごとの 1 本あたりの秒数、やり直しの平均回数、直して採用した割合
    args.json  実行の設定

```mermaid
flowchart LR
    A["--a のフォルダ"] --> FA["find_condition(dirs, d, condition)<br/>pools_a[condition] (100, 96)"]
    B["--b のフォルダ"] --> FB["find_condition(dirs, d, condition)<br/>pools_b[condition] (100, 96)"]
    FA --> BI["bias_correlation(pools_a['none'], pools_b['none'], target)<br/>bias.csv"]
    FB --> BI
    FA --> MX["mix_pools(pools_a, pools_b, n_each, rng)<br/>X_pool (200, 96)"]
    FB --> MX
    MX --> EV["evaluate_pool(X_pool, target, part, ...)<br/>pool_coverage.select_people → mix.csv"]
    FA --> CO["cost_row(jsonl)<br/>cost.csv"]
    FB --> CO
```
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_memory_trial as trial  # noqa: E402
import pool_coverage as pc  # noqa: E402
import rewrite_trial as rw  # noqa: E402
import schedule_metrics as sm  # noqa: E402
import stula_targets as tg  # noqa: E402

OUT_ROOT = tg.REPO_ROOT / "outputs" / "model_swap"
CONDITIONS = ("none", "memory_person")


def find_condition(dirs: list[Path], d: int, condition: str) -> tuple[npt.NDArray[np.int8], Path]:
    """群 d・条件 condition の npz と jsonl がある最初のフォルダから、生成物を読む

    Args:
        dirs: llm_memory_trial の出力フォルダ（先にあるものを優先する）
        d: 群の番号
        condition: 条件の名前

    Returns:
        (X (N, 96), jsonl の場所)
    """
    for out_dir in dirs:
        npz, log = out_dir / f"group{d:02d}_{condition}.npz", out_dir / f"group{d:02d}_{condition}.jsonl"
        if npz.is_file() and log.is_file():
            return np.asarray(np.load(npz)["X"], dtype=np.int8), log
    raise FileNotFoundError(f"群 {d} の {condition} が {[str(p) for p in dirs]} に無い")


def hourly_bias(X: npt.NDArray[np.integer], target: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """時刻別行動者率の差（生成 − 公表）を 1 時間ごとに平均した (20, 24)"""
    return trial.hourly_mean(sm.slot_rates(X)) - trial.hourly_mean(target)


def bias_correlation(X_a: npt.NDArray[np.integer], X_b: npt.NDArray[np.integer],
                     target: npt.NDArray[np.float64]) -> float:
    """2 つの生成物の偏り（hourly_bias）の相関。20 活動 × 24 時間を 1 列に並べて相関係数を取る"""
    return float(np.corrcoef(hourly_bias(X_a, target).ravel(), hourly_bias(X_b, target).ravel())[0, 1])


def mix_pools(pools_a: dict[str, npt.NDArray[np.int8]], pools_b: dict[str, npt.NDArray[np.int8]], n_each: int,
              rng: np.random.Generator) -> npt.NDArray[np.int8]:
    """条件ごとに A と B から n_each 本ずつ重複なしで抜き、候補を作る（条件の内訳と本数をそろえる）

    Args:
        pools_a: 条件 → A の生成物 (N, 96)
        pools_b: 条件 → B の生成物 (N, 96)
        n_each: 条件ごと・モデルごとに抜く本数
        rng: 抜くための乱数

    Returns:
        X (条件の数 × 2 × n_each, 96)
    """
    parts: list[npt.NDArray[np.int8]] = []
    for condition in pools_a:
        for pools in (pools_a, pools_b):
            X = pools[condition]
            parts.append(X[np.sort(rng.choice(len(X), size=n_each, replace=False))])
    return np.concatenate(parts)


def evaluate_pool(X_pool: npt.NDArray[np.int8], target: npt.NDArray[np.float64], part: npt.NDArray[np.float64],
                  n_pick: int, swap_passes: int, eg_iters: int, rng: np.random.Generator) -> dict[str, float]:
    """候補から n_pick 人を選び直し、床の目的と時刻別だけの目的の両方で測る

    Returns:
        {"rate_mae_pt", "part_mae_pt"}：床の目的で選んだ集団の値。
        {"rate_only_selected_pt", "rate_only_weights_pt"}：時刻別だけで選んだ集団と最適な重みの時刻別 MAE
    """
    R, present = pc.person_rates(X_pool)
    goal = pc.make_goal(target, part, "floor", 1.0, n_pick)
    _, idx, _ = pc.select_people(R, present, goal, n_pick, swap_passes, eg_iters, rng)
    rate_mae, day_mae = rw.fit_error(X_pool[idx], target, part)
    goal_rate = pc.make_goal(target, part, "sum", 0.0, n_pick)
    _, idx_r, w_r = pc.select_people(R, present, goal_rate, n_pick, swap_passes, eg_iters, rng)
    return {"rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4),
            "rate_only_selected_pt": round(rw.fit_error(X_pool[idx_r], target, part)[0], 4),
            "rate_only_weights_pt": round(pc.weighted_error(w_r, R, present, target, part)[0], 4)}


def cost_row(log_path: Path) -> dict[str, float]:
    """jsonl から、1 本あたりの秒数・やり直しの平均回数（tries）・直して採用した割合を出す"""
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    return {"n": float(len(records)),
            "seconds_mean": round(float(np.mean([r["seconds"] for r in records])), 2),
            "tries_mean": round(float(np.mean([r["tries"] for r in records])), 3),
            "repaired_share": round(float(np.mean([bool(r["repaired"]) for r in records])), 3)}


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, nargs="+", required=True, help="モデル A の llm_memory_trial の出力フォルダ")
    ap.add_argument("--b", type=Path, nargs="+", required=True, help="モデル B の llm_memory_trial の出力フォルダ")
    ap.add_argument("--name-a", default="A", help="モデル A の呼び名")
    ap.add_argument("--name-b", default="B", help="モデル B の呼び名")
    ap.add_argument("--groups", type=int, nargs="+", default=[5, 0])
    ap.add_argument("--n-pick", type=int, default=100, help="選び直す人数")
    ap.add_argument("--mix-draws", type=int, default=5, help="半分ずつの候補を作る回数")
    ap.add_argument("--swap-passes", type=int, default=3)
    ap.add_argument("--eg-iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True, help="出力フォルダの名前")
    args = ap.parse_args()

    out_dir = OUT_ROOT / args.tag
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} に出力がある。--tag を変えること")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(
        {k: [str(p) for p in v] if isinstance(v, list) and v and isinstance(v[0], Path) else v
         for k, v in vars(args).items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    rates20, part20 = tg.load_rates20(), tg.load_participation20()
    bias_rows: list[dict[str, Any]] = []
    mix_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    for d in args.groups:
        target, part = rates20[d], part20[d]
        pools: dict[str, dict[str, npt.NDArray[np.int8]]] = {args.name_a: {}, args.name_b: {}}
        for name, dirs in ((args.name_a, args.a), (args.name_b, args.b)):
            for condition in CONDITIONS:
                X, log_path = find_condition(dirs, d, condition)
                pools[name][condition] = X
                cost_rows.append({"model": name, "group": d, "condition": condition, "source": str(log_path.parent.name),
                                  **cost_row(log_path)})
        pools_a, pools_b = pools[args.name_a], pools[args.name_b]
        bias_rows.append({"group": d, "bias_corr_none": round(bias_correlation(pools_a["none"], pools_b["none"], target), 3),
                          "bias_corr_memory_person": round(
                              bias_correlation(pools_a["memory_person"], pools_b["memory_person"], target), 3),
                          f"rate_mae_none_{args.name_a}": round(rw.fit_error(pools_a["none"], target, part)[0], 3),
                          f"rate_mae_none_{args.name_b}": round(rw.fit_error(pools_b["none"], target, part)[0], 3)})
        print(f"[compare] 群 {d:02d}  偏りの相関 none {bias_rows[-1]['bias_corr_none']:.3f}"
              f"  memory_person {bias_rows[-1]['bias_corr_memory_person']:.3f}", flush=True)
        n_each = min(len(X) for p in (pools_a, pools_b) for X in p.values()) // 2
        rng = np.random.default_rng([args.seed, d])
        sets: list[tuple[str, int, npt.NDArray[np.int8]]] = [
            (f"{args.name_a}_only", 0, np.concatenate([pools_a[c] for c in CONDITIONS])),
            (f"{args.name_b}_only", 0, np.concatenate([pools_b[c] for c in CONDITIONS])),
        ]
        sets += [("half_half", r, mix_pools(pools_a, pools_b, n_each, rng)) for r in range(args.mix_draws)]
        for name, r, X_pool in sets:
            row = evaluate_pool(X_pool, target, part, args.n_pick, args.swap_passes, args.eg_iters, rng)
            mix_rows.append({"group": d, "pool": name, "repeat": r, "n_candidates": len(X_pool), **row})
            print(f"[compare] 群 {d:02d}  {name:<22} {r}  時刻別 {row['rate_mae_pt']:.3f}  日次 {row['part_mae_pt']:.3f}"
                  f"  時刻別だけ {row['rate_only_selected_pt']:.3f}（重み {row['rate_only_weights_pt']:.3f}）", flush=True)

    pd.DataFrame(bias_rows).to_csv(out_dir / "bias.csv", index=False)
    pd.DataFrame(mix_rows).to_csv(out_dir / "mix.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out_dir / "cost.csv", index=False)
    print(f"[compare] 書き出し: {out_dir}")


if __name__ == "__main__":
    main()
