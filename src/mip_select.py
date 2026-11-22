"""
mip_select.py
=============
候補から n_pick 人を選び直す問題を、混合整数計画（MIP）として HiGHS で厳密に解く（改善案 A5）

pool_coverage.py の選び直し（貪欲法 → 入れ替え）は近似で、最適からどれだけ離れているかが分からない。ここでは同じ候補・
同じ目的（pool_coverage.Goal）を MIP に書き直して解き、次の 2 つを測る。LLM は呼ばない。

    1. 全候補での差      今の手順の目的の値と、MIP の解・下界（dual bound）を並べる。sum の目的では、MIP の下界が
                         「どの 100 人を選んでもこれより下がらない」値になる
    2. 出どころの数の曲線  出どころ（「フォルダ名:条件」）を丸ごと k 個だけ候補にし、floor の目的が 0（両表とも床以下）
                         になるかを MIP で確かめる。MIP で 0 にならなければ、その k 個ではどう選んでも床に届かない。
                         種を変えて回した出力を --llm に並べれば、「床に届くのに LLM を何回回せばよいか」の下限になる

定式化（x_i は候補 i を選ぶかどうか、n = n_pick）

    変数   x_i ∈ {0, 1}（i = 1..M）、e_c ≥ 0（時刻別のセル c = 1..1920）、f_k ≥ 0（活動 k = 1..20）、u ≥ 0、v ≥ 0
    制約   Σ_i x_i = n
           e_c ≥ ±(Σ_i R[i, c] x_i / n − target_c)           … e_c は時刻別の絶対誤差
           f_k ≥ ±(Σ_i present[i, k] x_i / n − part_k)        … f_k は日次の絶対誤差
           u ≥ 100 · mean_c e_c − floor_rate、v ≥ 100 · mean_k f_k − floor_day   … 床を超えた分
    目的   floor：u + day_weight · v
           sum  ：100 · mean_c e_c + day_weight · 100 · mean_k f_k

x_i を 0 ≤ x_i ≤ n の連続変数にすると、pool_coverage.best_weights（指数勾配法）が近似で解く「最適な重み」の厳密解になる
（重み w_i = x_i / n）。

    .venv/bin/python src/mip_select.py --groups 5 0 \\
        --llm outputs/llm_memory_trial/llm_gemma4-12b_N100_seed4{2,3,4,5,6,7}_persona \\
        --llm-conditions memory_person --source-counts 1 2 3 4 5 --tag persona_mp_mip

出力（outputs/mip_select/{tag}/）

    summary.csv                   群 × 選び方 × 目的ごとの時刻別・日次 MAE、目的の値、MIP の下界とギャップ、状態、秒数
    source_curve.csv              出どころの数の曲線（k × 組 × 選び方）。floor の目的の値と、床に届いたか（reached）
    group{d:02d}_mip_{objective}.npz  X (n_pick, 96) int8・source。全候補から MIP で選んだ集団（score_pools.py で読める）
    args.json                     実行の設定

```mermaid
flowchart LR
    D["--llm の npz（--llm-conditions で絞る）"] --> C["pc.collect_candidates(llm_dirs, [], d, conditions)<br/>cand.X (M, 96)・cand.source (M,)"]
    C --> R["pc.person_rates(cand.X)<br/>R (M, 1920)・present (M, 20)"]
    T["tg.load_rates20()[d]・tg.load_participation20()[d]"] --> GO["pc.make_goal(target, part, objective, day_weight, n_pick)<br/>goal"]
    R --> G["pc.greedy_pick → pc.swap_refine<br/>idx_heur (n_pick,)"]
    GO --> G
    R --> B["build_model(R, present, goal, n_pick, integer)<br/>model"]
    GO --> B
    G -->|start| S["solve_model(model, integer, time_limit, start)<br/>sol"]
    B --> S
    S --> O["summary.csv・source_curve.csv<br/>group{d:02d}_mip_{objective}.npz"]
    G --> O
```
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pool_coverage as pc  # noqa: E402
import rewrite_trial as rw  # noqa: E402
import stula_targets as tg  # noqa: E402

OUT_ROOT = tg.REPO_ROOT / "outputs" / "mip_select"
REACHED_TOL = 1e-6          # floor の目的がこれ以下なら「床に届いた」とみなす


class MipModel(NamedTuple):
    """HiGHS に渡す線形計画のデータ。列は x (M) → e (1920) → f (20) → u → v の順、行列は列ごとの疎行列（CSC）

    Attributes:
        cost: (n_col,) 目的の係数
        col_lower: (n_col,) 変数の下限
        col_upper: (n_col,) 変数の上限
        row_lower: (n_row,) 制約の下限
        row_upper: (n_row,) 制約の上限
        starts: (n_col + 1,) 列 j の非ゼロは index[starts[j]:starts[j+1]]
        index: (nnz,) 非ゼロの行番号
        value: (nnz,) 非ゼロの値
        n_x: 候補の数 M（先頭 M 列が x）
    """
    cost: npt.NDArray[np.float64]
    col_lower: npt.NDArray[np.float64]
    col_upper: npt.NDArray[np.float64]
    row_lower: npt.NDArray[np.float64]
    row_upper: npt.NDArray[np.float64]
    starts: npt.NDArray[np.int32]
    index: npt.NDArray[np.int32]
    value: npt.NDArray[np.float64]
    n_x: int


class Solution(NamedTuple):
    """solve_model の結果

    Attributes:
        x: (M,) x の値。integer=True なら 0/1、False なら 0〜n_pick の連続値（重みは x / n_pick）
        status: HiGHS のモデルの状態（例 "Optimal"、"Time limit reached"）
        objective: 解の目的の値（ポイント）。pool_coverage.objective_value で計算し直した値
        bound: 目的の下界（ポイント）。MIP の dual bound。LP では objective と同じ
        gap: (objective − bound) / max(|objective|, 1e-9)。0 なら最適と証明済み
        seconds: 解くのにかかった秒数
    """
    x: npt.NDArray[np.float64]
    status: str
    objective: float
    bound: float
    gap: float
    seconds: float


def _row_layout() -> dict[str, int]:
    """行の先頭の番号。行は Σx → 時刻別（−側）→ 時刻別（＋側）→ 日次（−側）→ 日次（＋側）→ u → v の順"""
    n_cells, n_act = pc.N_CELLS, tg.NUM_ACT20
    layout = {"count": 0, "rate_lo": 1, "rate_hi": 1 + n_cells, "day_lo": 1 + 2 * n_cells,
              "day_hi": 1 + 2 * n_cells + n_act}
    layout["u"] = layout["day_hi"] + n_act
    layout["v"] = layout["u"] + 1
    layout["n_row"] = layout["v"] + 1
    return layout


def build_model(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: pc.Goal, n_pick: int,
                integer: bool) -> MipModel:
    """選び直しの問題を線形計画のデータにする（定式化はモジュールの説明を参照）

    Args:
        R: (M, 1920) pc.person_rates の R
        present: (M, 20) pc.person_rates の present
        goal: 目的（floor か sum）
        n_pick: 選ぶ人数 n
        integer: True なら x_i の上限を 1（0/1 は solve_model で指定する）、False なら上限を n（重み）

    Returns:
        MipModel
    """
    m, n_cells, n_act = len(R), pc.N_CELLS, tg.NUM_ACT20
    lay = _row_layout()
    col_e, col_f = m, m + n_cells
    col_u, col_v = col_f + n_act, col_f + n_act + 1
    n_col = col_v + 1

    # 非ゼロを (行, 列, 値) で集める
    rows: list[npt.NDArray[np.int64]] = []
    cols: list[npt.NDArray[np.int64]] = []
    vals: list[npt.NDArray[np.float64]] = []

    def put(r: npt.ArrayLike, c: npt.ArrayLike, v: npt.ArrayLike) -> None:
        r_arr, c_arr = np.atleast_1d(np.asarray(r, dtype=np.int64)), np.atleast_1d(np.asarray(c, dtype=np.int64))
        r_arr, c_arr = np.broadcast_arrays(r_arr, c_arr)
        rows.append(r_arr.ravel())
        cols.append(c_arr.ravel())
        vals.append(np.broadcast_to(np.asarray(v, dtype=np.float64), r_arr.shape).ravel())

    put(lay["count"], np.arange(m), 1.0)                                  # Σx = n
    i_r, c_r = np.nonzero(R)                                              # 候補 i がセル c をしている
    put(lay["rate_lo"] + c_r, i_r, -1.0 / n_pick)                         # e_c − Σ R x / n ≥ −target_c
    put(lay["rate_hi"] + c_r, i_r, 1.0 / n_pick)                          # e_c + Σ R x / n ≥ target_c
    i_p, k_p = np.nonzero(present)
    put(lay["day_lo"] + k_p, i_p, -1.0 / n_pick)                          # f_k − Σ present x / n ≥ −part_k
    put(lay["day_hi"] + k_p, i_p, 1.0 / n_pick)                           # f_k + Σ present x / n ≥ part_k
    cells, acts = np.arange(n_cells), np.arange(n_act)
    put(lay["rate_lo"] + cells, col_e + cells, 1.0)
    put(lay["rate_hi"] + cells, col_e + cells, 1.0)
    put(lay["day_lo"] + acts, col_f + acts, 1.0)
    put(lay["day_hi"] + acts, col_f + acts, 1.0)
    put(lay["u"], col_e + cells, -100.0 / n_cells)                        # u − 100·mean(e) ≥ −floor_rate
    put(lay["u"], col_u, 1.0)
    put(lay["v"], col_f + acts, -100.0 / n_act)                           # v − 100·mean(f) ≥ −floor_day
    put(lay["v"], col_v, 1.0)

    row, col, val = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    order = np.lexsort((row, col))                                        # 列ごと、列の中は行の順
    row, col, val = row[order], col[order], val[order]
    starts = np.zeros(n_col + 1, dtype=np.int32)
    np.cumsum(np.bincount(col, minlength=n_col), out=starts[1:])

    t_flat = goal.target.reshape(-1)
    row_lower = np.concatenate([[n_pick], -t_flat, t_flat, -goal.part, goal.part, [-goal.floor_rate, -goal.floor_day]])
    row_upper = np.full(lay["n_row"], np.inf)
    row_upper[lay["count"]] = n_pick

    cost = np.zeros(n_col)
    if goal.objective == "floor":
        cost[col_u], cost[col_v] = 1.0, goal.day_weight
    else:
        cost[col_e:col_f] = 100.0 / n_cells
        cost[col_f:col_u] = goal.day_weight * 100.0 / n_act
    col_upper = np.full(n_col, np.inf)
    col_upper[:m] = 1.0 if integer else float(n_pick)
    return MipModel(cost, np.zeros(n_col), col_upper, row_lower.astype(np.float64), row_upper,
                    starts, row.astype(np.int32), val, m)


def column_values(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: pc.Goal, n_pick: int,
                  x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """x を決めたときの全列の値（補助変数は制約を満たす最小の値）。MIP の出発点と、テストの検算に使う

    Args:
        R: (M, 1920) pc.person_rates の R
        present: (M, 20) pc.person_rates の present
        goal: 目的
        n_pick: 選ぶ人数 n
        x: (M,) x の値

    Returns:
        (n_col,) x → e → f → u → v の順の値
    """
    e = np.abs(x @ R / n_pick - goal.target.reshape(-1))
    f = np.abs(x @ present / n_pick - goal.part)
    u = max(float(e.mean() * 100) - goal.floor_rate, 0.0)
    v = max(float(f.mean() * 100) - goal.floor_day, 0.0)
    return np.concatenate([x, e, f, [u, v]]).astype(np.float64)


def indicator(m: int, idx: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
    """選んだ番号 idx を長さ m の 0/1 の x にする"""
    x = np.zeros(m)
    x[idx] = 1.0
    return x


def solve_model(model: MipModel, R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: pc.Goal,
                n_pick: int, integer: bool, time_limit: float, start: npt.NDArray[np.float64] | None = None,
                seed: int = 0) -> Solution:
    """HiGHS で解く。highspy はこの関数の中で読み込む（build_model などは highspy なしで使える）

    Args:
        model: build_model の結果
        R: (M, 1920) 解の目的の値を計算し直すのに使う
        present: (M, 20) 同上
        goal: 目的
        n_pick: 選ぶ人数
        integer: True なら x を整数（0/1）にする
        time_limit: 秒数の上限。届いたら、それまでの最良の解と下界を返す
        start: (M,) 出発点の x（例：貪欲法＋入れ替えの 0/1）。None なら渡さない
        seed: HiGHS の乱数の種

    Returns:
        Solution
    """
    import highspy

    lp = highspy.HighsLp()
    lp.num_col_ = len(model.cost)
    lp.num_row_ = len(model.row_lower)
    lp.col_cost_ = model.cost
    lp.col_lower_ = model.col_lower
    lp.col_upper_ = np.where(np.isinf(model.col_upper), highspy.kHighsInf, model.col_upper)
    lp.row_lower_ = np.where(np.isinf(model.row_lower), -highspy.kHighsInf, model.row_lower)
    lp.row_upper_ = np.where(np.isinf(model.row_upper), highspy.kHighsInf, model.row_upper)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = model.starts
    lp.a_matrix_.index_ = model.index
    lp.a_matrix_.value_ = model.value
    if integer:
        lp.integrality_ = ([highspy.HighsVarType.kInteger] * model.n_x
                           + [highspy.HighsVarType.kContinuous] * (lp.num_col_ - model.n_x))

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("random_seed", int(seed))
    h.passModel(lp)
    if start is not None:
        sol0 = highspy.HighsSolution()
        sol0.col_value = list(column_values(R, present, goal, n_pick, start))
        sol0.value_valid = True
        h.setSolution(sol0)
    t0 = time.time()
    h.run()
    seconds = time.time() - t0

    status = h.modelStatusToString(h.getModelStatus())
    col_value = np.asarray(h.getSolution().col_value, dtype=np.float64)
    if len(col_value) < model.n_x:
        raise RuntimeError(f"HiGHS が解を返さなかった（{status}）")
    x = col_value[:model.n_x]
    if integer:
        x = np.round(x)
        if int(x.sum()) != n_pick:
            raise RuntimeError(f"整数解の人数が {int(x.sum())}（{n_pick} のはず、{status}）")
    w = x / n_pick
    objective = float(pc.objective_value(w @ R, w @ present, goal))
    bound = float(h.getInfo().mip_dual_bound) if integer else objective
    bound = min(bound, objective)
    gap = (objective - bound) / max(abs(objective), 1e-9)
    return Solution(x, status, objective, bound, gap, seconds)


def mip_pick(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: pc.Goal, n_pick: int,
             time_limit: float, start_idx: npt.NDArray[np.intp] | None = None,
             seed: int = 0) -> tuple[npt.NDArray[np.intp], Solution]:
    """MIP で n_pick 人を選ぶ。start_idx を渡すと、それを出発点にする（解は start_idx より悪くならない）

    Returns:
        (選んだ番号 idx (n_pick,), Solution)
    """
    model = build_model(R, present, goal, n_pick, integer=True)
    start = None if start_idx is None else indicator(len(R), start_idx)
    sol = solve_model(model, R, present, goal, n_pick, True, time_limit, start, seed)
    return np.flatnonzero(sol.x > 0.5).astype(np.intp), sol


def lp_weights(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: pc.Goal, n_pick: int,
               time_limit: float) -> tuple[npt.NDArray[np.float64], Solution]:
    """最適な重み w（w ≥ 0、和 1）を LP で厳密に求める。pool_coverage.best_weights の厳密版

    Returns:
        (w (M,), Solution)
    """
    model = build_model(R, present, goal, n_pick, integer=False)
    sol = solve_model(model, R, present, goal, n_pick, False, time_limit)
    return sol.x / n_pick, sol


def heuristic_pick(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: pc.Goal, n_pick: int,
                   swap_passes: int, rng: np.random.Generator) -> npt.NDArray[np.intp]:
    """今の手順（pool_coverage の貪欲法 → 入れ替え）で選ぶ"""
    idx_greedy = pc.greedy_pick(R, present, goal, n_pick, rng)
    return pc.swap_refine(R, present, goal, idx_greedy, swap_passes)


def summary_row(d: int, method: str, goal: pc.Goal, X: npt.NDArray[np.integer], n_candidates: int,
                objective: float, bound: float | None, status: str, seconds: float) -> dict[str, Any]:
    """summary.csv の 1 行"""
    rate_mae, day_mae = rw.fit_error(np.asarray(X), goal.target, goal.part)
    return {"group": d, "method": method, "objective": goal.objective, "day_weight": goal.day_weight,
            "n_candidates": n_candidates, "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4),
            "floor_rate_pt": round(goal.floor_rate, 4), "floor_part_pt": round(goal.floor_day, 4),
            "objective_value": round(objective, 5), "bound": None if bound is None else round(bound, 5),
            "status": status, "seconds": round(seconds, 1)}


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, nargs="+", default=[5, 0], help="選び直す群の番号")
    ap.add_argument("--llm", type=Path, nargs="+", required=True, help="llm_memory_trial の出力フォルダ")
    ap.add_argument("--llm-conditions", nargs="+", default=None,
                    help="--llm から読む条件（例 memory_person）。省くとすべての条件を読む")
    ap.add_argument("--n-pick", type=int, default=100, help="選ぶ人数")
    ap.add_argument("--objectives", nargs="+", choices=pc.OBJECTIVES, default=list(pc.OBJECTIVES),
                    help="全候補で解く目的")
    ap.add_argument("--day-weight", type=float, default=1.0, help="目的の日次の項の重み")
    ap.add_argument("--source-counts", type=int, nargs="*", default=[],
                    help="出どころの数の曲線で使う出どころの数 k（例 1 2 3 4 5）。floor の目的で測る。省くと測らない")
    ap.add_argument("--repeats", type=int, default=5, help="k ごとに測る組の数の上限")
    ap.add_argument("--swap-passes", type=int, default=3, help="今の手順の入れ替えの周の上限")
    ap.add_argument("--time-limit", type=float, default=120.0, help="MIP 1 回あたりの秒数の上限")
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
    summary: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    for d in args.groups:
        cand = pc.collect_candidates(args.llm, [], d, args.llm_conditions)
        R, present = pc.person_rates(cand.X)
        m = len(cand.X)
        source_arr = np.array(cand.source)
        print(f"[mip] 群 {d:02d}  候補 {m} 本", flush=True)

        # 1. 全候補：今の手順・MIP・LP の重み を目的ごとに並べる
        for objective in args.objectives:
            goal = pc.make_goal(rates20[d], part20[d], objective, args.day_weight, args.n_pick)
            rng = np.random.default_rng([args.seed, d, 1])
            t0 = time.time()
            idx_heur = heuristic_pick(R, present, goal, args.n_pick, args.swap_passes, rng)
            sec_heur = time.time() - t0
            w_heur = indicator(m, idx_heur) / args.n_pick
            obj_heur = float(pc.objective_value(w_heur @ R, w_heur @ present, goal))
            summary.append(summary_row(d, "greedy_swap", goal, cand.X[idx_heur], m, obj_heur, None, "-", sec_heur))
            idx_mip, sol = mip_pick(R, present, goal, args.n_pick, args.time_limit, idx_heur, args.seed)
            summary.append(summary_row(d, "mip", goal, cand.X[idx_mip], m, sol.objective, sol.bound, sol.status,
                                       sol.seconds))
            np.savez_compressed(out_dir / f"group{d:02d}_mip_{objective}.npz", X=cand.X[idx_mip],
                                source=source_arr[idx_mip])
            w_lp, sol_lp = lp_weights(R, present, goal, args.n_pick, args.time_limit)
            rate_lp, day_lp = pc.weighted_error(w_lp, R, present, goal.target, goal.part)
            summary.append({"group": d, "method": "lp_weights", "objective": objective, "day_weight": goal.day_weight,
                            "n_candidates": m, "rate_mae_pt": round(rate_lp, 4), "part_mae_pt": round(day_lp, 4),
                            "floor_rate_pt": round(goal.floor_rate, 4), "floor_part_pt": round(goal.floor_day, 4),
                            "objective_value": round(sol_lp.objective, 5), "bound": round(sol_lp.bound, 5),
                            "status": sol_lp.status, "seconds": round(sol_lp.seconds, 1)})
            for row in summary[-3:]:
                print(f"[mip] 群 {d:02d}  {objective:<5} {row['method']:<11} 目的 {row['objective_value']:.4f}"
                      f"（下界 {row['bound']}）  時刻別 {row['rate_mae_pt']:.3f}・日次 {row['part_mae_pt']:.3f}"
                      f"  {row['status']}  {row['seconds']} 秒", flush=True)

        # 2. 出どころの数の曲線（floor）：k 個の出どころだけで床に届くか
        if args.source_counts:
            goal = pc.make_goal(rates20[d], part20[d], "floor", args.day_weight, args.n_pick)
            names = list(dict.fromkeys(cand.source))
            combo_rng = np.random.default_rng([args.seed, d, 2])
            for k in args.source_counts:
                if k < 1 or k > len(names):
                    continue
                combos = pc.source_combos(len(names), k, args.repeats, combo_rng)
                for r, combo in enumerate(combos):
                    used = [names[i] for i in combo]
                    sub = np.flatnonzero(np.isin(source_arr, used))
                    if len(sub) < args.n_pick:
                        continue
                    R_s, P_s = R[sub], present[sub]
                    rng = np.random.default_rng([args.seed, d, k, r])
                    idx_heur = heuristic_pick(R_s, P_s, goal, args.n_pick, args.swap_passes, rng)
                    idx_mip, sol = mip_pick(R_s, P_s, goal, args.n_pick, args.time_limit, idx_heur, args.seed)
                    for method, idx, obj, bound, status, sec in (
                            ("greedy_swap", idx_heur, None, None, "-", 0.0),
                            ("mip", idx_mip, sol.objective, sol.bound, sol.status, sol.seconds)):
                        w = indicator(len(sub), idx) / args.n_pick
                        if obj is None:
                            obj = float(pc.objective_value(w @ R_s, w @ P_s, goal))
                        rate_mae, day_mae = pc.weighted_error(w, R_s, P_s, goal.target, goal.part)
                        curve.append({"group": d, "n_sources": k, "repeat": r, "n_candidates": len(sub),
                                      "sources": "|".join(used), "method": method,
                                      "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4),
                                      "objective_value": round(obj, 5),
                                      "bound": None if bound is None else round(bound, 5),
                                      "reached": obj <= REACHED_TOL, "status": status, "seconds": round(sec, 1)})
                rows_k = [c for c in curve if c["group"] == d and c["n_sources"] == k]
                for method in ("greedy_swap", "mip"):
                    sel = [c for c in rows_k if c["method"] == method]
                    print(f"[mip] 群 {d:02d}  出どころ {k} 個  {method:<11} 床に届いた組 "
                          f"{sum(c['reached'] for c in sel)}/{len(sel)}  時刻別 "
                          f"{np.mean([c['rate_mae_pt'] for c in sel]):.3f}・日次 "
                          f"{np.mean([c['part_mae_pt'] for c in sel]):.3f}（平均）", flush=True)

    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    if curve:
        pd.DataFrame(curve).to_csv(out_dir / "source_curve.csv", index=False)
    print(f"[mip] 書き出し: {out_dir}")


if __name__ == "__main__":
    main()
