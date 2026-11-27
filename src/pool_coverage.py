"""
pool_coverage.py
================
LLM が書いた 1 日と書き直しの提案をすべて候補にし、コードが候補から n_pick 人を選び直す

書き直し（rewrite_trial）は 1 人ずつ直す手順で、時刻別 MAE 1.34 / 1.68 pt（群 5 / 群 0）で止まった。候補から選び直すと
集計表にどこまで合うかを、LLM を呼ばずに測る。選んだ集団は、「LLM が書き、コードが候補から選ぶ」手法の集団として
npz に書き出す。

目的（--objective）

    floor（既定）  max(0, 時刻別 MAE − 床) ＋ day_weight × max(0, 日次 MAE − 床)。床は n_pick 人の標本誤差
                  （schedule_metrics.floor_mae_pt）。床を合格の線とし、床より下へは合わせにいかない（2026-11-19 決定）
    sum            時刻別 MAE ＋ day_weight × 日次 MAE。day_weight = 1 は書き直しの採否と同じ和

選び方

    貪欲法       重複なしで 1 人ずつ、目的が最も下がる候補を足して n_pick 人にする。目的が 0（両表とも床以下）になる
                 候補が複数あるときは、乱数で 1 人選ぶ（候補の並び順で決まらないようにするため）
    入れ替え     選んだ人の 1 人ずつを、目的が最も下がる「まだ選んでいない候補」と入れ替える。目的が下がるときだけ
                 入れ替えるので、floor では目的が 0 になった時点で止まる。最大 swap_passes 周
    最適な重み   候補に重み w（w ≥ 0、和 1）を付けた集計で目的を最小にする w を、指数勾配法で探す。
                 sum では選び直しで届く下限の目安になる。floor では床に届くかの確認にとどまる
    本数の曲線   候補から無作為に sizes 本を抜き、同じ選び方を repeats 回ずつ測る
    出どころの数の曲線（--source-counts）
                 出どころ（「フォルダ名:条件」）を丸ごと k 個選んで候補にし、同じ選び方を測る。種を変えて回した
                 出力を --llm に並べ、--llm-conditions で条件を 1 つに絞れば、「k 回回して選び直すと、どこまで合うか」
                 になる。無作為に 1 本ずつ抜く本数の曲線と違い、1 回ぶんの候補（同じ人物像の一覧から書いた日）を
                 まとめて足すので、実際の手順と同じ単位で測れる。--source-prefix を付けると、組を無作為に選ばず、
                 --llm の前から k 個の 1 通りだけを測る（振り返りの試行のように、回が前の回に依存して入れ替えられないとき）

時刻別だけで選ぶ集団（selected_rate_only）は、--objective によらず sum・day_weight = 0 で選ぶ。候補の型で時刻別が
どこまで下がるかを見る診断用である。

    .venv/bin/python src/pool_coverage.py --groups 5 0 \\
        --llm outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42 outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_v2 \\
        --rewrite outputs/rewrite_trial/rewrite_gemma4-12b_from_llm_gemma4-12b_N100_seed42_v2_memory_person_shrink200 \\
        --tag gemma_floor

    # 種を変えて回した人物像つきの memory_person だけを候補にし、回の数ごとの曲線も出す
    .venv/bin/python src/pool_coverage.py --groups 5 0 \\
        --llm outputs/llm_memory_trial/llm_gemma4-12b_N100_seed4{2,3,4,5,6,7}_persona \\
        --llm-conditions memory_person --sizes --source-counts 1 2 3 4 5 --tag persona_mp_floor

    # 振り返りの 6 回（1 回目は種 42 の人物像の回）。曲線は「1 回目から k 回目まで」の 1 通り
    R=outputs/llm_memory_trial/llm_gemma4-12b_N100_seed4
    .venv/bin/python src/pool_coverage.py --groups 5 0 --llm ${R}2_persona ${R}{3,4,5,6,7}_reflexion \\
        --llm-conditions memory_person --sizes 200 300 400 500 --source-counts 1 2 3 4 5 --source-prefix \\
        --tag reflexion_floor

入力

    --llm DIR            llm_memory_trial の出力フォルダ。group{d:02d}_{condition}.npz（X (N, 96)）を候補にする
    --llm-conditions C   --llm から読む条件（例 memory_person）。省くとすべての条件を読む
    --rewrite DIR        rewrite_trial の出力フォルダ。group{d:02d}_rewrite.jsonl の提案を、採ったかどうかを問わず
                         候補にする。最後の集団（group{d:02d}_rewrite.npz）は候補に足さず、比べる相手として同じ表に載せる

出力（outputs/pool_coverage/{tag}/）

    group{d:02d}_selected.npz            X (n_pick, 96) int8。--objective で選んだ集団（貪欲法＋入れ替え）
    group{d:02d}_selected_rate_only.npz  時刻別 MAE だけで選んだ集団（sum・day_weight = 0）
    summary.csv                          群 × 選び方ごとの時刻別・日次 MAE と床。rewrite の最後の集団も載せる
    curve.csv                            本数の曲線（本数 × 繰り返し × 選び方）
    source_curve.csv                     出どころの数の曲線（k × 組 × 選び方）。--source-counts を付けたときだけ
    residual.csv                         選んだ集団に残った差の上位（活動 × 1 時間）
    sources.csv                          候補の出どころごとの本数・選ばれた人数・最適な重みの合計
    args.json                            実行の設定（--objective が無い出力は、この引数を足す前の sum で選んだもの）

npz は score_pools.py の --llm にフォルダを渡せばそのまま読める（条件名は selected・selected_rate_only）。

```mermaid
flowchart LR
    D["--llm の npz（--llm-conditions で絞る）<br/>--rewrite の jsonl"] --> C["collect_candidates(llm_dirs, rewrite_dirs, d, conditions)<br/>cand.X (M, 96)・cand.source (M,)"]
    C --> R["person_rates(cand.X)<br/>R (M, 1920)・present (M, 20)"]
    T["tg.load_rates20()[d]・tg.load_participation20()[d]<br/>target (20, 96)・part (20,)"] --> GO["make_goal(target, part, objective, day_weight, n_pick)<br/>goal"]
    GO --> G
    R --> G["greedy_pick(R, present, goal, n_pick, rng)<br/>idx_greedy (n_pick,)"]
    G --> SW["swap_refine(R, present, goal, idx_greedy, swap_passes)<br/>idx (n_pick,)"]
    SW --> W["best_weights(R, present, goal, start_weights(M, idx), eg_iters)<br/>w (M,)"]
    SW --> NPZ["group{d:02d}_selected.npz<br/>→ score_pools.py"]
    SW --> O["summary.csv・residual.csv・sources.csv"]
    W --> O
    R --> S["size_curve(R, present, goal, ...)<br/>curve.csv"]
    C --> SC["source_curve(cand.source, R, present, goal, ..., prefix)<br/>source_curve.csv"]
    R --> SC
```
"""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_memory_trial as trial  # noqa: E402
import rewrite_trial as rw  # noqa: E402
import schedule_metrics as sm  # noqa: E402
import stula_targets as tg  # noqa: E402

OUT_ROOT = tg.REPO_ROOT / "outputs" / "pool_coverage"
N_CELLS = tg.NUM_ACT20 * tg.NUM_SLOTS          # 20 活動 × 96 スロット = 1920
OBJECTIVES = ("floor", "sum")


class Candidates(NamedTuple):
    """1 群ぶんの候補

    Attributes:
        X: (M, 96) 候補の 1 日。20 分類・04:00 起点
        source: 長さ M。出どころの名前（「フォルダ名:条件」。書き直しの提案は「フォルダ名:proposal」）
    """
    X: npt.NDArray[np.int8]
    source: list[str]


class Goal(NamedTuple):
    """選び直しの目的

    Attributes:
        target: (20, 96) 時刻別行動者率の公表値
        part: (20,) 日次行動者率の公表値
        objective: "floor"（床を超えた分だけ数える）か "sum"（MAE の和）
        day_weight: 日次の項の重み
        floor_rate: 時刻別 MAE の床（ポイント）。floor のときだけ使う
        floor_day: 日次 MAE の床（ポイント）。floor のときだけ使う
    """
    target: npt.NDArray[np.float64]
    part: npt.NDArray[np.float64]
    objective: str
    day_weight: float
    floor_rate: float
    floor_day: float


def make_goal(target: npt.NDArray[np.float64], part: npt.NDArray[np.float64], objective: str, day_weight: float,
              n_pick: int) -> Goal:
    """目的を作る。床は n_pick 人を集計表どおりの分布から引いたときの MAE の期待値（floor_mae_pt）

    Args:
        target: (20, 96) 時刻別行動者率の公表値
        part: (20,) 日次行動者率の公表値
        objective: OBJECTIVES のどれか
        day_weight: 日次の項の重み
        n_pick: 選ぶ人数（床の計算に使う）

    Returns:
        Goal
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective は {OBJECTIVES} のどれか（{objective}）")
    return Goal(target, part, objective, day_weight, sm.floor_mae_pt(target, n_pick), sm.floor_mae_pt(part, n_pick))


def read_llm_rows(out_dir: Path, d: int,
                  conditions: list[str] | None = None) -> list[tuple[str, npt.NDArray[np.int8]]]:
    """llm_memory_trial の出力フォルダから、群 d の npz を読む

    Args:
        out_dir: llm_memory_trial の出力フォルダ
        d: 群の番号
        conditions: 読む条件の名前（例 ["memory_person"]）。None ならすべての条件を読む

    Returns:
        [(出どころの名前「フォルダ名:条件」, X (N, 96)), ...]
    """
    prefix = f"group{d:02d}_"
    rows: list[tuple[str, npt.NDArray[np.int8]]] = []
    for path in sorted(out_dir.glob(f"{prefix}*.npz")):
        condition = path.stem[len(prefix):]
        if conditions is None or condition in conditions:
            rows.append((f"{out_dir.name}:{condition}", np.asarray(np.load(path)["X"], dtype=np.int8)))
    return rows


def read_rewrite_proposals(out_dir: Path, d: int) -> npt.NDArray[np.int8]:
    """rewrite_trial の jsonl から、群 d の書き直しの提案を、採ったかどうかを問わずすべて 96 スロットに戻す

    書き直しでは、やり直しの最後の回だけ repair=True で直して採用した。repair=True は形式が正しい応答を
    変えないので、すべての提案を repair=True で戻せば、書き直しのときと同じ 1 日になる。

    Args:
        out_dir: rewrite_trial の出力フォルダ
        d: 群の番号

    Returns:
        X (試した回数, 96)
    """
    path = out_dir / f"group{d:02d}_rewrite.jsonl"
    rows: list[npt.NDArray[np.int8]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        row, _ = trial.segments_to_slots(json.loads(record["content"]).get("segments"), repair=True)
        if row is None:
            raise ValueError(f"{path} の t={record['t']} の提案を 96 スロットに戻せない")
        rows.append(row)
    return np.stack(rows) if rows else np.empty((0, tg.NUM_SLOTS), dtype=np.int8)


def collect_candidates(llm_dirs: list[Path], rewrite_dirs: list[Path], d: int,
                       conditions: list[str] | None = None) -> Candidates:
    """群 d の候補を、llm_memory_trial の npz と書き直しの提案から集める

    Args:
        llm_dirs: llm_memory_trial の出力フォルダ
        rewrite_dirs: rewrite_trial の出力フォルダ
        d: 群の番号
        conditions: llm_dirs から読む条件の名前。None ならすべての条件を読む（書き直しの提案には効かない）

    Returns:
        Candidates（X と出どころ）
    """
    parts: list[npt.NDArray[np.int8]] = []
    source: list[str] = []
    for out_dir in llm_dirs:
        for name, X in read_llm_rows(out_dir, d, conditions):
            parts.append(X)
            source += [name] * len(X)
    for out_dir in rewrite_dirs:
        X = read_rewrite_proposals(out_dir, d)
        parts.append(X)
        source += [f"{out_dir.name}:proposal"] * len(X)
    if not parts or sum(len(X) for X in parts) == 0:
        raise ValueError(f"群 {d} の候補が 1 本も無い")
    return Candidates(np.concatenate(parts).astype(np.int8), source)


def person_rates(X: npt.NDArray[np.integer]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """1 人ずつの時刻別の行動 R と、その日にした活動 present

    Args:
        X: (M, 96) 候補の 1 日

    Returns:
        R (M, 1920)：活動 k をスロット s にしていれば R[i, k·96 + s] = 1。集団の時刻別行動者率は R の平均
        present (M, 20)：活動 k を 1 スロット以上していれば 1。集団の日次行動者率は present の平均
    """
    onehot = np.asarray(X)[:, None, :] == np.arange(tg.NUM_ACT20)[None, :, None]    # (M, 20, 96)
    return onehot.reshape(len(onehot), N_CELLS).astype(np.float64), onehot.any(axis=2).astype(np.float64)


def objective_value(rate: npt.NDArray[np.float64], day: npt.NDArray[np.float64], goal: Goal) -> npt.NDArray[np.float64]:
    """目的の値（ポイント）。floor は床を超えた分だけ、sum は MAE をそのまま足す

    Args:
        rate: (..., 1920) 集団の時刻別行動者率を 1 列に並べたもの。先頭の軸は候補ごとの値としてまとめて計算する
        day: (..., 20) 集団の日次行動者率
        goal: 目的

    Returns:
        (...) 目的の値
    """
    rate_mae = np.abs(rate - goal.target.reshape(-1)).mean(axis=-1) * 100
    day_mae = np.abs(day - goal.part).mean(axis=-1) * 100
    if goal.objective == "floor":
        rate_mae = np.maximum(rate_mae - goal.floor_rate, 0.0)
        day_mae = np.maximum(day_mae - goal.floor_day, 0.0)
    return np.asarray(rate_mae + goal.day_weight * day_mae, dtype=np.float64)


def weighted_error(w: npt.NDArray[np.float64], R: npt.NDArray[np.float64], present: npt.NDArray[np.float64],
                   target: npt.NDArray[np.float64], part: npt.NDArray[np.float64]) -> tuple[float, float]:
    """重み w を付けた候補の集計と集計表との差 (時刻別 MAE, 日次 MAE)。どちらもポイント

    w が n 人に 1/n ずつなら、その n 人の rewrite_trial.fit_error と同じ値になる（テスト n）。
    """
    rate_mae = float(np.abs(w @ R - target.reshape(-1)).mean() * 100)
    day_mae = float(np.abs(w @ present - part).mean() * 100)
    return rate_mae, day_mae


def pick_min(loss: npt.NDArray[np.float64], rng: np.random.Generator) -> int:
    """loss が最小の番号。最小が 0 の番号が複数あるときは、その中から rng で 1 つ選ぶ

    floor の目的で両表とも床以下になると、多くの候補で目的が 0 になる。argmin のままだと候補の並び順
    （出どころの順）で選ばれてしまうので、乱数で選ぶ。sum の目的では 0 にならないので、乱数は引かない。
    """
    i = int(np.argmin(loss))
    if loss[i] == 0.0:
        zeros = np.flatnonzero(loss == 0.0)
        if len(zeros) > 1:
            i = int(rng.choice(zeros))
    return i


def greedy_pick(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: Goal, n_pick: int,
                rng: np.random.Generator) -> npt.NDArray[np.intp]:
    """重複なしで 1 人ずつ、目的が最も下がる候補を足して n_pick 人を選ぶ

    Args:
        R: (M, 1920) person_rates の R
        present: (M, 20) person_rates の present
        goal: 目的
        n_pick: 選ぶ人数
        rng: 目的が 0 の候補が複数あるときに 1 人選ぶ乱数（pick_min）

    Returns:
        idx (n_pick,) 選んだ候補の番号（選んだ順）
    """
    if n_pick > len(R):
        raise ValueError(f"候補 {len(R)} 本から {n_pick} 人は選べない")
    rate_sum, day_sum = np.zeros(N_CELLS), np.zeros(tg.NUM_ACT20)
    taken = np.zeros(len(R), dtype=bool)
    idx: list[int] = []
    for k in range(1, n_pick + 1):
        loss = objective_value((rate_sum + R) / k, (day_sum + present) / k, goal)
        loss[taken] = np.inf
        i = pick_min(loss, rng)
        idx.append(i)
        taken[i] = True
        rate_sum += R[i]
        day_sum += present[i]
    return np.array(idx, dtype=np.intp)


def swap_refine(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: Goal, idx: npt.NDArray[np.intp],
                passes: int) -> npt.NDArray[np.intp]:
    """選んだ人の 1 人ずつを、目的が最も下がる「まだ選んでいない候補」と入れ替える

    1 周で選んだ全員を 1 回ずつ見る。目的が下がるときだけ入れ替えるので、目的は増えない。floor の目的では、
    目的が 0（両表とも床以下）になったら入れ替えが起きなくなる。1 周で 1 回も入れ替わらなかったか、
    passes 周に達したら止める。

    Args:
        R: (M, 1920) person_rates の R
        present: (M, 20) person_rates の present
        goal: 目的
        idx: (n,) 出発点の選び方（貪欲法の結果）
        passes: 周の上限

    Returns:
        idx (n,) 入れ替えた後の選び方
    """
    idx = np.array(idx, dtype=np.intp, copy=True)
    n = len(idx)
    taken = np.zeros(len(R), dtype=bool)
    taken[idx] = True
    rate_sum, day_sum = R[idx].sum(axis=0), present[idx].sum(axis=0)
    current = float(objective_value(rate_sum / n, day_sum / n, goal))
    for _ in range(passes):
        swapped = False
        for pos in range(n):
            if current == 0.0:
                break
            i = int(idx[pos])
            base_rate, base_day = rate_sum - R[i], day_sum - present[i]
            loss = objective_value((base_rate + R) / n, (base_day + present) / n, goal)
            loss[taken] = np.inf
            j = int(np.argmin(loss))
            if loss[j] < current - 1e-9:
                idx[pos] = j
                taken[i], taken[j] = False, True
                rate_sum, day_sum = base_rate + R[j], base_day + present[j]
                current = float(loss[j])
                swapped = True
        if not swapped:
            break
    return idx


def start_weights(m: int, idx: npt.NDArray[np.intp], share: float = 0.9) -> npt.NDArray[np.float64]:
    """指数勾配法の出発点。選んだ人に重みの share を等しく配り、残りを全候補に等しく配る

    乗算で更新する指数勾配法は 0 の重みを動かせないので、全候補に少しずつ重みを残す。
    """
    w = np.full(m, (1.0 - share) / m)
    w[idx] += share / len(idx)
    return w


def best_weights(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: Goal, w0: npt.NDArray[np.float64],
                 iters: int, step: float = 0.5) -> npt.NDArray[np.float64]:
    """候補の重み w（w ≥ 0、和 1）で目的を最小にするものを、指数勾配法で探す

    目的は w について区分的に線形なので、劣勾配 g を使い w_i ← w_i · exp(−η_t · g_i / max|g|) と更新し、
    和を 1 に戻す。η_t = step / √(t + 1)。floor の目的では、床以下になった表の項の勾配を 0 にする。
    途中で目的が最も小さかった w を返す。

    Args:
        R: (M, 1920) person_rates の R
        present: (M, 20) person_rates の present
        goal: 目的
        w0: (M,) 出発点。0 を含まないこと（start_weights）
        iters: 更新の回数
        step: 歩幅の初期値

    Returns:
        w (M,)
    """
    t_flat = goal.target.reshape(-1)
    w = np.asarray(w0, dtype=np.float64) / float(np.sum(w0))
    rate, day = w @ R, w @ present
    best_w, best = w.copy(), float(objective_value(rate, day, goal))
    for it in range(iters):
        g_rate = (R @ np.sign(rate - t_flat)) / N_CELLS
        g_day = (present @ np.sign(day - goal.part)) / tg.NUM_ACT20
        if goal.objective == "floor":
            if float(np.abs(rate - t_flat).mean() * 100) <= goal.floor_rate:
                g_rate = np.zeros(len(R))
            if float(np.abs(day - goal.part).mean() * 100) <= goal.floor_day:
                g_day = np.zeros(len(R))
        g = g_rate + goal.day_weight * g_day
        scale = float(np.abs(g).max())
        if scale == 0.0:
            break
        w = w * np.exp(-step / np.sqrt(it + 1) * g / scale)
        w /= w.sum()
        rate, day = w @ R, w @ present
        loss = float(objective_value(rate, day, goal))
        if loss < best:
            best, best_w = loss, w.copy()
    return best_w


def select_people(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: Goal, n_pick: int,
                  swap_passes: int, eg_iters: int,
                  rng: np.random.Generator) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """貪欲法 → 入れ替え → 最適な重み を順に行う

    最適な重みは、入れ替えた n 人に等しく重みを付けた点も比べ、目的の小さい方を返す（その点も重みの 1 つなので）。

    Args:
        R: (M, 1920) person_rates の R
        present: (M, 20) person_rates の present
        goal: 目的
        n_pick: 選ぶ人数
        swap_passes: 入れ替えの周の上限
        eg_iters: 指数勾配法の更新の回数
        rng: 貪欲法で目的が 0 の候補が複数あるときに 1 人選ぶ乱数

    Returns:
        (貪欲法の idx (n_pick,), 入れ替え後の idx (n_pick,), 最適な重み w (M,))
    """
    idx_greedy = greedy_pick(R, present, goal, n_pick, rng)
    idx = swap_refine(R, present, goal, idx_greedy, swap_passes)
    w = best_weights(R, present, goal, start_weights(len(R), idx), eg_iters)
    w_pick = np.zeros(len(R))
    w_pick[idx] = 1.0 / len(idx)
    if objective_value(w_pick @ R, w_pick @ present, goal) < objective_value(w @ R, w @ present, goal):
        w = w_pick
    return idx_greedy, idx, w


def result_row(d: int, method: str, label: str, rate_mae: float, day_mae: float, n_people: float,
               floor_rate: float, floor_day: float, n_candidates: int, seconds: float) -> dict[str, Any]:
    """summary.csv の 1 行"""
    return {"group": d, "method": method, "label": label, "n_candidates": n_candidates,
            "n_people": round(n_people, 1), "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4),
            "sum_pt": round(rate_mae + day_mae, 4), "floor_rate_pt": round(floor_rate, 4),
            "floor_part_pt": round(floor_day, 4), "rate_over_floor": round(rate_mae / floor_rate, 3),
            "part_over_floor": round(day_mae / floor_day, 3), "seconds": round(seconds, 1)}


def size_curve(R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: Goal, n_pick: int,
               sizes: list[int], repeats: int, swap_passes: int, eg_iters: int,
               rng: np.random.Generator) -> list[dict[str, Any]]:
    """候補から無作為に size 本を抜いて選び直したときの誤差を、本数ごとに repeats 回ずつ測る

    Returns:
        [{"size", "repeat", "method", "rate_mae_pt", "part_mae_pt"}, ...]。method は selected（貪欲法＋入れ替え）と weights
    """
    rows: list[dict[str, Any]] = []
    for size in sizes:
        if size >= len(R) or size < n_pick:
            continue
        for r in range(repeats):
            sub = np.sort(rng.choice(len(R), size=size, replace=False))
            _, idx, w = select_people(R[sub], present[sub], goal, n_pick, swap_passes, eg_iters, rng)
            w_pick = np.zeros(size)
            w_pick[idx] = 1.0 / n_pick
            for method, weights in (("selected", w_pick), ("weights", w)):
                rate_mae, day_mae = weighted_error(weights, R[sub], present[sub], goal.target, goal.part)
                rows.append({"size": float(size), "repeat": float(r), "method": method,
                             "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4)})
    return rows


def source_combos(n_sources: int, k: int, repeats: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """n_sources 個の出どころから k 個を選ぶ組。組が repeats 通り以下ならすべて、多ければ重複なしで repeats 通り

    Returns:
        [(出どころの番号, ...), ...]。各組の番号は小さい順
    """
    if math.comb(n_sources, k) <= repeats:
        return list(itertools.combinations(range(n_sources), k))
    combos: list[tuple[int, ...]] = []
    while len(combos) < repeats:
        combo = tuple(sorted(int(i) for i in rng.choice(n_sources, size=k, replace=False)))
        if combo not in combos:
            combos.append(combo)
    return combos


def source_curve(source: list[str], R: npt.NDArray[np.float64], present: npt.NDArray[np.float64], goal: Goal,
                 n_pick: int, counts: list[int], repeats: int, swap_passes: int, eg_iters: int,
                 rng: np.random.Generator, prefix: bool = False) -> list[dict[str, Any]]:
    """出どころを丸ごと k 個だけ候補にして選び直したときの誤差を、k ごとに測る

    種を変えて回した出力を 1 つずつの出どころにすれば、「k 回回して選び直すと、どこまで合うか」になる。
    k 個の組は source_combos で決める（prefix なら、出どころの並びの前から k 個の 1 通りだけ）。
    全部の出どころを使う k は測らない（main が全候補から選んだ値を足す）。候補が n_pick 本に満たない組も測らない。

    Args:
        source: 長さ M。候補ごとの出どころの名前（Candidates.source）
        R: (M, 1920) person_rates の R
        present: (M, 20) person_rates の present
        goal: 目的
        n_pick: 選ぶ人数
        counts: 使う出どころの数 k の並び
        repeats: k ごとに測る組の数の上限
        swap_passes: 入れ替えの周の上限
        eg_iters: 指数勾配法の更新の回数
        rng: 組を選ぶ乱数と、select_people に渡す乱数
        prefix: True なら、出どころの並び（初めて現れた順＝--llm の順）の前から k 個の 1 通りだけを測る。
            回が前の回に依存して組を入れ替えられないとき（reflexion_trial）に使い、比べる手順にも同じく当てる

    Returns:
        [{"n_sources", "repeat", "n_candidates", "sources", "method", "rate_mae_pt", "part_mae_pt"}, ...]。
        sources は使った出どころの名前を「|」でつないだもの。method は selected（貪欲法＋入れ替え）と weights
    """
    names = list(dict.fromkeys(source))
    source_arr = np.array(source)
    rows: list[dict[str, Any]] = []
    for k in counts:
        if k < 1 or k >= len(names):
            continue
        combos = [tuple(range(k))] if prefix else source_combos(len(names), k, repeats, rng)
        for r, combo in enumerate(combos):
            used = [names[i] for i in combo]
            sub = np.flatnonzero(np.isin(source_arr, used))
            if len(sub) < n_pick:
                continue
            _, idx, w = select_people(R[sub], present[sub], goal, n_pick, swap_passes, eg_iters, rng)
            w_pick = np.zeros(len(sub))
            w_pick[idx] = 1.0 / n_pick
            for method, weights in (("selected", w_pick), ("weights", w)):
                rate_mae, day_mae = weighted_error(weights, R[sub], present[sub], goal.target, goal.part)
                rows.append({"n_sources": k, "repeat": r, "n_candidates": len(sub), "sources": "|".join(used),
                             "method": method, "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4)})
    return rows


def residual_cells(X: npt.NDArray[np.integer], target: npt.NDArray[np.float64], top: int,
                   X_pool: npt.NDArray[np.integer] | None = None) -> list[dict[str, Any]]:
    """選んだ集団の時刻別行動者率に残った差を 1 時間ごとに平均し、差の大きい順に top 個並べる

    Args:
        X: (n, 96) 選んだ集団
        target: (20, 96) 集計表の時刻別行動者率
        top: 並べる数
        X_pool: (M, 96) 選ぶ前の候補全体。渡すと、同じマスの候補全体の割合（pool_pct）も並べる。
            候補全体でも足りない差は、選び方では埋まらない（候補に無い型）と見分けられる（reflexion_trial）

    Returns:
        [{"rank", "activity", "hour", "survey_pct", "selected_pct", "gap_pt"}, ...]。X_pool を渡したときは "pool_pct" も
    """
    survey = trial.hourly_mean(target)
    selected = trial.hourly_mean(sm.slot_rates(X))
    pool = trial.hourly_mean(sm.slot_rates(X_pool)) if X_pool is not None else None
    gap = selected - survey
    rows: list[dict[str, Any]] = []
    for rank, flat in enumerate(np.argsort(-np.abs(gap), axis=None, kind="stable")[:top]):
        k, h = divmod(int(flat), 24)
        row: dict[str, Any] = {"rank": rank + 1, "activity": trial.ACTIVITY_NAMES[k], "hour": trial.hour_label(h),
               "survey_pct": round(float(survey[k, h]) * 100, 1),
               "selected_pct": round(float(selected[k, h]) * 100, 1), "gap_pt": round(float(gap[k, h]) * 100, 1)}
        if pool is not None:
            row["pool_pct"] = round(float(pool[k, h]) * 100, 1)
        rows.append(row)
    return rows


def contained(X_ref: npt.NDArray[np.integer], X_pool: npt.NDArray[np.integer]) -> int:
    """X_ref の各行のうち、X_pool に同じ 1 日がある行の数"""
    pool = {np.asarray(row, dtype=np.int8).tobytes() for row in X_pool}
    return sum(np.asarray(row, dtype=np.int8).tobytes() in pool for row in X_ref)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, nargs="+", default=[5, 0], help="選び直す群の番号")
    ap.add_argument("--llm", type=Path, nargs="*", default=[], help="llm_memory_trial の出力フォルダ")
    ap.add_argument("--llm-conditions", nargs="+", default=None,
                    help="--llm から読む条件（例 memory_person）。省くとすべての条件を読む")
    ap.add_argument("--rewrite", type=Path, nargs="*", default=[], help="rewrite_trial の出力フォルダ")
    ap.add_argument("--n-pick", type=int, default=100, help="選ぶ人数")
    ap.add_argument("--objective", choices=OBJECTIVES, default="floor",
                    help="floor: 床を超えた分だけ数える（既定）。sum: 時刻別 MAE と日次 MAE の和")
    ap.add_argument("--day-weight", type=float, default=1.0, help="目的の日次の項の重み")
    ap.add_argument("--sizes", type=int, nargs="*", default=[200, 400, 600], help="本数の曲線で抜く候補の本数")
    ap.add_argument("--repeats", type=int, default=5,
                    help="本数ごとに無作為に抜く回数。出どころの数の曲線では、k ごとに測る組の数の上限")
    ap.add_argument("--source-counts", type=int, nargs="*", default=[],
                    help="出どころの数の曲線で使う出どころの数 k（例 1 2 3 4 5）。省くと測らない")
    ap.add_argument("--source-prefix", action="store_true",
                    help="出どころの数の曲線で、組を無作為に選ばず、--llm の前から k 個の 1 通りだけを測る")
    ap.add_argument("--swap-passes", type=int, default=3, help="入れ替えの周の上限")
    ap.add_argument("--eg-iters", type=int, default=3000, help="指数勾配法の更新の回数")
    ap.add_argument("--residual-top", type=int, default=15, help="residual.csv に並べる差の数")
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
    by_source: list[dict[str, Any]] = []
    residual: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for d in args.groups:
        target, part = rates20[d], part20[d]
        goal = make_goal(target, part, args.objective, args.day_weight, args.n_pick)
        goal_rate_only = make_goal(target, part, "sum", 0.0, args.n_pick)
        cand = collect_candidates(args.llm, args.rewrite, d, args.llm_conditions)
        R, present = person_rates(cand.X)
        m = len(cand.X)
        floor_rate, floor_day = goal.floor_rate, goal.floor_day
        n_unique = len(np.unique(cand.X, axis=0))
        print(f"[pool] 群 {d:02d}  候補 {m} 本（異なる 1 日 {n_unique} 本）  床 時刻別 {floor_rate:.3f}・日次 {floor_day:.3f}",
              flush=True)

        def add(method: str, label: str, rate_mae: float, day_mae: float, n_people: float, sec: float) -> None:
            summary.append(result_row(d, method, label, rate_mae, day_mae, n_people, floor_rate, floor_day, m, sec))
            print(f"[pool] 群 {d:02d}  {method:<24} 時刻別 {rate_mae:.3f}（床の {rate_mae / floor_rate:.2f} 倍）"
                  f"  日次 {day_mae:.3f}（床の {day_mae / floor_day:.2f} 倍）  人数 {n_people:.1f}  {label}", flush=True)

        # 比べる相手：書き直しの最後の集団（候補には足さない）
        for rw_dir in args.rewrite:
            path = rw_dir / f"group{d:02d}_rewrite.npz"
            if path.is_file():
                X_ref = np.load(path)["X"]
                rate_mae, day_mae = rw.fit_error(X_ref, target, part)
                add("rewrite_final", f"{rw_dir.name}（候補に含まれる人 {contained(X_ref, cand.X)}/{len(X_ref)}）",
                    rate_mae, day_mae, len(X_ref), 0.0)

        picks: dict[str, npt.NDArray[np.intp]] = {}
        weights: dict[str, npt.NDArray[np.float64]] = {}
        pick_rng = np.random.default_rng([args.seed, d, 1])
        for name, g in (("selected", goal), ("selected_rate_only", goal_rate_only)):
            t0 = time.time()
            idx_greedy, idx, w = select_people(R, present, g, args.n_pick, args.swap_passes, args.eg_iters, pick_rng)
            sec = time.time() - t0
            suffix = "" if name == "selected" else "_rate_only"
            label = f"objective={g.objective}・day_weight={g.day_weight}"
            add(f"greedy{suffix}", label, *rw.fit_error(cand.X[idx_greedy], target, part), args.n_pick, sec)
            add(f"greedy_swap{suffix}", label, *rw.fit_error(cand.X[idx], target, part), args.n_pick, sec)
            add(f"weights{suffix}", f"{label}（人数は 1/Σw²）", *weighted_error(w, R, present, target, part),
                1.0 / float(np.sum(w ** 2)), sec)
            picks[name], weights[name] = idx, w
            np.savez_compressed(out_dir / f"group{d:02d}_{name}.npz", X=cand.X[idx],
                                source=np.array(cand.source)[idx])

        for row in residual_cells(cand.X[picks["selected"]], target, args.residual_top):
            residual.append({"group": d, **row})
        source_arr = np.array(cand.source)
        for name in dict.fromkeys(cand.source):
            mask = source_arr == name
            sources.append({"group": d, "source": name, "n_candidates": int(mask.sum()),
                            "n_selected": int(mask[picks["selected"]].sum()),
                            "n_selected_rate_only": int(mask[picks["selected_rate_only"]].sum()),
                            "weight_share": round(float(weights["selected"][mask].sum()), 4)})

        t0 = time.time()
        curve_rng = np.random.default_rng([args.seed, d])
        for row in size_curve(R, present, goal, args.n_pick, args.sizes, args.repeats, args.swap_passes,
                              args.eg_iters, curve_rng):
            curve.append({"group": d, **row})
        w_pick = np.zeros(m)
        w_pick[picks["selected"]] = 1.0 / args.n_pick
        for method, w in (("selected", w_pick), ("weights", weights["selected"])):
            rate_mae, day_mae = weighted_error(w, R, present, target, part)
            curve.append({"group": d, "size": float(m), "repeat": 0.0, "method": method,
                          "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4)})
        print(f"[pool] 群 {d:02d}  本数の曲線 {time.time() - t0:.0f} 秒", flush=True)

        if args.source_counts:
            t0 = time.time()
            source_rng = np.random.default_rng([args.seed, d, 2])
            rows_d = source_curve(cand.source, R, present, goal, args.n_pick, args.source_counts, args.repeats,
                                  args.swap_passes, args.eg_iters, source_rng, args.source_prefix)
            n_sources = len(dict.fromkeys(cand.source))
            for method, w in (("selected", w_pick), ("weights", weights["selected"])):
                rate_mae, day_mae = weighted_error(w, R, present, target, part)
                rows_d.append({"n_sources": n_sources, "repeat": 0, "n_candidates": m, "sources": "all",
                               "method": method, "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4)})
            by_source += [{"group": d, **row} for row in rows_d]
            for k in sorted({row["n_sources"] for row in rows_d}):
                sel = [row for row in rows_d if row["n_sources"] == k and row["method"] == "selected"]
                print(f"[pool] 群 {d:02d}  出どころ {k} 個（{len(sel)} 組の平均）  時刻別 "
                      f"{np.mean([row['rate_mae_pt'] for row in sel]):.3f}  日次 "
                      f"{np.mean([row['part_mae_pt'] for row in sel]):.3f}", flush=True)
            print(f"[pool] 群 {d:02d}  出どころの数の曲線 {time.time() - t0:.0f} 秒", flush=True)

    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(curve).to_csv(out_dir / "curve.csv", index=False)
    if by_source:
        pd.DataFrame(by_source).to_csv(out_dir / "source_curve.csv", index=False)
    pd.DataFrame(residual).to_csv(out_dir / "residual.csv", index=False)
    pd.DataFrame(sources).to_csv(out_dir / "sources.csv", index=False)
    print(f"[pool] 書き出し: {out_dir}")


if __name__ == "__main__":
    main()
