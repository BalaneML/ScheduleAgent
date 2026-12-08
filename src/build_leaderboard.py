"""
build_leaderboard.py
====================
これまでの手法の結果を 1 つの表（leaderboard.csv）に集め、比べる組ごとに非劣（パレート最適）かを付ける

採否は今までどおり 1 本の決まり（選んだ集団の時刻別 MAE が、全群で今の基準より小さいか）で決める。
この表は、採らなかった手法のうち別の指標で勝っているものを残し、後から比べ直せるようにするためのもの。

    .venv/bin/python src/build_leaderboard.py

入力（手で書く 2 つは、git で管理する leaderboard/ に置く）

    leaderboard/methods.csv     1 行 = 1 手法。labels 列（; 区切り）で採点 CSV の label とつなぐ
    leaderboard/metrics.csv     1 行 = 1 指標。向き（direction）、非劣の判定に使うか（pareto）、横長の表に載せるか（wide）
    outputs/score_pools/scores_*.csv                     score_pools.py の採点（1 行 = 生成物 × 群 × 分類）
    outputs/pool_coverage/{tag}/args.json・summary.csv   選んだ集団（label が {tag}:selected）の候補の回・候補の本数・床
    outputs/llm_memory_trial/{dir}/group{d:02d}_{condition}.jsonl   1 本あたりの秒数

出力（outputs/leaderboard/）

    leaderboard.csv        1 行 = 手法 × 群 × 分類（resolution）。metrics.csv の指標、非劣の印、手法の説明
    leaderboard_wide.csv   20 分類だけ、1 行 = 手法。metrics.csv で wide = yes の指標を「指標@g群」の列に並べる

評価する集団（population）

    selected     label が {tag}:selected。候補（600 本など）から選んだ 100 人
    single_run   LLM の 1 回（100 人）。書き直しの後の 100 人も含む
    baseline     SA・DGM の生成物

1 回ずつの値（n_runs・run_*）は、selected では候補になった LLM の回（出力フォルダ × 条件）を、single_run では
その回自身を集計する。書き直しの提案（pool_coverage の --rewrite）は 1 回ずつの採点が無いので数えない。

非劣の判定

    比べる組（compare_set = 分類・群・評価する集団・候補の本数）の中で、role が「手法」の行どうしを比べる。
    pareto = yes の指標すべてで負けず、1 つ以上で勝つ行が別にあれば、その行は劣る（non_dominated = False）。
    負かした行の method_id は dominated_by に書く。pareto の指標に空欄がある行は判定しない（空欄のまま）。

```mermaid
flowchart LR
    M["methods.csv<br/>methods = load_methods()"] --> L["build_long(methods, scores, pool_dir, llm_dir)"]
    S["scores_*.csv<br/>scores = load_scores()"] --> L
    P["pool_coverage/{tag}/<br/>read_selection()・floor_part_by_group()"] --> L
    J["llm_memory_trial/*.jsonl<br/>seconds_per_diary()"] --> L
    K["metrics.csv<br/>metrics = load_metrics()"] --> N
    L -->|"long"| N["mark_non_dominated(long, metrics)<br/>oriented() → pareto_front()"]
    N -->|"long"| O1["leaderboard.csv"]
    N -->|"long"| W["build_wide(long, metrics, method_order)"]
    W --> O2["leaderboard_wide.csv"]
```
"""
import argparse
import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NAME = "leaderboard.csv"
WIDE_NAME = "leaderboard_wide.csv"

ACT20 = "act20"
ROLE_METHOD = "手法"
ROLES = ("手法", "比較手法")
DECISIONS = ("基準", "採用", "不採用", "出発点", "比較手法")
DIRECTIONS = ("min", "max", "abs_min", "none")
POPULATION_ORDER = ("selected", "single_run", "baseline")
SCORE_KEY = ["label", "group", "resolution"]
TOL = 1e-9          # 同じ値どうしを引き分けにするための許容差

ID_COLUMNS = ["method_id", "name_ja", "role", "decision", "group", "resolution", "population", "n_candidates",
              "compare_set", "select_objective", "llm", "seeds", "n_people"]
MARK_COLUMNS = ["non_dominated", "dominated_by"]
TAIL_COLUMNS = ["parent", "change", "cli", "date", "decision_reason", "label", "source_csv", "setup", "report"]


class Selection(NamedTuple):
    """選んだ集団 1 つの作り方（outputs/pool_coverage/{tag}/ から読む）

    Attributes:
        tag: pool_coverage の出力フォルダ名（label の「:」の前）
        sources: 候補の回。(llm_memory_trial の出力フォルダ名, 条件の一覧)。条件が None ならフォルダの全条件
        objective: 選ぶ目的の説明（例 "floor"、"sum・日次の重み 0.05"）
        n_candidates: 群 → 候補の本数
    """
    tag: str
    sources: list[tuple[str, list[str] | None]]
    objective: str
    n_candidates: dict[int, int]


def load_methods(path: Path) -> pd.DataFrame:
    """手で書く手法の一覧を読み、書き間違いを確かめる

    Args:
        path: leaderboard/methods.csv

    Returns:
        1 行 = 1 手法の表（すべて文字列。空欄は ""）

    Raises:
        ValueError: method_id の重複、知らない parent・role・decision、labels の空欄があるとき
    """
    methods = pd.read_csv(path, dtype=str, keep_default_na=False)
    ids = list(methods["method_id"])
    problems = [f"method_id が重複: {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for m in methods.to_dict("records"):
        if m["parent"] and m["parent"] not in ids:
            problems.append(f"{m['method_id']}: parent {m['parent']} が一覧に無い")
        if m["role"] not in ROLES:
            problems.append(f"{m['method_id']}: role は {ROLES} のどれか（{m['role']}）")
        if m["decision"] not in DECISIONS:
            problems.append(f"{m['method_id']}: decision は {DECISIONS} のどれか（{m['decision']}）")
        if not m["labels"]:
            problems.append(f"{m['method_id']}: labels が空欄")
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems))
    return methods


def load_metrics(path: Path) -> pd.DataFrame:
    """手で書く指標の辞書を読み、書き間違いを確かめる

    Args:
        path: leaderboard/metrics.csv

    Returns:
        1 行 = 1 指標の表（すべて文字列）

    Raises:
        ValueError: 知らない direction、yes / no 以外の pareto・wide、向きの無い指標を pareto に使うとき
    """
    metrics = pd.read_csv(path, dtype=str, keep_default_na=False)
    problems: list[str] = []
    for m in metrics.to_dict("records"):
        if m["direction"] not in DIRECTIONS:
            problems.append(f"{m['column']}: direction は {DIRECTIONS} のどれか（{m['direction']}）")
        if m["pareto"] not in ("yes", "no") or m["wide"] not in ("yes", "no"):
            problems.append(f"{m['column']}: pareto・wide は yes か no")
        if m["pareto"] == "yes" and m["direction"] == "none":
            problems.append(f"{m['column']}: 向きの無い指標は非劣の判定に使えない")
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems))
    return metrics


def load_scores(score_dir: Path) -> pd.DataFrame:
    """採点 CSV をすべて読み、同じ生成物 × 群 × 分類の行を 1 つにする

    同じ行が複数のファイルにあるとき、値が一致することを確かめ、最初に書かれた（更新の古い）ファイルの行を残す。
    後の採点 CSV は比べる相手として同じ生成物を採点し直したもので、報告書が出どころに挙げるのは最初のファイルである。

    Args:
        score_dir: outputs/score_pools

    Returns:
        score_pools.py の列に source_csv（行を取ったファイル名）を足した表

    Raises:
        ValueError: 同じ行の値がファイルによって違うとき
    """
    frames: list[pd.DataFrame] = []
    for path in sorted(score_dir.glob("scores_*.csv")):
        frame = pd.read_csv(path)
        frame["source_csv"] = path.name
        frame["mtime"] = path.stat().st_mtime
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"{score_dir} に scores_*.csv が無い")
    scores = pd.concat(frames, ignore_index=True)
    numeric = [c for c in scores.select_dtypes("number").columns if c not in ("group", "mtime")]
    spread = scores.groupby(SCORE_KEY)[numeric].agg(lambda s: s.max() - s.min()).fillna(0.0)
    differ = spread[(spread > TOL).any(axis=1)]
    if not differ.empty:
        raise ValueError(f"同じ行の値がファイルによって違う:\n{differ.head(10)}")
    scores = scores.sort_values("mtime", kind="stable").drop_duplicates(SCORE_KEY, keep="first")
    return scores.drop(columns="mtime").reset_index(drop=True)


def read_selection(pool_dir: Path, tag: str) -> Selection:
    """選んだ集団の作り方を outputs/pool_coverage/{tag}/ の args.json と summary.csv から読む

    Args:
        pool_dir: outputs/pool_coverage
        tag: 出力フォルダ名

    Returns:
        Selection
    """
    args = json.loads((pool_dir / tag / "args.json").read_text())
    conditions = args.get("llm_conditions")
    sources = [(Path(p).name, conditions) for p in args.get("llm", [])]
    objective = args.get("objective") or "sum"        # --objective を足す前の出力は sum で選んだもの
    day_weight = float(args.get("day_weight", 1.0))
    if day_weight != 1.0:
        objective = f"{objective}・日次の重み {day_weight:g}"
    summary = pd.read_csv(pool_dir / tag / "summary.csv")
    rows = summary[summary["method"] == "greedy_swap"]
    n_candidates = {int(g): int(n) for g, n in zip(rows["group"], rows["n_candidates"])}
    return Selection(tag, sources, objective, n_candidates)


def floor_part_by_group(pool_dir: Path) -> dict[int, float]:
    """群 → 100 人の行動者率 MAE の床。選び直しの summary.csv の floor_part_pt から写す

    Args:
        pool_dir: outputs/pool_coverage

    Returns:
        群の番号 → 床（pt）

    Raises:
        ValueError: 同じ群の床がフォルダによって違うとき
    """
    floors: dict[int, float] = {}
    for path in sorted(pool_dir.glob("*/summary.csv")):
        args_path = path.parent / "args.json"
        if not args_path.is_file() or json.loads(args_path.read_text()).get("n_pick") != 100:
            continue
        summary = pd.read_csv(path)
        if "floor_part_pt" not in summary.columns:
            continue
        for g, value in zip(summary["group"], summary["floor_part_pt"]):
            d, value = int(g), float(value)
            if d in floors and abs(floors[d] - value) > 1e-3:
                raise ValueError(f"群 {d} の行動者率の床が違う: {floors[d]} と {value}（{path}）")
            floors[d] = value
    return floors


def source_rows(scores: pd.DataFrame, selection: Selection, d: int, resolution: str) -> pd.DataFrame:
    """選んだ集団の候補になった LLM の回の採点の行（群 d・分類 resolution）を返す"""
    rows = scores[(scores["group"] == d) & (scores["resolution"] == resolution)]
    keep = pd.Series(False, index=rows.index)
    for dir_name, conditions in selection.sources:
        if conditions is None:
            keep |= rows["label"].str.startswith(f"{dir_name}:")
        else:
            keep |= rows["label"].isin([f"{dir_name}:{c}" for c in conditions])
    return rows[keep]


def run_stats(rows: pd.DataFrame) -> dict[str, float]:
    """1 回ずつの採点の行から、回の数と平均・不偏標準偏差を求める

    Args:
        rows: 1 行 = 1 回（100 人）の採点

    Returns:
        n_runs、run_rate_mae_mean・sd、run_part_mae_mean・sd、run_violations_mean。回が無ければ n_runs 0 で他は NaN
    """
    def mean(col: str) -> float:
        values = rows[col].dropna() if col in rows.columns else pd.Series(dtype=float)
        return float(values.mean()) if len(values) else float("nan")

    def sd(col: str) -> float:
        values = rows[col].dropna() if col in rows.columns else pd.Series(dtype=float)
        return float(values.std(ddof=1)) if len(values) >= 2 else float("nan")

    return {"n_runs": float(len(rows)), "run_rate_mae_mean": mean("rate_mae_pt"), "run_rate_mae_sd": sd("rate_mae_pt"),
            "run_part_mae_mean": mean("part_mae_pt"), "run_part_mae_sd": sd("part_mae_pt"),
            "run_violations_mean": mean("violations_mean")}


def seconds_per_diary(labels: list[str], d: int, llm_dir: Path) -> float:
    """回の jsonl の seconds（1 人ぶんの応答にかかった秒数）の全件平均

    Args:
        labels: 「出力フォルダ名:条件」の一覧
        d: 群の番号
        llm_dir: outputs/llm_memory_trial

    Returns:
        秒数の平均。jsonl が 1 つも無ければ NaN（書き直しの回など）
    """
    seconds: list[float] = []
    for label in labels:
        dir_name, condition = label.split(":", 1)
        path = llm_dir / dir_name / f"group{d:02d}_{condition}.jsonl"
        if path.is_file():
            with path.open() as f:
                seconds += [float(json.loads(line)["seconds"]) for line in f if line.strip()]
    return float(np.mean(seconds)) if seconds else float("nan")


def llm_of(dir_names: list[str]) -> str:
    """出力フォルダ名から LLM の名前を拾う（例 "gemma4-12b"、混ぜた候補は "gemma4-12b + qwen3.5-9b"）"""
    found: set[str] = set()
    for name in dir_names:
        match = re.match(r"^llm_(.+?)_N\d+", name) or re.match(r"^rewrite_(.+?)_from_", name)
        if match:
            found.add(match.group(1))
    return " + ".join(sorted(found))


def seeds_of(names: list[str]) -> str:
    """名前に含まれる種を小さい順に空白区切りで返す（例 "42 43 44"）"""
    return " ".join(str(s) for s in sorted({int(s) for n in names for s in re.findall(r"seed(\d+)", n)}))


def build_long(methods: pd.DataFrame, scores: pd.DataFrame, pool_dir: Path, llm_dir: Path) -> pd.DataFrame:
    """手法の一覧と採点をつなぎ、1 行 = 手法 × 群 × 分類 の表を作る（非劣の印はまだ付けない）

    Args:
        methods: load_methods の表
        scores: load_scores の表
        pool_dir: outputs/pool_coverage
        llm_dir: outputs/llm_memory_trial

    Returns:
        ID_COLUMNS・採点の列・build で求める列（rate_over_floor など）・TAIL_COLUMNS を持つ表
    """
    floor_part = floor_part_by_group(pool_dir)
    records: list[dict[str, Any]] = []
    for method in methods.to_dict("records"):
        for label in [s.strip() for s in str(method["labels"]).split(";") if s.strip()]:
            hits = scores[scores["label"] == label]
            if hits.empty:
                print(f"[leaderboard] 注意: {method['method_id']} の label {label} が採点 CSV に無い", flush=True)
                continue
            selection = read_selection(pool_dir, label.split(":")[0]) if label.endswith(":selected") else None
            for raw in hits.to_dict("records"):
                row: dict[str, Any] = {str(k): v for k, v in raw.items()}
                d, resolution, n_people = int(row["group"]), str(row["resolution"]), int(row["n_people"])
                if selection is not None:
                    population, objective = "selected", selection.objective
                    sources = source_rows(scores, selection, d, resolution)
                    n_candidates = selection.n_candidates.get(d, n_people)
                    names = [dir_name for dir_name, _ in selection.sources]
                elif row["kind"] == "llm":
                    population, objective = "single_run", ""
                    sources = hits[(hits["group"] == d) & (hits["resolution"] == resolution)]
                    n_candidates, names = n_people, [label.split(":")[0]]
                else:
                    population, objective = "baseline", ""
                    sources, n_candidates, names = hits.iloc[0:0], n_people, [label]
                floor_part_pt = floor_part.get(d, float("nan")) if resolution == ACT20 and n_people == 100 \
                    else float("nan")
                record: dict[str, Any] = {
                    **row, "method_id": method["method_id"], "name_ja": method["name_ja"], "role": method["role"],
                    "decision": method["decision"], "group": d, "resolution": resolution, "population": population,
                    "n_candidates": n_candidates, "compare_set": f"{resolution}|g{d:02d}|{population}|n{n_candidates}",
                    "select_objective": objective, "llm": llm_of(names) if row["kind"] == "llm" else "",
                    "seeds": seeds_of(names),
                    "rate_over_floor": row["rate_mae_pt"] / row["floor_mae_pt"],
                    "floor_part_pt": floor_part_pt, "part_over_floor": row["part_mae_pt"] / floor_part_pt,
                    **run_stats(sources),
                    "sec_per_diary": seconds_per_diary(list(sources["label"]), d, llm_dir)
                    if population != "baseline" else float("nan"),
                    **{c: method[c] for c in TAIL_COLUMNS if c in method}}
                records.append(record)
    return pd.DataFrame(records)


def oriented(table: pd.DataFrame, metrics: pd.DataFrame) -> npt.NDArray[np.float64]:
    """非劣の判定に使う指標を、小さいほど良い向きにそろえた行列 (行, 指標) にする

    Args:
        table: 判定する行
        metrics: load_metrics の表（pareto = yes の行を使う）

    Returns:
        min はそのまま、max は符号を反転、abs_min は絶対値
    """
    columns: list[npt.NDArray[np.float64]] = []
    for m in metrics[metrics["pareto"] == "yes"].to_dict("records"):
        values = table[m["column"]].to_numpy(dtype=float)
        columns.append({"min": values, "max": -values, "abs_min": np.abs(values)}[m["direction"]])
    return np.column_stack(columns)


def pareto_front(values: npt.NDArray[np.float64]) -> list[list[int]]:
    """各行を負かす行の番号の一覧を返す。一覧が空の行が非劣（パレート最適）

    行 j が行 i を負かすのは、すべての列で j ≤ i、かつ 1 つ以上の列で j < i のとき（小さいほど良い）。
    すべての列で同じ値の行どうしは、互いに負かさない。

    Args:
        values: (行, 指標)。小さいほど良い向きにそろえ、NaN を含まない

    Returns:
        行ごとの、負かす行の番号の一覧
    """
    beaten_by: list[list[int]] = []
    for i in range(len(values)):
        no_worse = np.all(values <= values[i] + TOL, axis=1)
        better = np.any(values < values[i] - TOL, axis=1)
        beaten_by.append([int(j) for j in np.flatnonzero(no_worse & better) if j != i])
    return beaten_by


def mark_non_dominated(long: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """比べる組ごとに、role が「手法」の行どうしで非劣かを判定し、non_dominated・dominated_by を付ける

    Args:
        long: build_long の表
        metrics: load_metrics の表

    Returns:
        non_dominated（True / False、判定しない行は空欄）と dominated_by（負かした method_id、空白区切り）を足した表
    """
    long = long.copy()
    pareto_columns = list(metrics.loc[metrics["pareto"] == "yes", "column"])
    long["non_dominated"] = pd.Series([None] * len(long), index=long.index, dtype=object)
    long["dominated_by"] = ""
    eligible = (long["role"] == ROLE_METHOD) & long[pareto_columns].notna().all(axis=1)
    for _, sub in long[eligible].groupby("compare_set"):
        beaten_by = pareto_front(oriented(sub, metrics))
        ids = list(sub["method_id"])
        for index, winners in zip(sub.index, beaten_by):
            long.at[index, "non_dominated"] = not winners
            long.at[index, "dominated_by"] = " ".join(ids[j] for j in winners)
    return long


def order_columns(long: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """列を ID → metrics.csv の指標（書いた順）→ 非劣の印 → 手法の説明 の順に並べ、行を見やすい順に並べ替える

    Raises:
        ValueError: metrics.csv に、表に無い列があるとき
    """
    metric_columns = list(metrics["column"])
    missing = [c for c in metric_columns if c not in long.columns]
    if missing:
        raise ValueError(f"metrics.csv の列が表に無い: {missing}")
    table = long[ID_COLUMNS + metric_columns + MARK_COLUMNS + TAIL_COLUMNS].copy()
    table["_res"] = (table["resolution"] != ACT20).astype(int)
    table["_pop"] = table["population"].map({p: i for i, p in enumerate(POPULATION_ORDER)})
    table = table.sort_values(["_res", "group", "_pop", "n_candidates", "rate_mae_pt"])
    float_columns = table.select_dtypes("float").columns
    table[float_columns] = table[float_columns].round(4)
    return table.drop(columns=["_res", "_pop"]).reset_index(drop=True)


def build_wide(long: pd.DataFrame, metrics: pd.DataFrame, method_order: list[str]) -> pd.DataFrame:
    """20 分類の行から、1 行 = 手法 の横長の表を作る

    Args:
        long: mark_non_dominated の表
        metrics: load_metrics の表（wide = yes の指標を載せる）
        method_order: 行の順（methods.csv の順）

    Returns:
        手法の説明・回した群・非劣だった群と、「指標@g群」の列を持つ表
    """
    act = long[long["resolution"] == ACT20]
    groups = sorted(int(g) for g in act["group"].unique())
    wide_columns = list(metrics.loc[metrics["wide"] == "yes", "column"])
    rows: list[dict[str, Any]] = []
    for method_id in method_order:
        sub = act[act["method_id"] == method_id]
        if sub.empty:
            continue
        first = sub.iloc[0]
        by_group = {int(r["group"]): r for r in sub.to_dict("records")}
        row: dict[str, Any] = {
            "method_id": method_id, "name_ja": first["name_ja"], "role": first["role"],
            "decision": first["decision"], "population": first["population"],
            "n_candidates": " ".join(str(n) for n in sorted(set(sub["n_candidates"]))),
            "groups": " ".join(str(g) for g in sorted(by_group)),
            "nd_groups": " ".join(str(g) for g in sorted(by_group) if by_group[g]["non_dominated"] is True),
            "dominated_groups": " ".join(str(g) for g in sorted(by_group) if by_group[g]["non_dominated"] is False)}
        for column in wide_columns:
            for g in groups:
                row[f"{column}@g{g:02d}"] = by_group[g][column] if g in by_group else float("nan")
        row.update({"sec_per_diary": float(sub["sec_per_diary"].mean()), "date": first["date"],
                    "decision_reason": first["decision_reason"], "report": first["report"]})
        rows.append(row)
    wide = pd.DataFrame(rows)
    float_columns = wide.select_dtypes("float").columns
    wide[float_columns] = wide[float_columns].round(4)
    return wide


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", type=Path, default=REPO_ROOT / "leaderboard" / "methods.csv")
    ap.add_argument("--metrics", type=Path, default=REPO_ROOT / "leaderboard" / "metrics.csv")
    ap.add_argument("--scores-dir", type=Path, default=REPO_ROOT / "outputs" / "score_pools")
    ap.add_argument("--pool-dir", type=Path, default=REPO_ROOT / "outputs" / "pool_coverage")
    ap.add_argument("--llm-dir", type=Path, default=REPO_ROOT / "outputs" / "llm_memory_trial")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "leaderboard")
    args = ap.parse_args()

    methods, metrics = load_methods(args.methods), load_metrics(args.metrics)
    long = build_long(methods, load_scores(args.scores_dir), args.pool_dir, args.llm_dir)
    long = order_columns(mark_non_dominated(long, metrics), metrics)
    wide = build_wide(long, metrics, list(methods["method_id"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.out_dir / OUT_NAME, index=False)
    wide.to_csv(args.out_dir / WIDE_NAME, index=False)

    pareto_columns = list(metrics.loc[metrics["pareto"] == "yes", "column"])
    shown = long[(long["resolution"] == ACT20) & (long["role"] == ROLE_METHOD)]
    for key, sub in shown.groupby("compare_set", sort=False):
        print(f"\n[{key}]")
        print(sub[["method_id", *pareto_columns, "rate_over_floor", "non_dominated", "dominated_by"]]
              .to_string(index=False), flush=True)
    print(f"\n[leaderboard] 書いた: {args.out_dir / OUT_NAME}（{len(long)} 行）、{args.out_dir / WIDE_NAME}（{len(wide)} 行）",
          flush=True)


if __name__ == "__main__":
    main()
