"""
make_deck_data.py
=================
2026-11-25 の進捗報告スライドに載せる数値を、実験の出力から集めて JSON に書く。

スライドの数値は手で打たず、build_deck.py がこの JSON から読む。値は 60QA 報告
（docs/qa60/QA60_20261123_persona_mp_select.md）の表と同じになるはずなので、最後に
主な値を QA60 の値（QA60_VALUES）と小数 2 桁で突き合わせ、ずれたら止める。

出力（CSV・npz・jsonl）に無い値は QUOTED に置き、出どころをコメントに書く。

```mermaid
flowchart TD
    ARGS["llm_memory_trial/*_persona/args.json<br/>pool_coverage/persona_only_floor/args.json"] --> SET["settings()"]
    JSONL["*_persona/group{05,00}_memory_person.jsonl"] --> TIM["timing()"]
    SC["score_pools/scores_vs_sa_lstm.csv<br/>scores_1117_sa.csv・scores_persona_only.csv"] --> FIT["fit_tables()"]
    SUM["pool_coverage/persona_only_floor/summary.csv"] --> FIT
    MIP["mip_select/persona_mp_mip/summary.csv・source_curve.csv"] --> MR["mip_reach()"]
    PC["persona_seeds/personal_care.csv・memory_mentions.csv"] --> EV["evening_personal_care()"]
    RF["llm_gemma4-12b_N100_seed42_rates_first/group05_none.npz"] --> SL["rates_first_sleep()"]
    EX["seed46 の group05_memory_person.jsonl・npz<br/>persona_only_floor/group05_selected.npz"] --> EXM["example_person()"]
    SET & TIM & FIT & MR & EV & SL & EXM --> CHK["check_against_qa60()"]
    CHK --> OUT["outputs/slides/meeting_1125/deck_data.json"]
```

使い方（リポジトリの直下で）:
    .venv/bin/python src/slides/meeting_1125/make_deck_data.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
import schedule_rules as sr  # noqa: E402
from llm_memory_trial import build_messages, segments_to_slots  # noqa: E402

OUT = REPO / "outputs"
DATA_JSON = OUT / "slides" / "meeting_1125" / "deck_data.json"

GROUPS = [5, 0]                       # スライドの値の並び（群 5 / 群 0）
SEEDS = [42, 43, 44, 45, 46, 47]      # 提案手法の 6 回
RUN_DIR = OUT / "llm_memory_trial" / "llm_gemma4-12b_N100_seed{seed}_persona"
SELECT_DIR = OUT / "pool_coverage" / "persona_only_floor"
MIP_DIR = OUT / "mip_select" / "persona_mp_mip"
SCORES = OUT / "score_pools"

# 採点 CSV のラベル
LABEL_PROPOSED = "persona_only_floor:selected"
LABEL_SA = "sa_rules_K100000_N100_seed42_pool"
LABEL_PRE = "lstm_stage1_seed42_n100_pool"       # 2 段階学習 Pre-trained（LSTM、各群の先頭 100 人）
LABEL_FINE = "lstm_stage2_seed42_n100_pool"      # 2 段階学習 Fine-tuned（同上）
LABEL_LLM_ONLY = "llm_gemma4-12b_N100_seed42:none"
LABEL_GEN = "llm_gemma4-12b_N100_seed{seed}_persona:memory_person"

# 例の人：群 5、種 46 の 54 人目（i = 53）。手法のスライドのプロンプトと 1 日の例に使う
EXAMPLE = {"group": 5, "seed": 46, "i": 53}

# 出力に無い値（出どころはコメント）
QUOTED: dict[str, Any] = {
    # SA の 1 日の切替回数（28 群を ATUS の構成で加重した平均）。QA60 1-4、
    # DomainTransfer_trial の SA_K100000_N100_results.md §1 の実験の出力
    "sa_switches": {"N2000_K1e4": 25.6, "N100_K1e5": 6.6, "atus": 12.8},
    # Gemma 4 12B の GGUF（gemma-4-12b-it-qat-q4_0.gguf）の大きさ（GB）。QA60 5-9（Hugging Face の表示）
    "gguf_gb": 7.0,
    # 関連研究の地図（LLM_MAP.md）で調べた論文の本数。QA60 1-5・2-5
    "llm_map_papers": 126,
}

# 突き合わせる QA60 の値（小数 2 桁の文字。群 5 / 群 0 の順）
QA60_VALUES: dict[str, str] = {
    "fit20.floor.rate": "0.91 / 0.95", "fit20.floor.part": "2.13 / 2.16",
    "fit20.proposed.rate": "0.91 / 0.94", "fit20.proposed.part": "2.00 / 2.06",
    "fit20.sa.rate": "0.22 / 0.19", "fit20.sa.part": "6.80 / 6.48",
    "fit20.llm_only.rate": "3.40 / 3.83",
    "gen_only.rate": "1.82 ± 0.12 / 2.17 ± 0.17", "gen_only.part": "2.19 ± 0.09 / 3.22 ± 0.35",
    "fit12.floor.rate": "1.18 / 1.13", "fit12.proposed.rate": "1.28 / 1.32", "fit12.proposed.part": "1.09 / 2.16",
    "fit12.sa.rate": "0.24 / 0.21", "fit12.sa.part": "5.20 / 7.33",
    "fit12.pre.rate": "3.46 / 4.43", "fit12.fine.rate": "1.63 / 1.31",
}


def code_version() -> str:
    """いまのコミットの短い ID（作業ツリーに変更があれば +dirty を付ける）。"""
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                           capture_output=True, text=True, check=True).stdout.strip()
    return head + ("+dirty" if dirty else "")


def rel(path: Path) -> str:
    """リポジトリ直下からの相対パスの文字。"""
    return str(path.relative_to(REPO))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """1 行 1 人の記録を読む。"""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- 実験設定

def settings() -> dict[str, Any]:
    """生成（6 回）と選び直しの設定を args.json から読む。6 回で種のほかに違いが無いことも確かめる。

    Returns:
        生成と選び直しの設定。

    Raises:
        RuntimeError: 6 回の設定が種のほかで違うとき。
    """
    runs = [json.loads((Path(str(RUN_DIR).format(seed=s)) / "args.json").read_text(encoding="utf-8"))
            for s in SEEDS]
    keys = ["N", "top_k", "min_gap", "warmup", "person_lines", "max_tries", "personas", "temperature",
            "top_p", "max_tokens", "extra_json", "model_tag", "show_rates_first"]
    for k in keys:
        if any(r[k] != runs[0][k] for r in runs):
            raise RuntimeError(f"6 回の設定 {k} がそろっていない")
    if [r["seed"] for r in runs] != SEEDS:
        raise RuntimeError("args.json の種が想定と違う")
    # 種 42 の回だけ none も回している。提案手法に使うのは memory_person
    if any("memory_person" not in r["conditions"] for r in runs):
        raise RuntimeError("memory_person を回していない回がある")
    a = runs[0]
    sel = json.loads((SELECT_DIR / "args.json").read_text(encoding="utf-8"))
    return {
        "model_tag": a["model_tag"], "N": a["N"], "seeds": SEEDS, "n_runs": len(SEEDS),
        "personas": a["personas"], "warmup": a["warmup"], "person_lines": a["person_lines"],
        "memory_top_k": a["top_k"], "min_gap": a["min_gap"], "max_tries": a["max_tries"],
        "temperature": a["temperature"], "top_p": a["top_p"],
        "sampling_top_k": json.loads(a["extra_json"])["top_k"], "max_tokens": a["max_tokens"],
        "n_pick": sel["n_pick"], "objective": sel["objective"], "day_weight": sel["day_weight"],
        "swap_passes": sel["swap_passes"],
    }


def timing() -> dict[str, dict[str, float]]:
    """1 人分の生成の秒数の平均と、群あたり 600 人分の合計時間（jsonl の seconds）。"""
    out: dict[str, dict[str, float]] = {}
    for g in GROUPS:
        secs = [row["seconds"] for s in SEEDS
                for row in read_jsonl(Path(str(RUN_DIR).format(seed=s)) / f"group{g:02d}_memory_person.jsonl")]
        out[str(g)] = {"n": len(secs), "mean_sec": float(np.mean(secs)), "total_hours": float(np.sum(secs) / 3600)}
    return out


# ---------------------------------------------------------------- 表から値を取り出す
# ★pandas の型はここで絞る。df[mask] や row[col] はスタブ上 union なので、cast で DataFrame・Series・float にする

def _rows(df: pd.DataFrame, **equal: object) -> pd.DataFrame:
    """列の値が equal（列名 = 値）にすべて一致する行を返す。"""
    mask = pd.Series(True, index=df.index)
    for col, value in equal.items():
        mask &= cast(pd.Series, df[col]) == value
    return cast(pd.DataFrame, df.loc[mask])


def _one(df: pd.DataFrame, what: str, **equal: object) -> pd.Series:
    """equal に一致するちょうど 1 行を返す。

    Args:
        df: 読み込んだ CSV。
        what: 止めるときに出す表の名前。
        **equal: 列名 = 値。

    Raises:
        RuntimeError: 一致する行が 1 行でないとき。
    """
    hit = _rows(df, **equal)
    if len(hit) != 1:
        raise RuntimeError(f"{what} に {equal} の行が {len(hit)} 行ある")
    return cast(pd.Series, hit.iloc[0])


def _num(row: pd.Series, col: str) -> float:
    """1 行から数値を取り出す（空欄は NaN）。"""
    return float(cast(float, row[col]))


# ---------------------------------------------------------------- 集計表との MAE

def _score_row(df: pd.DataFrame, label: str, group: int, resolution: str) -> pd.Series:
    """採点 CSV から 1 行を取り出す。ちょうど 1 行でなければ止める。"""
    return _one(df, "採点 CSV", label=label, group=group, resolution=resolution)


def _pair(row: pd.Series) -> dict[str, float | None]:
    """時刻別行動者率の MAE（rate）と行動者率の MAE（part）。行動者率が空欄なら None。"""
    part = _num(row, "part_mae_pt")
    return {"rate": _num(row, "rate_mae_pt"), "part": None if math.isnan(part) else part}


def fit_tables() -> dict[str, Any]:
    """結果のスライドの 2 つの表（20 分類・12 分類）の値。

    Returns:
        fit20[手法][群]・fit12[手法][群] は {"rate", "part"}。gen_only[群] は 6 回の平均と標準偏差（ddof = 1）。
    """
    vs = pd.read_csv(SCORES / "scores_vs_sa_lstm.csv")
    s1117 = pd.read_csv(SCORES / "scores_1117_sa.csv")
    gen = pd.read_csv(SCORES / "scores_persona_only.csv")
    summary = pd.read_csv(SELECT_DIR / "summary.csv")

    fit20: dict[str, dict[str, Any]] = {"floor": {}, "proposed": {}, "llm_only": {}, "sa": {}}
    fit12: dict[str, dict[str, Any]] = {"floor": {}, "proposed": {}, "sa": {}, "pre": {}, "fine": {}}
    gen_only: dict[str, dict[str, float]] = {}
    for g in GROUPS:
        key = str(g)
        prop20 = _score_row(vs, LABEL_PROPOSED, g, "act20")
        prop12 = _score_row(vs, LABEL_PROPOSED, g, "common12")
        sm = _one(summary, "persona_only_floor/summary.csv", group=g, method="greedy_swap")
        fit20["floor"][key] = {"rate": _num(sm, "floor_rate_pt"), "part": _num(sm, "floor_part_pt")}
        fit20["proposed"][key] = _pair(prop20)
        fit20["llm_only"][key] = _pair(_score_row(s1117, LABEL_LLM_ONLY, g, "act20"))
        fit20["sa"][key] = _pair(_score_row(vs, LABEL_SA, g, "act20"))
        fit12["floor"][key] = {"rate": _num(prop12, "floor_mae_pt"), "part": None}
        fit12["proposed"][key] = _pair(prop12)
        fit12["sa"][key] = _pair(_score_row(vs, LABEL_SA, g, "common12"))
        fit12["pre"][key] = _pair(_score_row(vs, LABEL_PRE, g, "common12"))
        fit12["fine"][key] = _pair(_score_row(vs, LABEL_FINE, g, "common12"))
        rows = [_score_row(gen, LABEL_GEN.format(seed=s), g, "act20") for s in SEEDS]
        rate = np.array([_num(r, "rate_mae_pt") for r in rows])
        part = np.array([_num(r, "part_mae_pt") for r in rows])
        gen_only[key] = {"rate_mean": float(rate.mean()), "rate_sd": float(rate.std(ddof=1)),
                         "part_mean": float(part.mean()), "part_sd": float(part.std(ddof=1)), "n_runs": len(rows)}
    return {"fit20": fit20, "fit12": fit12, "gen_only": gen_only}


# ---------------------------------------------------------------- 選び直しと MIP

def mip_reach() -> dict[str, Any]:
    """選び直しの目的の値（貪欲法 → 入れ替えと MIP）と、何回分の候補で床に届くか（MIP、各 5 組）。

    届かない組のうち、MIP の下界が 0 より大きいものは「どう選んでも届かない」、
    下界が 0 のまま 120 秒で打ち切ったものは「未確定」と数える。

    Returns:
        objective[群] = {"greedy_swap", "mip", "mip_status"}、reach[群][回数] = {"n", "reached", "unreachable", "undetermined"}、
        time_limit（MIP の打ち切りの秒数）、repeats（回数ごとの組の数）。
    """
    args = json.loads((MIP_DIR / "args.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(MIP_DIR / "summary.csv")
    curve = pd.read_csv(MIP_DIR / "source_curve.csv")
    objective: dict[str, dict[str, Any]] = {}
    reach: dict[str, dict[str, dict[str, int]]] = {}
    for g in GROUPS:
        gs = _one(summary, "mip_select の summary.csv", group=g, objective="floor", method="greedy_swap")
        mp = _one(summary, "mip_select の summary.csv", group=g, objective="floor", method="mip")
        objective[str(g)] = {"greedy_swap": _num(gs, "objective_value"), "mip": _num(mp, "objective_value"),
                             "mip_status": str(mp["status"]), "n_candidates": int(_num(mp, "n_candidates"))}
        reach[str(g)] = {}
        for n_src in (4, 5):
            c = _rows(curve, group=g, n_sources=n_src, method="mip")
            reached = cast(pd.Series, c["reached"]).astype(bool).to_numpy()
            bound_pos = (cast(pd.Series, c["bound"]).fillna(0.0) > 1e-9).to_numpy()
            reach[str(g)][str(n_src)] = {"n": len(c), "reached": int(reached.sum()),
                                         "unreachable": int((~reached & bound_pos).sum()),
                                         "undetermined": int((~reached & ~bound_pos).sum())}
        # 6 回（600 人分）は組が 1 つだけ。summary の MIP の目的が 0 なら届いた
        reach[str(g)]["6"] = {"n": 1, "reached": int(objective[str(g)]["mip"] <= 1e-9),
                              "unreachable": 0, "undetermined": 0}
    return {"objective": objective, "reach": reach, "time_limit": float(args["time_limit"]),
            "repeats": int(args["repeats"])}


# ---------------------------------------------------------------- うまくいかなかった点

def evening_personal_care() -> dict[str, Any]:
    """夕方（18〜20 時台）の身の回りの用事の時刻別行動者率（%）と、メモリ・条件が何人に何を言ったか。"""
    pc = pd.read_csv(OUT / "persona_seeds" / "personal_care.csv")
    mm = pd.read_csv(OUT / "persona_seeds" / "memory_mentions.csv")
    sets = {"survey": "survey", "pool": "persona_pool_600", "selected": LABEL_PROPOSED}
    hours = [18, 19, 20]
    out: dict[str, Any] = {"hours": hours}
    for g in GROUPS:
        rec: dict[str, Any] = {}
        for name, set_label in sets.items():
            row = _one(pc, "personal_care.csv", group=g, set=set_label)
            rec[name] = [_num(row, f"h{h:02d}") for h in hours]
            rec[name + "_participation"] = _num(row, "participation_pct")
        m = _one(mm, "memory_mentions.csv", group=g)
        rec["n_diaries"] = int(_num(m, "n_diaries"))
        rec["memory_too_few_evening"] = int(_num(m, "n_too_few_evening"))
        rec["condition_does_not"] = int(_num(m, "n_does_not"))
        rec["condition_do_evening"] = int(_num(m, "n_do_evening"))
        out[str(g)] = rec
    return out


def rates_first_sleep() -> dict[str, float]:
    """時刻別行動者率を 1 人目から見せた LLM だけ（none）の群 5 で、06:00〜07:00 に睡眠の人の割合（%）。

    集計表の値は、選び直しの残差の表（residual.csv）に載っている群 5 の 06:00〜07:00 の睡眠から取る。
    """
    X = np.load(OUT / "llm_memory_trial" / "llm_gemma4-12b_N100_seed42_rates_first" / "group05_none.npz")["X"]
    slots = slice((6 - 4) * 4, (7 - 4) * 4)   # 04:00 起点の 96 スロットで 06:00〜07:00
    generated = float((X[:, slots] == 0).mean() * 100)
    res = pd.read_csv(SELECT_DIR / "residual.csv")
    hit = _one(res, "residual.csv", group=5, activity="Sleep", hour="06:00-07:00")
    return {"generated_pct": generated, "survey_pct": _num(hit, "survey_pct"), "n": int(len(X))}


# ---------------------------------------------------------------- 例の人

def _followed(row: npt.NDArray[np.integer], conds: list[dict[str, Any]]) -> bool:
    """1 人ぶんの条件にすべて従ったか（schedule_metrics.follow_rates と同じ判定）。"""
    for c in conds:
        k = int(c["activity"])
        has = bool((row == k).any())
        if c["kind"] == "not" and has:
            return False
        if c["kind"] == "do" and not has:
            return False
        if c["kind"] == "swap":
            s0 = ((int(c["hour"]) - 4) % 24) * 4
            block = row[s0:s0 + 4]
            if not ((block == k).sum() >= 2 and (block == int(c["instead_of"])).sum() == 0):
                return False
    return True


def example_person(warmup: int) -> dict[str, Any]:
    """例の人（EXAMPLE）の人物像・メモリ・条件・user のメッセージ・1 日を集め、例に使ってよいかを確かめる。

    確かめること：メモリを受け取った人（i ≥ warmup）、書き直しで直していない、条件にすべて従った、
    R1〜R4 の違反が無い、同じ 1 日が選んだ 100 人に入っている、jsonl の区間と npz の行が同じ。

    Raises:
        RuntimeError: どれかを満たさないとき。
    """
    g, seed, i = EXAMPLE["group"], EXAMPLE["seed"], EXAMPLE["i"]
    run = Path(str(RUN_DIR).format(seed=seed))
    rec = read_jsonl(run / f"group{g:02d}_memory_person.jsonl")[i]
    row = np.load(run / f"group{g:02d}_memory_person.npz")["X"][i]
    selected = np.load(SELECT_DIR / f"group{g:02d}_selected.npz")["X"]

    segments = json.loads(rec["content"])["segments"]
    slots, problem = segments_to_slots(segments)
    checks = {
        "memory_given": i >= warmup and bool(rec["memory"]),
        "not_repaired": not rec["repaired"] and problem == "",
        "has_conditions": len(rec["conditions"]) > 0,
        "followed": _followed(row, rec["conditions"]),
        "no_violation": int(np.maximum(sr.rule_groups(row[None, :]) - sr.RULE_CAP[None, :], 0).sum()) == 0,
        "in_selected": bool((selected == row).all(axis=1).any()),
        "slots_match": slots is not None and bool((slots == row).all()),
    }
    if not all(checks.values()):
        raise RuntimeError(f"例の人が条件を満たさない: {checks}")

    start = "04:00"
    seg_out = []
    for seg in segments:
        seg_out.append({"start": start, "end": seg["end"], "activity": seg["activity"]})
        start = seg["end"]
    user_message = build_messages(g, rec["memory"], "", rec["persona"])[1]["content"]
    return {"group": g, "seed": seed, "i": i, "persona": rec["persona"], "memory": rec["memory"],
            "conditions": rec["conditions"], "user_message": user_message, "segments": seg_out,
            "slots": [int(v) for v in row], "seconds": rec["seconds"], "checks": checks}


# ---------------------------------------------------------------- 突き合わせ

def _fmt_pair(d: dict[str, Any], key: str) -> str:
    return " / ".join(f"{d[str(g)][key]:.2f}" for g in GROUPS)


def check_against_qa60(data: dict[str, Any]) -> None:
    """主な値を QA60 の表の値（QA60_VALUES）と小数 2 桁で比べる。

    Raises:
        RuntimeError: 1 つでも違うとき。
    """
    got: dict[str, str] = {}
    for res in ("fit20", "fit12"):
        for method, per_group in data[res].items():
            for key in ("rate", "part"):
                if all(per_group[str(g)][key] is not None for g in GROUPS):
                    got[f"{res}.{method}.{key}"] = _fmt_pair(per_group, key)
    go = data["gen_only"]
    for key in ("rate", "part"):
        got[f"gen_only.{key}"] = " / ".join(
            f"{go[str(g)][key + '_mean']:.2f} ± {go[str(g)][key + '_sd']:.2f}" for g in GROUPS)
    bad = {k: (got.get(k), v) for k, v in QA60_VALUES.items() if got.get(k) != v}
    for k, v in QA60_VALUES.items():
        print(f"  {k:24s} 出力 {got.get(k)!s:28s} QA60 {v}")
    if bad:
        raise RuntimeError(f"QA60 と違う値がある: {bad}")


def main() -> None:
    """数値を集め、QA60 と突き合わせて JSON に書く。"""
    data: dict[str, Any] = {"code_version": code_version(), "groups": GROUPS, "quoted": QUOTED}
    data["settings"] = settings()
    data["timing"] = timing()
    data.update(fit_tables())
    data["mip"] = mip_reach()
    data["personal_care"] = evening_personal_care()
    data["rates_first_sleep"] = rates_first_sleep()
    data["example"] = example_person(data["settings"]["warmup"])
    data["sources"] = {
        "settings": [rel(Path(str(RUN_DIR).format(seed=s)) / "args.json") for s in SEEDS] + [rel(SELECT_DIR / "args.json")],
        "fit": [rel(SCORES / f) for f in ("scores_vs_sa_lstm.csv", "scores_1117_sa.csv", "scores_persona_only.csv")]
               + [rel(SELECT_DIR / "summary.csv")],
        "mip": [rel(MIP_DIR / "args.json"), rel(MIP_DIR / "summary.csv"), rel(MIP_DIR / "source_curve.csv")],
        "personal_care": [rel(OUT / "persona_seeds" / "personal_care.csv"),
                          rel(OUT / "persona_seeds" / "memory_mentions.csv")],
        "rates_first_sleep": [rel(OUT / "llm_memory_trial" / "llm_gemma4-12b_N100_seed42_rates_first" / "group05_none.npz"),
                              rel(SELECT_DIR / "residual.csv")],
        "example": [rel(Path(str(RUN_DIR).format(seed=EXAMPLE["seed"])) / "group05_memory_person.jsonl"),
                    rel(SELECT_DIR / "group05_selected.npz")],
    }
    print("QA60 との突き合わせ（群 5 / 群 0）:")
    check_against_qa60(data)
    DATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    DATA_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"書いた: {rel(DATA_JSON)}")


if __name__ == "__main__":
    main()
