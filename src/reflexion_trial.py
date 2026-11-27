"""
reflexion_trial.py
==================
振り返り（Reflexion）で人物像の書き方を直しながら、人物像つき memory_person を回ごとに書く試行（docs/reflexion_setup.md）

1 回は、群ごとに人物像の一覧（20 人）を LLM に書かせ、memory_person で 100 人を書く（llm_memory_trial の --personas と同じ）。
2 回目からは、一覧を書かせる前に次の 3 つをする。

    1. 選び直し    前の回までの候補（memory_person の npz）から、床の目的で N 人を選ぶ（pool_coverage.select_people）
    2. 振り返り    選んだ集団に残った差（時刻別の上位 residual_top マス・行動者率の差の上位 participation_top 活動）と、
                  直前の回の人物像ごとの「書いた本数・選ばれた本数」を LLM に読ませ、足りない人の型・多すぎる人の型を
                  max_notes 行以内の notes に書かせる（reflect_personas）。振り返る LLM は書く係と同じモデル
    3. 一覧に戻す  これまでの回の notes をすべて並べ（persona_hint）、人物像の一覧のプロンプトに足す（persona_menu の hint）

振り返りに見せる数値は、較正に使う 2 表（時刻別行動者率・行動者率）の差だけである。R1〜R4 の判定、起床・就寝の時刻、
系列の指標は見せない（ルールを見せると主張 2 と衝突し、評価だけに使う指標を見せると評価が漏れる）。
notes に沿う人を何人にするかは LLM に任せる（コードは人数を割り振らない）。

1 回目は --first-round の既存の回（llm_memory_trial の --personas の出力）を読む。省くと、振り返りなしで 1 回目から書く。
種 s の回は、人物像のプロンプト以外は llm_memory_trial の種 s の回と同じ（日記の種・人物像の割り当て・条件の乱数）。

    # サーバーなしの空回し（形式とループの確認）
    .venv/bin/python src/reflexion_trial.py --dry-run --groups 5 --N 10 --personas 4 --seeds 1 2 3 --tag reflexion_dry
    # 本番（M5）。2〜6 回目を種 43〜47 で順に書く
    .venv/bin/python src/reflexion_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 --personas 20 \\
        --first-round outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_persona \\
        --seeds 43 44 45 46 47 --extra-json '{"top_k": 64}'
    # 途中で止まったら、同じコマンドに --resume を付けて回し直す（最後まで終わった回は読むだけ）
    # 振り返りに「候補全体にも無い差を先に書く」の 1 文を足す版（docs/reflexion_poolgap_setup.md）
    #   --reflection-prompt pool_gap_first --tag reflexion_poolgap を足す
    # 終わった回の振り返りの入力を、別の版のプロンプトで読み直させる（生成しない。出力は outputs/reflexion_replay/{tag}/）
    .venv/bin/python src/reflexion_trial.py --model-tag gemma4-12b --groups 5 0 --reflection-prompt pool_gap_first \\
        --replay outputs/llm_memory_trial/llm_gemma4-12b_N100_seed{43,44,45,46,47}_reflexion --tag poolgap_replay
    # 15 分刻みの 1 日の前に骨組みを書かせる版（docs/outline_first_setup.md）。1 回目も種 42 で書き直し、
    # 人物像の一覧だけは既存の種 42 の回から読む（1 回目が「1 日の書き方だけが違う」対になる）
    .venv/bin/python src/reflexion_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 --personas 20 \\
        --first-personas outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_persona \\
        --seeds 42 43 44 45 46 47 --reflection-prompt pool_gap_first --diary-format outline_first \\
        --extra-json '{"top_k": 64}' --tag reflexion_poolgap_outline

出力（回ごとに outputs/llm_memory_trial/llm_{model_tag}_N{N}_seed{s}_{tag}/。tag の既定は reflexion）

    llm_memory_trial と同じファイル   args.json・group{d:02d}_memory_person.npz・.jsonl・summary.csv・curve.csv・
                                     participation.csv。score_pools.py・pool_coverage.py がそのまま読める
    group{d:02d}_personas.json       llm_memory_trial と同じ中身（一覧・プロンプト・応答）に、プロンプトに足した hint と、
                                     一覧を既存の回から読んだときのフォルダ名（personas_from、--first-personas）を加える
    group{d:02d}_reflection.json     2 回目から。選び直しの結果（selection）、振り返りの入力（input）、プロンプト（messages）、
                                     応答（content）、notes、これまでの notes を並べた hint
    selection_before.csv             2 回目から。この回の前に選んだ N 人の行（出どころ・その回の行・人物像の番号と文）
    done.txt                         この回が最後まで終わった印（--resume が見る）

```mermaid
flowchart TD
    prev["previous（前の回までのフォルダ）"] --> pool["load_pool(previous, d)<br/>pool.X・pool.source・pool.persona_index"]
    pool --> rates["pc.person_rates(pool.X)<br/>R・present"]
    rates --> sel["pc.select_people(R, present, goal, n_pick, ...)<br/>idx（floor の目的）"]
    sel -->|idx| inp["reflection_input(pool, idx, target, part, ...)<br/>inp.usage・inp.residual・inp.participation"]
    pool --> inp
    inp --> refl["reflect_personas(client, d, inp, seed, max_tries, max_notes, prompt_variant)<br/>notes"]
    refl -->|notes| hist["notes_by_round[d] に足す"]
    hist --> hint["persona_hint(notes_by_round[d])<br/>hint"]
    hint --> menu["trial.persona_menu(client, d, n_personas, seed, max_tries, hint)<br/>personas"]
    menu --> gen["trial.generate_group(d, 'memory_person', ...)<br/>X (N, 96)"]
    gen -->|"round_dir を previous に足す"| prev
```
"""
import argparse
import json
import sys
import time
from pathlib import Path
from collections.abc import Callable
from typing import Any, NamedTuple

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

OUT_ROOT = trial.OUT_ROOT
CONDITION = "memory_person"
DONE_FILE = "done.txt"
REFLECTION_MAX_TOKENS = 1500   # 振り返りの応答の上限（notes 5 行で数百トークン）
REPLAY_ROOT = HERE.parent / "outputs" / "reflexion_replay"
# 振り返りのプロンプトの版（docs/reflexion_poolgap_setup.md）。base は 11/27 の振り返りの回と同じ文
REFLECTION_PROMPTS = ("base", "pool_gap_first")
# pool_gap_first で足す 1 文。候補全体でも少ないマスは選び直しでは埋まらないので、先に notes にさせる
POOL_GAP_FIRST_LINE = ("First write notes for the hours where all written days are also far below the survey, "
                       "because selecting days cannot fix those hours.")
# 1 回目（--first-round）の args.json とそろえる設定。違うと「人物像のプロンプトだけが違う」比べ方にならない
SAME_AS_FIRST_ROUND = ("N", "personas", "top_k", "min_gap", "warmup", "person_lines", "max_tries", "model_tag",
                       "temperature", "top_p", "max_tokens", "extra_json")


class Pool(NamedTuple):
    """前の回までの候補（1 群ぶん）

    Attributes:
        X: (M, 96) 候補の 1 日。並びは pc.collect_candidates と同じ（回の順、回の中は書いた順）
        source: 長さ M。出どころの名前（「フォルダ名:memory_person」）
        row: (M,) その回の npz・jsonl の何行目か
        persona_index: (M,) その日に添えた人物像の番号（その回の personas.json の並び）
        persona: 長さ M。その日に添えた人物像の文
    """
    X: npt.NDArray[np.int8]
    source: list[str]
    row: npt.NDArray[np.intp]
    persona_index: npt.NDArray[np.intp]
    persona: list[str]


class ReflectionInput(NamedTuple):
    """振り返りに見せるもの。reflection.json の input にそのまま書く

    Attributes:
        n_written: 前の回までに書いた本数（候補の数）
        n_selected: 選んだ人数
        usage: 直前の回の人物像ごとの {"persona_index", "n_diaries", "n_selected", "persona"}
        residual: 選んだ集団に残った時刻別の差の上位（pc.residual_cells。候補全体の割合 pool_pct つき）
        participation: 行動者率の差の上位 {"activity", "survey_pct", "selected_pct", "gap_pt"}
    """
    n_written: int
    n_selected: int
    usage: list[dict[str, Any]]
    residual: list[dict[str, Any]]
    participation: list[dict[str, Any]]


def source_name(run_dir: Path) -> str:
    """pc.collect_candidates が回のフォルダの memory_person に付ける出どころの名前"""
    return f"{run_dir.name}:{CONDITION}"


def read_personas(run_dir: Path, d: int) -> list[str]:
    """回のフォルダから、群 d の人物像の一覧を読む"""
    data = json.loads((run_dir / f"group{d:02d}_personas.json").read_text(encoding="utf-8"))
    return [str(text) for text in data["personas"]]


def load_pool(run_dirs: list[Path], d: int) -> Pool:
    """前の回までの memory_person の 1 日を候補として集め、各行に添えた人物像を付ける

    Args:
        run_dirs: 前の回までのフォルダ（1 回目から順に）
        d: 群の番号

    Returns:
        Pool
    """
    cand = pc.collect_candidates(run_dirs, [], d, [CONDITION])
    source = np.array(cand.source)
    rows: list[npt.NDArray[np.intp]] = []
    indices: list[npt.NDArray[np.intp]] = []
    texts: list[str] = []
    for run_dir in run_dirs:
        log = run_dir / f"group{d:02d}_{CONDITION}.jsonl"
        index = np.array([int(json.loads(line)["persona_index"]) for line in log.read_text(encoding="utf-8").splitlines()],
                         dtype=np.intp)
        if len(index) != int((source == source_name(run_dir)).sum()) or (index < 0).any():
            raise ValueError(f"{log}: jsonl の行数が npz と合わないか、人物像を添えていない行がある")
        personas = read_personas(run_dir, d)
        rows.append(np.arange(len(index), dtype=np.intp))
        indices.append(index)
        texts += [personas[k] for k in index]
    return Pool(cand.X, cand.source, np.concatenate(rows), np.concatenate(indices), texts)


def persona_usage(pool: Pool, idx: npt.NDArray[np.intp], last_source: str,
                  personas: list[str]) -> list[dict[str, Any]]:
    """直前の回の人物像ごとに、書いた本数と、選んだ集団に入った本数を数える

    Args:
        pool: 前の回までの候補
        idx: 選んだ候補の番号
        last_source: 直前の回の出どころの名前（source_name）
        personas: 直前の回の人物像の一覧

    Returns:
        人物像ごとの {"persona_index", "n_diaries", "n_selected", "persona"}（一覧の順）
    """
    in_last = np.array(pool.source) == last_source
    selected = np.zeros(len(pool.X), dtype=bool)
    selected[idx] = True
    rows: list[dict[str, Any]] = []
    for k, text in enumerate(personas):
        mine = in_last & (pool.persona_index == k)
        rows.append({"persona_index": k, "n_diaries": int(mine.sum()), "n_selected": int((mine & selected).sum()),
                     "persona": text})
    return rows


def participation_gaps(X_sel: npt.NDArray[np.integer], part: npt.NDArray[np.float64],
                       top: int) -> list[dict[str, Any]]:
    """選んだ集団の行動者率と公表値の差を、差の大きい順に top 活動並べる

    Args:
        X_sel: (n, 96) 選んだ集団
        part: (20,) 行動者率の公表値
        top: 並べる活動の数

    Returns:
        [{"activity", "survey_pct", "selected_pct", "gap_pt"}, ...]
    """
    have = sm.participation(X_sel)
    gap = have - part
    rows: list[dict[str, Any]] = []
    for flat in np.argsort(-np.abs(gap), kind="stable")[:top]:
        k = int(flat)
        rows.append({"activity": trial.ACTIVITY_NAMES[k], "survey_pct": round(float(part[k]) * 100, 1),
                     "selected_pct": round(float(have[k]) * 100, 1), "gap_pt": round(float(gap[k]) * 100, 1)})
    return rows


def reflection_input(pool: Pool, idx: npt.NDArray[np.intp], target: npt.NDArray[np.float64],
                     part: npt.NDArray[np.float64], last_source: str, last_personas: list[str], residual_top: int,
                     participation_top: int) -> ReflectionInput:
    """振り返りに見せるものをそろえる。較正に使う 2 表の差と、直前の回の人物像の使われ方だけ

    Args:
        pool: 前の回までの候補
        idx: 選んだ候補の番号
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 行動者率の公表値
        last_source: 直前の回の出どころの名前
        last_personas: 直前の回の人物像の一覧
        residual_top: 時刻別の差を並べるマス（活動 × 1 時間）の数
        participation_top: 行動者率の差を並べる活動の数

    Returns:
        ReflectionInput
    """
    X_sel = pool.X[idx]
    return ReflectionInput(n_written=len(pool.X), n_selected=len(idx),
                           usage=persona_usage(pool, idx, last_source, last_personas),
                           residual=pc.residual_cells(X_sel, target, residual_top, X_pool=pool.X),
                           participation=participation_gaps(X_sel, part, participation_top))


def reflection_messages(d: int, inp: ReflectionInput, max_notes: int,
                        prompt_variant: str = "base") -> list[dict[str, str]]:
    """振り返りのプロンプト（英語）。system は人物像の一覧と同じ PERSONA_SYSTEM_PROMPT

    設定書の案に「時刻と割合を書かない」の 1 文を足した。案の文だけでは、Gemma 4 12B が notes に時刻と割合を書いた
    （11/27 の短い確認、M5 の llm_gemma4-12b_N3_seed2_reflexion_smoke）。時刻を書かせると、人物像が集計表の数字をなぞる

    Args:
        d: 群の番号
        inp: 振り返りに見せるもの
        max_notes: notes の行数の上限
        prompt_variant: REFLECTION_PROMPTS のどれか。"pool_gap_first" は、時刻と割合を書かない 1 文の前に
            POOL_GAP_FIRST_LINE を足す（docs/reflexion_poolgap_setup.md）。"base" は 11/27 の振り返りの回と同じ

    Returns:
        system と user のメッセージ
    """
    if prompt_variant not in REFLECTION_PROMPTS:
        raise ValueError(f"prompt_variant は {REFLECTION_PROMPTS} のどれか（{prompt_variant}）")
    pool_gap_first = [POOL_GAP_FIRST_LINE] if prompt_variant == "pool_gap_first" else []
    user = [f"We wrote one weekday each for {inp.n_written} people who are {trial.group_text(d)}.",
            "Each day was based on one kind of person from a list. Then we selected "
            f"{inp.n_selected} days so that the group matches the survey statistics.",
            "",
            "Kinds of people in the last round (days written / days selected):"]
    user += [f"- [{u['n_diaries']}/{u['n_selected']}] {u['persona']}" for u in inp.usage]
    user += ["", "Hours where the selected group still differs from the survey (share of people doing the activity):"]
    user += [f"- {r['activity']}, {r['hour']}: survey {r['survey_pct']:.0f}%, selected {r['selected_pct']:.0f}%, "
             f"all written days {r['pool_pct']:.0f}%" for r in inp.residual]
    user += ["", "Activities where the share of people doing them at least once differs most:"]
    user += [f"- {r['activity']}: survey {r['survey_pct']:.0f}%, selected {r['selected_pct']:.0f}%"
             for r in inp.participation]
    user += ["",
             f"Which kinds of people are missing or too common? Write up to {max_notes} short notes for choosing the next",
             "list of people. Describe kinds of people and their usual weekdays, not exact times."]
    user += pool_gap_first
    user += ["Write the notes in words only, with no clock times and no percentages.",
             "",
             'Output format: a JSON object with a list named "notes".']
    return [{"role": "system", "content": trial.PERSONA_SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(user)}]


def notes_schema(max_notes: int) -> dict[str, Any]:
    """振り返りの出力の型。1〜max_notes 行の notes"""
    return {
        "type": "object",
        "properties": {"notes": {"type": "array", "minItems": 1, "maxItems": max_notes, "items": {"type": "string"}}},
        "required": ["notes"],
        "additionalProperties": False,
    }


def reflect_personas(client: trial.Chat, d: int, inp: ReflectionInput, seed: int, max_tries: int,
                     max_notes: int, prompt_variant: str = "base") -> tuple[list[str], list[dict[str, str]], str]:
    """選び直しで残った差と人物像の使われ方を LLM に読ませ、次の一覧のための notes を書かせる（群ごとに 1 回）

    Args:
        client: LLM への問い合わせ（日記を書く係と同じモデル）
        d: 群の番号
        inp: 振り返りに見せるもの
        seed: この回の種。try 回目は seed · 100000 + 99980 + try を使う（日記・人物像の一覧の種と重ならない）
        max_tries: 形式が正しくないときにやり直す回数の上限
        max_notes: notes の行数の上限
        prompt_variant: 振り返りのプロンプトの版（reflection_messages）

    Returns:
        (notes, プロンプト, 採用した応答の本文)
    """
    messages = reflection_messages(d, inp, max_notes, prompt_variant)
    problem = ""
    for tries in range(max_tries):
        content, _ = client.chat(messages, seed * 100000 + 99980 + tries, schema=notes_schema(max_notes),
                                 max_tokens=REFLECTION_MAX_TOKENS)
        try:
            notes = [str(note).strip() for note in json.loads(content)["notes"]]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            problem = f"形式が違う（{e}）"
            continue
        notes = [note for note in notes if note]
        if 1 <= len(notes) <= max_notes:
            return notes, messages, content
        problem = f"notes が {len(notes)} 行"
    raise RuntimeError(f"群 {d} の振り返り: {max_tries} 回やり直しても形式が直らない（{problem}）")


def persona_hint(notes_by_round: list[tuple[int, list[str]]]) -> str:
    """これまでの回の notes をすべて並べ、人物像の一覧のプロンプトに足す文にする

    Args:
        notes_by_round: [(振り返った回の番号, notes), ...]。古い順

    Returns:
        英語の文章。notes が 1 つも無ければ空文字
    """
    if not notes_by_round:
        return ""
    lines = ["Notes from earlier rounds. After each round, we selected days so that the group matches the survey",
             "statistics, and wrote these notes on which kinds of people were missing or too common:"]
    for after_round, notes in notes_by_round:
        lines += [f"- After round {after_round}: {note}" for note in notes]
    lines.append("Use these notes when you choose the kinds of people.")
    return "\n".join(lines)


def settings_differ(saved: dict[str, Any], args: argparse.Namespace) -> dict[str, tuple[Any, Any]]:
    """既存の回の args.json と今の引数で、SAME_AS_FIRST_ROUND と条件のうち違うものを返す

    Args:
        saved: 既存の回の args.json の中身
        args: build_parser() の引数

    Returns:
        設定の名前 → (既存の回の値, 今の値)。すべて同じなら空
    """
    current = vars(args)
    differ: dict[str, tuple[Any, Any]] = {}
    for key in SAME_AS_FIRST_ROUND:
        old, new = saved.get(key), current[key]
        if key == "extra_json":
            old, new = json.loads(old or "{}"), json.loads(new)
        if old != new:
            differ[key] = (old, new)
    if saved.get("show_rates_first") or CONDITION not in saved.get("conditions", []):
        differ["conditions"] = (saved.get("conditions"), [CONDITION])
    return differ


def check_first_round(first_round: Path, args: argparse.Namespace) -> None:
    """1 回目（--first-round）の args.json が、この試行と同じ設定か（1 日の書き方も含む）を確かめる。違えば止める"""
    saved = json.loads((first_round / "args.json").read_text(encoding="utf-8"))
    differ = settings_differ(saved, args)
    if saved.get("diary_format", "segments") != args.diary_format:
        differ["diary_format"] = (saved.get("diary_format", "segments"), args.diary_format)
    if differ:
        raise SystemExit(f"--first-round（{first_round.name}）と設定が違う（1 回目の値, 今の値）: {differ}")


def check_first_personas(first_personas: Path, args: argparse.Namespace) -> None:
    """--first-personas の回が、1 日の書き方のほかは今の 1 回目と同じ設定・同じ種かを確かめる。違えば止める

    1 回目を「1 日の書き方だけが違う」対にするための確認。diary_format は違ってよい。
    """
    saved = json.loads((first_personas / "args.json").read_text(encoding="utf-8"))
    differ = settings_differ(saved, args)
    if saved.get("seed") != args.seeds[0]:
        differ["seed"] = (saved.get("seed"), args.seeds[0])
    if differ:
        raise SystemExit(f"--first-personas（{first_personas.name}）と設定が違う（その回の値, 今の値）: {differ}")


def reflect_group(args: argparse.Namespace, round_no: int, seed: int, d: int, previous: list[Path],
                  client: trial.Chat, target: npt.NDArray[np.float64],
                  part: npt.NDArray[np.float64]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """前の回までの候補から選び直し、LLM に振り返らせる（2 回目から、群ごとに 1 回）

    Args:
        args: build_parser() の引数
        round_no: これから書く回の番号（1 回目が 1）
        seed: これから書く回の種
        d: 群の番号
        previous: 前の回までのフォルダ（1 回目から順に）
        client: LLM への問い合わせ
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 行動者率の公表値

    Returns:
        (reflection.json の中身（hint はまだ無い）, selection_before.csv の行)
    """
    t0 = time.time()
    pool = load_pool(previous, d)
    goal = pc.make_goal(target, part, "floor", 1.0, args.N)
    R, present = pc.person_rates(pool.X)
    rng = np.random.default_rng([seed, d, 1])
    _, idx, _ = pc.select_people(R, present, goal, args.N, swap_passes=args.swap_passes, eg_iters=0, rng=rng)
    rate_mae, day_mae = rw.fit_error(pool.X[idx], target, part)
    last = previous[-1]
    inp = reflection_input(pool, idx, target, part, source_name(last), read_personas(last, d), args.residual_top,
                           args.participation_top)
    notes, messages, content = reflect_personas(client, d, inp, seed, args.max_tries, args.max_notes,
                                                args.reflection_prompt)
    record = {"group": d, "round": round_no, "after_round": round_no - 1, "seed": seed,
              "previous_rounds": [p.name for p in previous],
              "selection": {"objective": "floor", "day_weight": 1.0, "n_candidates": len(pool.X), "n_pick": args.N,
                            "rate_mae_pt": round(rate_mae, 4), "part_mae_pt": round(day_mae, 4),
                            "floor_rate_pt": round(goal.floor_rate, 4), "floor_part_pt": round(goal.floor_day, 4)},
              "input": inp._asdict(), "messages": messages, "content": content, "notes": notes,
              "seconds": round(time.time() - t0, 1)}
    selection = [{"group": d, "position": pos, "source": pool.source[i], "row": int(pool.row[i]),
                  "persona_index": int(pool.persona_index[i]), "persona": pool.persona[i]}
                 for pos, i in enumerate(idx.tolist())]
    print(f"[reflexion] 群 {d:02d} {round_no} 回目の前の選び直し: 候補 {len(pool.X)} 本 → 時刻別 {rate_mae:.3f}"
          f"（床 {goal.floor_rate:.3f}）・日次 {day_mae:.3f}（床 {goal.floor_day:.3f}）", flush=True)
    for note in notes:
        print(f"[reflexion] 群 {d:02d} notes: {note}", flush=True)
    return record, selection


def run_round(args: argparse.Namespace, round_dir: Path, round_no: int, seed: int, previous: list[Path],
              notes_by_round: dict[int, list[tuple[int, list[str]]]], rates20: npt.NDArray[np.float64],
              part20: npt.NDArray[np.float64]) -> None:
    """1 回ぶん（全群）を書き、round_dir に出力する。notes_by_round[d] には、この回の前の振り返りの notes を足す

    Args:
        args: build_parser() の引数
        round_dir: この回の出力フォルダ（空であること）
        round_no: この回の番号（1 回目が 1）
        seed: この回の種
        previous: 前の回までのフォルダ（1 回目なら空）
        notes_by_round: 群 → [(振り返った回の番号, notes), ...]
        rates20: (28, 20, 96) 時刻別行動者率の公表値
        part20: (28, 20) 行動者率の公表値
    """
    round_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (round_dir / "args.json").write_text(json.dumps(
        {**settings, "seed": seed, "round": round_no, "conditions": [CONDITION],
         "previous_rounds": [p.name for p in previous], "system_prompt": trial.diary_system_prompt(args.diary_format),
         "persona_system_prompt": trial.PERSONA_SYSTEM_PROMPT}, indent=2, ensure_ascii=False), encoding="utf-8")
    summary: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    for d in args.groups:
        target, part = rates20[d], part20[d]
        client: trial.Chat = trial.FakeChat(target) if args.dry_run else trial.ServerChat(
            args.base_url, args.model_tag, args.temperature, args.top_p, args.max_tokens, json.loads(args.extra_json))
        if previous:
            record, selection = reflect_group(args, round_no, seed, d, previous, client, target, part)
            notes_by_round[d].append((record["after_round"], record["notes"]))
            record["hint"] = persona_hint(notes_by_round[d])
            (round_dir / f"group{d:02d}_reflection.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                                                    encoding="utf-8")
            selections += selection
        hint = persona_hint(notes_by_round[d])
        personas_from = ""
        if round_no == 1 and args.first_personas is not None:
            # 1 回目の人物像の一覧は既存の回から読む（LLM に書かせない）。1 回目が 1 日の書き方だけが違う対になる
            personas, content = read_personas(args.first_personas, d), ""
            personas_from = args.first_personas.name
            if len(personas) != args.personas:
                raise SystemExit(f"--first-personas の群 {d} の人物像が {len(personas)} 人（--personas {args.personas}）")
        else:
            personas, content = trial.persona_menu(client, d, args.personas, seed, args.max_tries, hint)
        (round_dir / f"group{d:02d}_personas.json").write_text(json.dumps(
            {"group": d, "personas": personas, "messages": trial.persona_menu_messages(d, args.personas, hint),
             "content": content, "hint": hint, "personas_from": personas_from}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"[reflexion] 群 {d:02d} {round_no} 回目（種 {seed}）の人物像 {len(personas)} 人: {personas[0][:80]} ...",
              flush=True)
        t0 = time.time()
        X, conditions = trial.generate_group(d, CONDITION, args.N, target, part, client, seed, args.top_k, args.min_gap,
                                             args.warmup, args.max_tries, round_dir / f"group{d:02d}_{CONDITION}.jsonl",
                                             args.person_lines, "", personas, args.diary_format)
        np.savez_compressed(round_dir / f"group{d:02d}_{CONDITION}.npz", X=X)
        row, curve_rows, part_rows = trial.group_tables(round_dir.name, d, CONDITION, X, conditions, target, part,
                                                        False, args.personas, (time.time() - t0) / 60)
        summary.append(row)
        curves += curve_rows
        parts += part_rows
        trial.write_tables(round_dir, summary, curves, parts)
    if selections:
        pd.DataFrame(selections).to_csv(round_dir / "selection_before.csv", index=False)
    (round_dir / DONE_FILE).write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).drop(columns=["stem"]).round(3).to_string(index=False), flush=True)
    print(f"[reflexion] {round_no} 回目を書いた: {round_dir}", flush=True)


def run(args: argparse.Namespace, out_root: Path) -> list[Path]:
    """回を順に書く。1 回 = 群ごとに（選び直し → 振り返り →）人物像の一覧 → memory_person で N 人

    Args:
        args: build_parser() の引数
        out_root: 回のフォルダを作る場所（本番は OUT_ROOT）

    Returns:
        1 回目から最後の回までのフォルダ（--first-round を含む）
    """
    rates20, part20 = tg.load_rates20(), tg.load_participation20()
    previous: list[Path] = []
    if args.first_round is not None and args.first_personas is not None:
        raise SystemExit("--first-round と --first-personas は同時に使えない（1 回目を読むか、書き直すか）")
    if args.first_round is not None:
        check_first_round(args.first_round, args)
        previous.append(args.first_round)
    if args.first_personas is not None:
        check_first_personas(args.first_personas, args)
    notes_by_round: dict[int, list[tuple[int, list[str]]]] = {d: [] for d in args.groups}
    for seed in args.seeds:
        round_no = len(previous) + 1
        round_dir = out_root / f"llm_{args.model_tag}_N{args.N}_seed{seed}_{args.tag}"
        if args.resume and (round_dir / DONE_FILE).is_file():
            saved = json.loads((round_dir / "args.json").read_text(encoding="utf-8"))
            if saved["previous_rounds"] != [p.name for p in previous] or saved["groups"] != args.groups:
                raise SystemExit(f"{round_dir.name} は前の回か群が今と違う（{saved['previous_rounds']}・{saved['groups']}）")
            if saved.get("reflection_prompt", "base") != args.reflection_prompt:
                raise SystemExit(f"{round_dir.name} は振り返りのプロンプトの版が今と違う"
                                 f"（{saved.get('reflection_prompt', 'base')}・{args.reflection_prompt}）")
            if saved.get("diary_format", "segments") != args.diary_format:
                raise SystemExit(f"{round_dir.name} は 1 日の書き方が今と違う"
                                 f"（{saved.get('diary_format', 'segments')}・{args.diary_format}）")
            for d in args.groups:
                path = round_dir / f"group{d:02d}_reflection.json"
                if path.is_file():
                    record = json.loads(path.read_text(encoding="utf-8"))
                    notes_by_round[d].append((int(record["after_round"]), [str(n) for n in record["notes"]]))
            print(f"[reflexion] {round_no} 回目（種 {seed}）は終わっている。読むだけにする: {round_dir.name}", flush=True)
        else:
            if round_dir.exists() and any(round_dir.iterdir()):
                raise SystemExit(f"{round_dir} に出力がある（取り違え防止）。終わった回なら --resume を付ける。"
                                 "途中で止まった回なら、フォルダを消してから --resume で回し直す")
            run_round(args, round_dir, round_no, seed, previous, notes_by_round, rates20, part20)
        previous.append(round_dir)
    return previous


def input_from_json(raw: dict[str, Any]) -> ReflectionInput:
    """reflection.json の input（ReflectionInput._asdict() を書いたもの）から ReflectionInput を作り直す

    Args:
        raw: reflection.json の "input"

    Returns:
        ReflectionInput
    """
    return ReflectionInput(n_written=int(raw["n_written"]), n_selected=int(raw["n_selected"]), usage=list(raw["usage"]),
                           residual=list(raw["residual"]), participation=list(raw["participation"]))


def replay_reflections(run_dirs: list[Path], groups: list[int], make_client: Callable[[int], trial.Chat],
                       prompt_variant: str, max_tries: int, max_notes: int) -> list[dict[str, Any]]:
    """終わった回の振り返りの入力を、別の版のプロンプトでもう一度読ませる（生成はしない）

    入力と種はその回と同じなので、notes の違いはプロンプトの版の違いだけから来る（docs/reflexion_poolgap_setup.md の事前確認）

    Args:
        run_dirs: 振り返りのある回のフォルダ（group{d:02d}_reflection.json があること）
        groups: 読み直す群
        make_client: 群の番号 → LLM への問い合わせ
        prompt_variant: 読み直させるプロンプトの版（REFLECTION_PROMPTS）
        max_tries: 形式が正しくないときにやり直す回数の上限
        max_notes: notes の行数の上限

    Returns:
        回 × 群の記録 {"run", "group", "round", "seed", "prompt_variant", "original_notes", "notes", "messages",
        "content", "seconds"}
    """
    records: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        for d in groups:
            path = run_dir / f"group{d:02d}_reflection.json"
            if not path.is_file():
                raise SystemExit(f"{path} が無い（振り返りのある回のフォルダを渡す）")
            saved = json.loads(path.read_text(encoding="utf-8"))
            t0 = time.time()
            notes, messages, content = reflect_personas(make_client(d), d, input_from_json(saved["input"]),
                                                        int(saved["seed"]), max_tries, max_notes, prompt_variant)
            records.append({"run": run_dir.name, "group": d, "round": int(saved["round"]), "seed": int(saved["seed"]),
                            "prompt_variant": prompt_variant, "original_notes": saved["notes"], "notes": notes,
                            "messages": messages, "content": content, "seconds": round(time.time() - t0, 1)})
            print(f"[replay] {run_dir.name} 群 {d:02d}（{saved['round']} 回目の前）", flush=True)
            for note in notes:
                print(f"[replay]   {note}", flush=True)
    return records


def write_replay(records: list[dict[str, Any]], out_dir: Path) -> None:
    """読み直しの記録を replay.jsonl（すべて）と replay.csv（notes を 1 行ずつ、元の notes と並べる）に書く

    Args:
        records: replay_reflections の戻り値
        out_dir: 出力フォルダ
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "replay.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    rows = [{"run": r["run"], "group": r["group"], "round": r["round"], "which": which, "note_index": k, "note": note}
            for r in records
            for which, notes in (("original", r["original_notes"]), (r["prompt_variant"], r["notes"]))
            for k, note in enumerate(notes)]
    pd.DataFrame(rows).to_csv(out_dir / "replay.csv", index=False)


def build_parser() -> argparse.ArgumentParser:
    """CLI の引数。生成の設定の既定は llm_memory_trial と同じ"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, nargs="+", default=[5, 0], help="書く群の番号")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="新しく書く回の種（回の順）。--replay 以外では必須")
    ap.add_argument("--first-round", type=Path, default=None,
                    help="1 回目として読む llm_memory_trial（--personas）の出力フォルダ。省くと 1 回目も書く")
    ap.add_argument("--first-personas", type=Path, default=None,
                    help="1 回目を書くとき、人物像の一覧をこのフォルダ（同じ種・同じ設定の回）から読む。--first-round とは併用不可")
    ap.add_argument("--diary-format", choices=trial.DIARY_FORMATS, default="segments",
                    help="1 日の書き方。outline_first は 15 分刻みの 1 日の前に、その日の骨組みを書かせる")
    ap.add_argument("--N", type=int, default=100, help="1 回で群ごとに書く人数。振り返りの前に選び直す人数も同じ")
    ap.add_argument("--personas", type=int, default=20, help="1 回で群ごとに書かせる人物像の数")
    ap.add_argument("--top-k", type=int, default=6, help="メモリに挙げる個数")
    ap.add_argument("--min-gap", type=float, default=0.03, help="メモリに挙げる差・条件を付ける差の下限（割合）")
    ap.add_argument("--warmup", type=int, default=5, help="この人数まではメモリを渡さない")
    ap.add_argument("--person-lines", type=int, default=5, help="memory_person の日次の条件の数の上限")
    ap.add_argument("--max-tries", type=int, default=3, help="形式が正しくないときにやり直す回数の上限")
    ap.add_argument("--residual-top", type=int, default=15, help="振り返りに見せる時刻別の差のマス（活動 × 1 時間）の数")
    ap.add_argument("--participation-top", type=int, default=5, help="振り返りに見せる行動者率の差の活動の数")
    ap.add_argument("--max-notes", type=int, default=5, help="振り返りの notes の行数の上限")
    ap.add_argument("--reflection-prompt", choices=REFLECTION_PROMPTS, default="base",
                    help="振り返りのプロンプトの版。pool_gap_first は「候補全体にも無い差を先に書く」の 1 文を足す")
    ap.add_argument("--replay", type=Path, nargs="+", default=None,
                    help="生成せず、これらの回の振り返りの入力を --reflection-prompt の版で読み直させる。"
                         "出力は outputs/reflexion_replay/{tag}/")
    ap.add_argument("--swap-passes", type=int, default=3, help="選び直しの入れ替えの周の上限")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI 互換のサーバーの URL")
    ap.add_argument("--model-tag", default="dry", help="保存名に入れるモデルの呼び名（例 gemma4-12b）")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--extra-json", default="{}", help='リクエストに足す項目の JSON（例 \'{"top_k": 64}\'）')
    ap.add_argument("--tag", default="reflexion", help="保存名の末尾に付ける印")
    ap.add_argument("--dry-run", action="store_true", help="サーバーにつながず、偽の応答で回す")
    ap.add_argument("--resume", action="store_true", help="最後まで終わった回（done.txt がある回）は読むだけにする")
    return ap


def main() -> None:
    """CLI"""
    args = build_parser().parse_args()
    if args.replay is not None:
        rates20 = tg.load_rates20()

        def make_client(d: int) -> trial.Chat:
            if args.dry_run:
                return trial.FakeChat(rates20[d])
            return trial.ServerChat(args.base_url, args.model_tag, args.temperature, args.top_p, args.max_tokens,
                                    json.loads(args.extra_json))

        records = replay_reflections(args.replay, args.groups, make_client, args.reflection_prompt, args.max_tries,
                                     args.max_notes)
        out_dir = REPLAY_ROOT / args.tag
        write_replay(records, out_dir)
        print(f"[replay] {len(records)} 回 × 群を読み直した: {out_dir}", flush=True)
        return
    if not args.seeds:
        raise SystemExit("--seeds を指定する（--replay でないとき）")
    if args.personas < 1:
        raise SystemExit("--personas は 1 以上にする（人物像の一覧を直す試行なので）")
    dirs = run(args, OUT_ROOT)
    print(f"[reflexion] 全部終わった: {' → '.join(p.name for p in dirs)}", flush=True)


if __name__ == "__main__":
    main()
