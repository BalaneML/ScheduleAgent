"""
opro_trial.py
=============
群のメモリの文を、最適化役の LLM に点数を見ながら書き直させる試行（OPRO。docs/opro_memory_setup.md）

人物像つき memory_person（llm_memory_trial の --personas）を回ごとに書く。今の手順との違いは、群のメモリの文の出どころだけ。

    今の手順      memory_day_text：その回で書き終えた人と集計表の差から、コードが上位 top_k 個を選んで書く（1 人ごとに書き直す）
    この試行      2 回目から、回の前に最適化役が群の文（note）を 1 回書く。その回の N 人に同じ文を 1 人目から見せる
                  （generate_group の group_note）。1 人ぶんの条件・人物像・日記の種は今の手順のまま

最適化役に見せるのは次の 3 つ（optimizer_messages）。較正に使う 2 表の差だけで、R1〜R4 の判定・起床・就寝・系列の指標は見せない。

    1. これまでの群の文と点数    点数の悪い順に並べ、最も良い文を最後に置く（OPRO の原論文の並べ方）。1 回目は参考として、
                                 コードが書いたメモリ（その回の最後の人に見せた文）と点数を置く（load_history）
    2. 点数の決まり              時刻別 MAE と日次 MAE を N 人の床で割った 2 つの倍率の平均（round_score）。小さいほど良い
    3. 直前の回の差の全体        行動者率の表と、時刻別行動者率（1 時間平均）の調査の表・差の表（gap_tables_text）

最適化役は書く係と同じモデル。応答は reason（3 文以内）→ note（max_lines 行以内）の JSON で、reason は書く係に見せない。

1 回目は --first-round の既存の回（llm_memory_trial の --personas の出力）を読む。省くと、1 回目は今の手順（コードのメモリ）で書く。
種 s の回は、群の文のほかは llm_memory_trial の種 s の回と同じ（人物像の一覧・割り当て・日記の種・条件の乱数）。

    # サーバーなしの空回し（形式とループの確認）
    .venv/bin/python src/opro_trial.py --dry-run --groups 5 --N 10 --personas 4 --seeds 1 2 3 --tag opro_dry
    # 本番（M5）。2〜6 回目を種 43〜47 で順に書く
    .venv/bin/python src/opro_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 --personas 20 \\
        --first-round outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_persona \\
        --seeds 43 44 45 46 47 --extra-json '{"top_k": 64}' --tag opro
    # 途中で止まったら、同じコマンドに --resume を付けて回し直す（最後まで終わった回は読むだけ）

出力（回ごとに outputs/llm_memory_trial/llm_{model_tag}_N{N}_seed{s}_{tag}/）

    llm_memory_trial と同じファイル   args.json・group{d:02d}_memory_person.npz・.jsonl・group{d:02d}_personas.json・
                                     summary.csv・curve.csv・participation.csv。score_pools.py・pool_coverage.py がそのまま読める
    group{d:02d}_opro.json           2 回目から。最適化役に見せた履歴（history）と差の表（gap_text）、プロンプト（messages）、
                                     応答（content）、reason、note、書く係に見せた群の文（group_note）、この回の点数（score）
    done.txt                         この回が最後まで終わった印（--resume が見る）

```mermaid
flowchart TD
    prev["previous（前の回までのフォルダ）"] --> hist["load_history(previous, d, target, part)<br/>history"]
    prev --> last["np.load(previous[-1] の npz)<br/>X_last"]
    last --> gap["gap_tables_text(X_last, target, part, min_gap)<br/>gap_text"]
    hist --> msg["optimizer_messages(d, history, gap_text, n_people, max_lines)<br/>messages"]
    gap --> msg
    msg --> opt["write_note(client, messages, seed, max_tries, max_lines)<br/>reason・note"]
    opt --> mem["note_memory_text(note)<br/>group_note"]
    menu["trial.persona_menu(client, d, n_personas, seed, max_tries)<br/>personas"] --> gen
    mem --> gen["trial.generate_group(d, 'memory_person', ..., personas, group_note=group_note)<br/>X (N, 96)"]
    gen --> score["round_score(X, target, part)<br/>RoundScore"]
    gen -->|"round_dir を previous に足す"| prev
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
import llm_memory_trial as trial  # noqa: E402
import reflexion_trial as rf  # noqa: E402
import schedule_metrics as sm  # noqa: E402
import stula_targets as tg  # noqa: E402

OUT_ROOT = trial.OUT_ROOT
CONDITION = "memory_person"
DONE_FILE = "done.txt"
OPTIMIZER_MAX_TOKENS = 1500    # 最適化役の応答の上限（reason 3 文＋note 8 行で数百トークン）
SCORE_NOISE = 0.1              # 同じ文でも回ごとに点数が運で揺れる幅（今の手順の 6 回から式で計算。設定書の「点数の揺れ」）
PERSON_TEXT_START = "\n\nThis person ("   # jsonl の memory で、1 人ぶんの条件（trial.person_text）が始まる所

OPTIMIZER_SYSTEM_PROMPT = "\n".join([
    "You are an analyst. You improve a note that guides a model which writes one-day time-use diaries of people",
    "living in Japan, so that a group of diaries matches the official survey statistics",
    "(Survey on Time Use and Leisure Activities, Statistics Bureau of Japan).",
])
# 書く係に見せる群の文の見出し。後ろに note の行と trial.CLOSING_TEXT（今のメモリと同じ締めの 2 行）を付ける
NOTE_HEADER = ("NOTE ABOUT THIS GROUP. An analyst compared earlier diaries of this group with the official survey "
               "statistics and wrote this note. The same note is shown for every diary in this round:")


class RoundScore(NamedTuple):
    """1 回（N 人、選び直す前）の点数

    Attributes:
        rate_mae_pt: 時刻別行動者率の MAE（ポイント）
        part_mae_pt: 日次行動者率の MAE（ポイント）
        floor_rate_pt: 時刻別の床（N 人の標本誤差、sm.floor_mae_pt）
        floor_part_pt: 日次の床
        score: (rate_mae_pt / floor_rate_pt + part_mae_pt / floor_part_pt) / 2。小さいほど良い
    """
    rate_mae_pt: float
    part_mae_pt: float
    floor_rate_pt: float
    floor_part_pt: float
    score: float


def round_score(X: npt.NDArray[np.integer], target: npt.NDArray[np.float64],
                part: npt.NDArray[np.float64]) -> RoundScore:
    """1 回の N 人を、較正に使う 2 表で採点する。それぞれを N 人の床で割り、2 つの倍率を平均して点数にする

    Args:
        X: (N, 96) その回の 1 日
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値

    Returns:
        RoundScore（値は小数 4 桁に丸める）
    """
    rate = float(np.abs(sm.slot_rates(X) - target).mean() * 100)
    day = float(np.abs(sm.participation(X) - part).mean() * 100)
    floor_rate, floor_day = sm.floor_mae_pt(target, len(X)), sm.floor_mae_pt(part, len(X))
    score = (rate / floor_rate + day / floor_day) / 2
    return RoundScore(round(rate, 4), round(day, 4), round(floor_rate, 4), round(floor_day, 4), round(score, 4))


def hour_table(values: npt.NDArray[np.float64], blank_below: float | None = None) -> list[str]:
    """(20, 24) の値（ポイント）を、活動ごとに 1 行の表にする。列は 04 時台から 03 時台まで

    Args:
        values: (20, 24) 活動 × 1 時間の値（ポイント）
        blank_below: None でなければ、絶対値がこれより小さいマスを「.」にし、ほかは符号つきで書く

    Returns:
        見出しの行と 20 行
    """
    hours = " ".join(f"{trial.clock_hour(h):>3d}" for h in range(24))
    lines = [f"Hour starting at: {hours}"]
    for k, name in enumerate(trial.ACTIVITY_NAMES):
        cells: list[str] = []
        for v in values[k]:
            if blank_below is None:
                cells.append(f"{v:3.0f}")
            else:
                cells.append(f"{'.':>3}" if abs(v) < blank_below else f"{v:+3.0f}")
        lines.append(f"{name}: {' '.join(cells)}")
    return lines


def gap_tables_text(X: npt.NDArray[np.integer], target: npt.NDArray[np.float64], part: npt.NDArray[np.float64],
                    min_gap: float) -> str:
    """直前の回の N 人と集計表の差の全体を、英語の表 3 つにする（最適化役に見せる）

    1. 行動者率：20 活動の調査・日記・差
    2. 時刻別行動者率の調査の値（1 時間平均、%）
    3. 日記 − 調査（1 時間平均、ポイント）。差が min_gap 未満のマスは「.」

    Args:
        X: (N, 96) 直前の回の 1 日
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値
        min_gap: 差の表で「.」にする差の上限（割合。0.03 は 3 ポイント）

    Returns:
        英語の文章
    """
    have_part = sm.participation(X)
    want_h, have_h = trial.hourly_mean(target) * 100, trial.hourly_mean(sm.slot_rates(X)) * 100
    lines = ["Share of people who do the activity at some time in the day:"]
    lines += [f"- {name}: survey {part[k]:.0%}, diaries {have_part[k]:.0%}, "
              f"difference {(have_part[k] - part[k]) * 100:+.0f} points" for k, name in enumerate(trial.ACTIVITY_NAMES)]
    lines += ["", "Share of people doing each activity in each hour, survey (%, average over the hour):"]
    lines += hour_table(want_h)
    lines += ["", f"Diaries minus survey in each hour (percentage points; '.' means a difference smaller than "
                  f"{min_gap * 100:.0f}):"]
    lines += hour_table(have_h - want_h, blank_below=min_gap * 100)
    return "\n".join(lines)


def reference_memory(run_dir: Path, d: int) -> str:
    """1 回目（コードのメモリの回）の最後の人に見せた群のメモリ。1 人ぶんの条件の文は外す"""
    lines = (run_dir / f"group{d:02d}_{CONDITION}.jsonl").read_text(encoding="utf-8").splitlines()
    memory = str(json.loads(lines[-1])["memory"])
    return memory.split(PERSON_TEXT_START)[0]


def load_history(previous: list[Path], d: int, target: npt.NDArray[np.float64],
                 part: npt.NDArray[np.float64]) -> list[dict[str, Any]]:
    """前の回までの群の文と点数を読む。1 回目は参考（コードのメモリ）として、最後の人に見せた文を添える

    Args:
        previous: 前の回までのフォルダ（1 回目から順に）
        d: 群の番号
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値

    Returns:
        回ごとの {"round", "source", "kind"（"reference" か "note"）, "note", "example_memory", RoundScore の各値}。回の順
    """
    history: list[dict[str, Any]] = []
    for round_no, run_dir in enumerate(previous, start=1):
        X = np.load(run_dir / f"group{d:02d}_{CONDITION}.npz")["X"]
        score = round_score(X, target, part)
        path = run_dir / f"group{d:02d}_opro.json"
        if path.is_file():
            note = [str(line) for line in json.loads(path.read_text(encoding="utf-8"))["note"]]
            entry: dict[str, Any] = {"kind": "note", "note": note, "example_memory": ""}
        elif round_no == 1:
            entry = {"kind": "reference", "note": None, "example_memory": reference_memory(run_dir, d)}
        else:
            raise ValueError(f"{run_dir.name}: 2 回目以降なのに group{d:02d}_opro.json が無い")
        history.append({"round": round_no, "source": run_dir.name, **entry, **score._asdict()})
    return history


def history_lines(history: list[dict[str, Any]]) -> list[str]:
    """履歴を点数の悪い順に並べ、最も良い文を最後に置いた行にする（OPRO の原論文の並べ方）"""
    lines: list[str] = []
    for h in sorted(history, key=lambda h: -h["score"]):
        if h["kind"] == "reference":
            lines += [f"Round {h['round']} (reference, no fixed note): the writer was shown a memory written by code. "
                      "It listed the largest differences of the diaries written so far and was updated after every "
                      "diary. The memory shown before the last diary was:",
                      "<<<", h["example_memory"], ">>>"]
        else:
            lines += [f"Round {h['round']} note:", "<<<", *[f"- {line}" for line in h["note"]], ">>>"]
        lines += [f"Score {h['score']:.2f} (hourly error {h['rate_mae_pt'] / h['floor_rate_pt']:.2f} times the chance "
                  f"level, daily error {h['part_mae_pt'] / h['floor_part_pt']:.2f} times the chance level)", ""]
    return lines


def optimizer_messages(d: int, history: list[dict[str, Any]], gap_text: str, n_people: int,
                       max_lines: int) -> list[dict[str, str]]:
    """最適化役のプロンプト（英語）。課題 → 点数の決まり → これまでの文と点数 → 直前の回の差 → 依頼の順

    Args:
        d: 群の番号
        history: load_history の戻り値（1 件以上）
        gap_text: 直前の回の差の表（gap_tables_text）
        n_people: 1 回で書く人数 N
        max_lines: note の行数の上限

    Returns:
        system と user のメッセージ
    """
    latest = max(h["round"] for h in history)
    user = ["Task",
            f"A writer model writes {n_people} one-day diaries, one diary at a time, for people who are "
            f"{trial.group_text(d)}.",
            "Each diary covers a weekday from 04:00 to 04:00 in 15-minute units, with one of 20 kinds of activities "
            "at every moment.",
            "For each diary, the writer also gets a short description of that individual and, for most diaries, "
            "a few conditions for that individual.",
            f"Before every diary, the writer reads a note about the group. The same note is shown for all {n_people} "
            "diaries of a round, and each writer reads it while writing one person only.",
            f"Your job: write the note for the next round, so that the {n_people} diaries as a whole match the official "
            "survey statistics more closely.",
            "",
            "Score",
            f"After each round, the {n_people} diaries are compared with the survey in two tables: the share of people "
            "doing each activity in each 15-minute slot (hourly error), and the share of people who do each activity "
            "at some time in the day (daily error).",
            f"Each error is divided by the error expected from chance alone for {n_people} people, so 1.0 is as close "
            "as chance allows. The score is the average of the two. Lower is better.",
            f"The score of the same note varies by about {SCORE_NOISE:.1f} from round to round by chance.",
            "",
            "Notes used so far and their scores, from the worst score to the best",
            *history_lines(history),
            f"Latest round (round {latest}) compared with the survey",
            gap_text,
            "",
            "Write a new note for the next round. It should differ from the notes above and get a lower score than "
            "all of them.",
            "The note is read before each single diary, so describe which kinds of days and activities should become "
            "more common or less common in the group, and when. A note that makes every person do the same thing "
            "moves the whole group too far.",
            f'First write "reason": at most 3 sentences on what the scores and the differences show. Then write '
            f'"note": at most {max_lines} lines.',
            "",
            'Output format: a JSON object with "reason" (a string) and "note" (a list of strings).']
    return [{"role": "system", "content": OPTIMIZER_SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(user)}]


def note_schema(max_lines: int) -> dict[str, Any]:
    """最適化役の出力の型。reason を先に、note（1〜max_lines 行）を後に書かせる"""
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "note": {"type": "array", "minItems": 1, "maxItems": max_lines, "items": {"type": "string"}},
        },
        "required": ["reason", "note"],
        "additionalProperties": False,
    }


def write_note(client: trial.Chat, messages: list[dict[str, str]], seed: int, max_tries: int,
               max_lines: int) -> tuple[str, list[str], str, dict[str, Any]]:
    """最適化役に次の回の群の文を書かせる（群ごとに 1 回）

    Args:
        client: LLM への問い合わせ（日記を書く係と同じモデル）
        messages: optimizer_messages の戻り値
        seed: これから書く回の種。try 回目は seed · 100000 + 99980 + try を使う（日記・人物像の一覧の種と重ならない）
        max_tries: 形式が正しくないときにやり直す回数の上限
        max_lines: note の行数の上限

    Returns:
        (reason, note の行, 採用した応答の本文, 付随する情報（トークン数・時間）)。note の行頭の「- 」は外す
    """
    problem = ""
    for tries in range(max_tries):
        content, meta = client.chat(messages, seed * 100000 + 99980 + tries, schema=note_schema(max_lines),
                                 max_tokens=OPTIMIZER_MAX_TOKENS)
        try:
            reply = json.loads(content)
            reason = str(reply["reason"]).strip()
            note = [str(line).strip().removeprefix("- ").strip() for line in reply["note"]]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            problem = f"形式が違う（{e}）"
            continue
        note = [line for line in note if line]
        if 1 <= len(note) <= max_lines:
            return reason, note, content, meta
        problem = f"note が {len(note)} 行"
    raise RuntimeError(f"最適化役: {max_tries} 回やり直しても形式が直らない（{problem}）")


def note_memory_text(note: list[str]) -> str:
    """書く係に見せる群の文。見出し（NOTE_HEADER）＋ note の行 ＋ 今のメモリと同じ締めの 2 行（trial.CLOSING_TEXT）"""
    return "\n".join([NOTE_HEADER, *[f"- {line}" for line in note], *trial.CLOSING_TEXT])


def check_first_round(first_round: Path, args: argparse.Namespace) -> None:
    """1 回目（--first-round）の args.json が、この試行と同じ設定かを確かめる。違えば止める

    そろえる設定は reflexion_trial と同じ（rf.SAME_AS_FIRST_ROUND と条件）。1 日の書き方は segments であること。
    """
    saved = json.loads((first_round / "args.json").read_text(encoding="utf-8"))
    differ = rf.settings_differ(saved, args)
    if saved.get("diary_format", "segments") != "segments":
        differ["diary_format"] = (saved.get("diary_format"), "segments")
    if differ:
        raise SystemExit(f"--first-round（{first_round.name}）と設定が違う（1 回目の値, 今の値）: {differ}")


def optimize_group(args: argparse.Namespace, round_no: int, seed: int, d: int, previous: list[Path],
                   client: trial.Chat, target: npt.NDArray[np.float64],
                   part: npt.NDArray[np.float64]) -> dict[str, Any]:
    """前の回までの履歴と直前の回の差を最適化役に読ませ、この回の群の文を書かせる（2 回目から、群ごとに 1 回）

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
        opro.json の中身（この回の点数 score はまだ無い）
    """
    t0 = time.time()
    history = load_history(previous, d, target, part)
    X_last = np.load(previous[-1] / f"group{d:02d}_{CONDITION}.npz")["X"]
    gap_text = gap_tables_text(X_last, target, part, args.min_gap)
    messages = optimizer_messages(d, history, gap_text, args.N, args.max_lines)
    reason, note, content, meta = write_note(client, messages, seed, args.max_tries, args.max_lines)
    best = min(history, key=lambda h: h["score"])
    print(f"[opro] 群 {d:02d} {round_no} 回目の前：これまでの最良は {best['round']} 回目の点数 {best['score']:.3f}"
          f"（直前 {history[-1]['score']:.3f}）", flush=True)
    print(f"[opro] 群 {d:02d} reason: {reason}", flush=True)
    for line in note:
        print(f"[opro] 群 {d:02d} note: {line}", flush=True)
    return {"group": d, "round": round_no, "seed": seed, "previous_rounds": [p.name for p in previous],
            "history": history, "gap_text": gap_text, "messages": messages, "content": content, "reason": reason,
            "note": note, "group_note": note_memory_text(note), "optimizer_meta": meta,
            "seconds_optimizer": round(time.time() - t0, 1)}


def run_round(args: argparse.Namespace, round_dir: Path, round_no: int, seed: int, previous: list[Path],
              rates20: npt.NDArray[np.float64], part20: npt.NDArray[np.float64]) -> None:
    """1 回ぶん（全群）を書き、round_dir に出力する。前の回が無ければ、今の手順（コードのメモリ）で書く

    Args:
        args: build_parser() の引数
        round_dir: この回の出力フォルダ（空であること）
        round_no: この回の番号（1 回目が 1）
        seed: この回の種
        previous: 前の回までのフォルダ（1 回目なら空）
        rates20: (28, 20, 96) 時刻別行動者率の公表値
        part20: (28, 20) 行動者率の公表値
    """
    round_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (round_dir / "args.json").write_text(json.dumps(
        {**settings, "seed": seed, "round": round_no, "conditions": [CONDITION], "diary_format": "segments",
         "previous_rounds": [p.name for p in previous], "system_prompt": trial.SYSTEM_PROMPT,
         "persona_system_prompt": trial.PERSONA_SYSTEM_PROMPT, "optimizer_system_prompt": OPTIMIZER_SYSTEM_PROMPT},
        indent=2, ensure_ascii=False), encoding="utf-8")
    summary: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    for d in args.groups:
        target, part = rates20[d], part20[d]
        client: trial.Chat = trial.FakeChat(target) if args.dry_run else trial.ServerChat(
            args.base_url, args.model_tag, args.temperature, args.top_p, args.max_tokens, json.loads(args.extra_json))
        record = optimize_group(args, round_no, seed, d, previous, client, target, part) if previous else None
        group_note = record["group_note"] if record else ""
        personas, content = trial.persona_menu(client, d, args.personas, seed, args.max_tries)
        (round_dir / f"group{d:02d}_personas.json").write_text(json.dumps(
            {"group": d, "personas": personas, "messages": trial.persona_menu_messages(d, args.personas),
             "content": content}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[opro] 群 {d:02d} {round_no} 回目（種 {seed}）の人物像 {len(personas)} 人: {personas[0][:80]} ...", flush=True)
        t0 = time.time()
        X, conditions = trial.generate_group(d, CONDITION, args.N, target, part, client, seed, args.top_k, args.min_gap,
                                             args.warmup, args.max_tries, round_dir / f"group{d:02d}_{CONDITION}.jsonl",
                                             args.person_lines, "", personas, "segments", group_note)
        np.savez_compressed(round_dir / f"group{d:02d}_{CONDITION}.npz", X=X)
        score = round_score(X, target, part)
        if record is not None:
            record["score"] = score._asdict()
            (round_dir / f"group{d:02d}_opro.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
        print(f"[opro] 群 {d:02d} {round_no} 回目の点数 {score.score:.3f}（時刻別 {score.rate_mae_pt:.3f}・"
              f"日次 {score.part_mae_pt:.3f}）", flush=True)
        row, curve_rows, part_rows = trial.group_tables(round_dir.name, d, CONDITION, X, conditions, target, part,
                                                        False, args.personas, (time.time() - t0) / 60)
        summary.append(row)
        curves += curve_rows
        parts += part_rows
        trial.write_tables(round_dir, summary, curves, parts)
    (round_dir / DONE_FILE).write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).drop(columns=["stem"]).round(3).to_string(index=False), flush=True)
    print(f"[opro] {round_no} 回目を書いた: {round_dir}", flush=True)


def run(args: argparse.Namespace, out_root: Path) -> list[Path]:
    """回を順に書く。1 回 = 群ごとに（最適化役が群の文を書く →）人物像の一覧 → memory_person で N 人

    Args:
        args: build_parser() の引数
        out_root: 回のフォルダを作る場所（本番は OUT_ROOT）

    Returns:
        1 回目から最後の回までのフォルダ（--first-round を含む）
    """
    if args.personas <= 0:
        raise SystemExit("--personas は 1 以上（今の手順は人物像つき memory_person）")
    rates20, part20 = tg.load_rates20(), tg.load_participation20()
    previous: list[Path] = []
    if args.first_round is not None:
        check_first_round(args.first_round, args)
        previous.append(args.first_round)
    for seed in args.seeds:
        round_no = len(previous) + 1
        round_dir = out_root / f"llm_{args.model_tag}_N{args.N}_seed{seed}_{args.tag}"
        if args.resume and (round_dir / DONE_FILE).is_file():
            saved = json.loads((round_dir / "args.json").read_text(encoding="utf-8"))
            if saved["previous_rounds"] != [p.name for p in previous] or saved["groups"] != args.groups:
                raise SystemExit(f"{round_dir.name} は前の回か群が今と違う（{saved['previous_rounds']}・{saved['groups']}）")
            if saved.get("max_lines") != args.max_lines:
                raise SystemExit(f"{round_dir.name} は note の行数の上限が今と違う（{saved.get('max_lines')}・{args.max_lines}）")
            print(f"[opro] {round_no} 回目（種 {seed}）は終わっている。読むだけにする: {round_dir.name}", flush=True)
        else:
            if round_dir.exists() and any(round_dir.iterdir()):
                raise SystemExit(f"{round_dir} に出力がある（取り違え防止）。終わった回なら --resume を付ける。"
                                 "途中で止まった回なら、フォルダを消してから --resume で回し直す")
            run_round(args, round_dir, round_no, seed, previous, rates20, part20)
        previous.append(round_dir)
    return previous


def build_parser() -> argparse.ArgumentParser:
    """CLI の引数。日記を書く設定の名前と既定値は llm_memory_trial と同じ"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, nargs="+", default=[5, 0], help="生成する群の番号")
    ap.add_argument("--N", type=int, default=100, help="1 回・1 群あたりの人数")
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="回ごとの種（この順に書く）")
    ap.add_argument("--first-round", type=Path, default=None,
                    help="1 回目として読む既存の回のフォルダ（llm_memory_trial の --personas の出力）")
    ap.add_argument("--personas", type=int, default=20, help="群ごとに LLM に書かせる人物像の数")
    ap.add_argument("--max-lines", type=int, default=8, help="最適化役の note の行数の上限")
    ap.add_argument("--top-k", type=int, default=6, help="1 回目（コードのメモリ）に挙げる個数。1 回目とそろえる")
    ap.add_argument("--min-gap", type=float, default=0.03,
                    help="条件を付ける差・差の表で「.」にする差の下限（割合）")
    ap.add_argument("--warmup", type=int, default=5, help="この人数までは 1 人ぶんの条件を付けない")
    ap.add_argument("--person-lines", type=int, default=5, help="memory_person の日次の条件の数の上限")
    ap.add_argument("--max-tries", type=int, default=3, help="形式が正しくないときにやり直す回数の上限")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI 互換のサーバーの URL")
    ap.add_argument("--model-tag", default="dry", help="保存名に入れるモデルの呼び名（例 gemma4-12b）")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--extra-json", default="{}", help='リクエストに足す項目の JSON（例 \'{"top_k": 64}\'）')
    ap.add_argument("--tag", default="opro", help="保存名の末尾に付ける印")
    ap.add_argument("--resume", action="store_true", help="最後まで終わった回（done.txt がある）は読むだけにする")
    ap.add_argument("--dry-run", action="store_true", help="サーバーにつながず、偽の応答で回す")
    return ap


def main() -> None:
    """CLI"""
    run(build_parser().parse_args(), OUT_ROOT)


if __name__ == "__main__":
    main()
