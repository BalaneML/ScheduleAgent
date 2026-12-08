"""
llm_memory_trial.py
===================
LLM が 1 人ずつ活動スケジュールを書き、生成済みの集計と集計表の差をメモリとして次の人に渡す試行

書いた活動スケジュールは確定で、後から直さない（足すだけ）。メモリは 1 人足すごとに作り直す。
LLM には OpenAI 互換の API（llama.cpp の llama-server など）でつなぐ。プロンプトは英語。

    条件 none           メモリなし。毎回同じプロンプトで 1 人ぶん書く
    条件 memory         時刻別行動者率の差が大きい箇所を、不足・超過それぞれ上位 top_k 個だけ文にして渡す（11/17 の版）
    条件 memory_day     日次行動者率の差（不足・超過それぞれ上位 top_k 個）と、差が大きい時間帯の
                        「多すぎる活動・足りない活動」の組（上位 top_k 時間）を渡す。集団の数字だけ
    条件 memory_person  memory_day に「この人の条件」を足す。日次の条件は最大 person_lines 行、時刻の組は 1 行

--show-rates-first を付けると、どの条件でも 1 人目から毎回、その群の時刻別行動者率の要点（rates_first_text：1 時間ごとに
rates_first_min_share 以上の活動と割合）をプロンプトに載せる。メモリ（生成済みとの差）と違い、表の値そのものを最初から見せる。

--personas N を付けると、群ごとに 1 回だけ LLM に「平日の過ごし方が互いに違う N 人の人物像」を書かせ（persona_menu）、
1 人ずつ日記のプロンプトに 1 つ添える。割り当ては人物像を 1 周ずつ並べ替えてつなぐ（persona_order）。人物像の一覧も
LLM が書くので、人が書いた知識は入らない。割合は後の選び直し（pool_coverage）が決めるので、人物像は候補の型を広げる役だけを持つ。
persona_menu の hint は、振り返りの試行（reflexion_trial）が人物像の一覧のプロンプトに足す文。空なら --personas の回と同じ文になる。

--diary-format outline_first を付けると、15 分刻みの 1 日（segments）の前に、その日の大きな塊（outline：数語の説明と終わりの
時刻の並び）を同じ応答の中で書かせる（docs/outline_first_setup.md）。骨組みの項目は決めず、ルール（R1〜R4）も見せない。
採点に使うのは segments だけで、outline は jsonl に残す。既定の segments なら今までと一字一句同じプロンプトと出力の型になる。

generate_group の group_note は、最適化役の LLM が回の前に書いた群の文（opro_trial、docs/opro_memory_setup.md）。
memory_person で memory_day_text の代わりに 1 人目から見せる。CLI からは使わず、opro_trial だけが渡す。

--prompt-style xml を付けると、どのプロンプトも同じ文のまま役割ごとの XML タグで囲む（docs/xml_react_setup.md）。
日記の system は <role>・<rules>（中に <activities>）・<output_format>、user は <instruction>・<person>・<persona>・
<memory>（中に <participation_gap>・<hourly_gap>）・<conditions>、人物像の一覧は <role>・<instruction>・<output_format>。

--react-checks K（K > 0）を付けると、warmup の後の人を ReAct で書く（react_diary）。1 回の応答は thought → action → segments で、
action が check なら、道具 table_gap（table_gap_text：下書きを足したときの集計表との差）の答えを <observation> で返して
書き直させる。1 回目は必ず check にし、確かめるのは 1 人 K 回までで、確定した segments だけを採る。下書き・thought・observation は jsonl の react_steps に残す。
--react-hint boundary を足すと、<tool> の最後に「近くの活動の始まり・終わりを動かして直す」1 文を足す（docs/xml_react_boundary_setup.md）。
--tot-branches K（K ≥ 2）を足すと、ReAct の 1 回目だけ同じ会話から K 本の下書きを別の種（branch_seed）で書かせ、
draft_distance（道具が返す「with your draft」の距離）が最小の 1 本で会話を続ける（ToT、docs/xml_react_tot_setup.md）。
枝 0 の種は今までの 1 回目と同じ。枝はすべて jsonl の react_steps[0]["branches"] に残す。

--parallel-groups K を付けると、群を K 本ずつ同時に回す（run_one_group を群ごとに 1 スレッド）。群の中は今までどおり 1 人ずつ順に書く。
llama-server は -np（スロット数）を K 以上にして立てる。種を並べて回すのは run_seeds.py の役目で、そちらが K を決めて渡す。
--personas-from DIR [DIR ...] を付けると、人物像を LLM に書かせず、group{d:02d}_personas.json がある最初の DIR の一覧を
そのまま使う（personas_dir）。群ごとに相手の回のフォルダが違うときは、フォルダを並べて渡す。
並列に回すと同じ種でも応答が一字一句同じになる保証がないので、比べる相手の回と人物像の一覧をそろえるときに使う。

「この人の条件」の引き方（person_conditions）: 活動 k ごとに、残りの人数で調査の値に届くのに要る実施率
q_k = (t_k·N − H_k)/(N − n) を出し、条件を付けなかった人での実施率 b_k と比べる。q_k < b_k なら確率
1 − q_k/b_k で「k をしない」、q_k > b_k なら確率 (q_k − b_k)/(1 − b_k) で「k をする」と書く。

    # サーバーなしの空回し（形式とループの確認）
    .venv/bin/python src/llm_memory_trial.py --dry-run --groups 5 --N 10 --tag dry
    # サーバーにつなぐ
    .venv/bin/python src/llm_memory_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 \\
        --conditions memory_day memory_person --tag v2
    # 人物像を群ごとに 20 人ぶん書かせ、1 人に 1 つ添える
    .venv/bin/python src/llm_memory_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 \\
        --conditions none memory_person --personas 20 --tag persona
    # 群 10・26 を同時に回し、人物像は種 42 の X の回のものを使う（llama-server は -np 2 以上）
    .venv/bin/python src/llm_memory_trial.py --model-tag gemma4-12b --groups 10 26 --conditions memory_person \\
        --N 100 --personas 20 --prompt-style xml --parallel-groups 2 \\
        --personas-from outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_persona_xml --tag persona_xml_np

出力（outputs/llm_memory_trial/{stem}/。stem は run_stem(model_tag, N, seed, tag)）

    group{d:02d}_{condition}.npz     X (N, 96) int8。20 分類・04:00 起点（DomainTransfer_trial の SA の best_X と同じ並び）
    group{d:02d}_{condition}.jsonl   1 人 1 行。メモリ・応答・所要時間・この人の条件（conditions）・時刻別行動者率初回から見せをしたか・
                                     添えた人物像（persona、persona_index。添えないときは空文字と −1）・
                                     1 日の書き方（diary_format）と骨組み（outline。segments のときは null）・
                                     プロンプトの区切り方（prompt_style）・ReAct の応答ごとの記録（react_steps。使わない人は空）
    group{d:02d}_rates_first.txt     --show-rates-first のとき、LLM に見せた時刻別行動者率初回から見せの文そのもの
    group{d:02d}_personas.json       --personas のとき、LLM が書いた人物像の一覧と、そのときの応答そのもの。
                                     --personas-from のときは写し元の中身に、写し元のパス（copied_from）を足したもの
    summary.csv                      群 × 条件ごとの指標（較正に使う 2 表、系列、条件に従った割合）。並びは --groups の順 × --conditions の順
    curve.csv                        n 人目までの時刻別行動者率の誤差
    participation.csv                日次行動者率（公表値と生成物）

評価だけに残す表（平均起床・就寝時刻）と R1〜R4 の違反は、src/score_pools.py でまとめて採点する。

```mermaid
flowchart LR
    T["tg.load_rates20()[d]<br/>target (20, 96)"] --> M1["memory_text(X_done, target, top_k, min_gap)<br/>条件 memory"]
    PART["tg.load_participation20()[d]<br/>part (20,)"] --> MD["memory_day_text(X_done, target, part, top_k, min_gap)<br/>条件 memory_day・memory_person"]
    T --> MD
    PART --> PC["person_conditions(X_done, target, part, n_people, told, u, person_lines, min_gap)<br/>conds"]
    PC --> PT["person_text(conds)<br/>条件 memory_person"]
    M1 --> P["build_messages(d, memory, rates_first, persona, diary_format, prompt_style, tool)<br/>system = diary_system_prompt(diary_format, prompt_style)"]
    MD --> P
    GN["group_note（opro_trial が渡す群の文）<br/>空でなければ MD の代わり"] -.-> P
    PT --> P
    PR["rates_first_text(target, rates_first_min_share)<br/>rates_first（--show-rates-first、1 人目から毎回）"] --> P
    T --> PR
    PM["persona_menu(client, d, n_personas, seed, max_tries, hint)<br/>personas（--personas、群ごとに 1 回）"] --> PO["persona_order(n_people, len(personas), seed, d)<br/>i 人目の persona"]
    PO --> P
    P --> L["client.chat(messages, seed, schema=diary_schema(diary_format))<br/>content"]
    L --> S["segments_to_slots(segments)<br/>row (96,)。outline は jsonl に残すだけ"]
    P -->|"react_checks > 0 かつ i ≥ warmup"| RD["react_diary(client, messages, X_done, target, part, seed, i, top_k, min_gap, react_checks, max_tries, tot_branches)<br/>1 回目は tot_branches 本 → draft_distance(X_done, target, row) が最小の枝<br/>check → table_gap_text(X_done, target, part, row, top_k, min_gap) → 書き直し"]
    RD --> S
    S --> X["X_done に row を足す（確定）"]
    X --> M1
    X --> MD
    X --> PC
    X --> E["evaluate(X, target, part)<br/>follow_rates(X, conditions)"]
```

1 つの種の回の流れ（run_trial）。群ごとのスレッドは乱数も出力ファイルも別で、表だけを TableWriter が lock の中で書く。

```mermaid
flowchart LR
    A["parse_args(argv)<br/>args"] --> R["run_trial(args)<br/>stem = run_stem(model_tag, N, seed, tag)"]
    R --> POOL["ThreadPoolExecutor(max_workers=min(parallel_groups, len(groups)))"]
    POOL --> G["run_one_group(d, args, stem, out_dir, target, part, writer)<br/>群ごとに 1 スレッド"]
    G --> PM["persona_menu(client, d, ...)<br/>または load_personas(personas_dir(personas_from, d), d, personas)"]
    PM --> GG["generate_group(d, condition, N, target, part, client, seed, ...)<br/>X (N, 96)"]
    GG --> GT["group_tables(stem, d, condition, X, conditions, ...)<br/>row, curve_rows, part_rows"]
    GT --> W["writer.add(d, condition, row, curve_rows, part_rows)<br/>TableWriter → write_tables"]
```

★較正に使うのは時刻別行動者率と日次行動者率（第70-3表）。条件 memory だけは 11/17 の版のまま、時刻別だけを見る。
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stula_targets as tg  # noqa: E402
from schedule_metrics import error_curve, evaluate, follow_rates, participation, slot_rates  # noqa: E402

OUT_ROOT = tg.REPO_ROOT / "outputs" / "llm_memory_trial"

SLOT_MIN = 15                 # 1 スロットの長さ（分）
DAY_MIN = 24 * 60
ORIGIN_MIN = 4 * 60           # スロット 0 は 04:00〜04:15（parse_timeband.py の回転と同じ）
SLOTS_PER_HOUR = 60 // SLOT_MIN
CONDITIONS = ("none", "memory", "memory_day", "memory_person")

# 社会生活基本調査 2021 調査票 A（英語版）の「Kind of activities」の表記。並びは活動コード 1〜20
ACTIVITY_NAMES: list[str] = [
    "Sleep",
    "Personal care",
    "Meals",
    "Commuting to and from school or work",
    "Work",
    "Schoolwork",
    "Housework",
    "Caring or nursing",
    "Child care",
    "Shopping",
    "Moving (excluding commuting)",
    "Watching TV, listening to the radio, reading newspapers or magazines",
    "Rest and relaxation",
    "Learning, self-education, and training (except for school work)",
    "Hobbies and amusements",
    "Sports",
    "Volunteer and social activities",
    "Social life",
    "Medical examination or treatment",
    "Other activities",
]
ACTIVITY_CODE: dict[str, int] = {name: k for k, name in enumerate(ACTIVITY_NAMES)}

# LLM の出力の型。区間の終わりの時刻だけを書かせるので、すき間と重なりは構成上できない
DIARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "minItems": 3,
            "maxItems": 48,
            "items": {
                "type": "object",
                "properties": {
                    "activity": {"type": "string", "enum": ACTIVITY_NAMES},
                    "end": {"type": "string", "pattern": "^([01][0-9]|2[0-3]):(00|15|30|45)$"},
                },
                "required": ["activity", "end"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["segments"],
    "additionalProperties": False,
}

# 日記の system プロンプトの部品。plain は空行でつなぎ（SYSTEM_PROMPT、今までと一字一句同じ）、xml はタグで囲む
# （diary_system_prompt、docs/xml_react_setup.md）。xml でも文は変えない
SYSTEM_ROLE_LINES = [
    "You write realistic one-day time-use diaries of people living in Japan, in the format of the",
    "Survey on Time Use and Leisure Activities (Statistics Bureau of Japan, Questionnaire A).",
]
SYSTEM_RULE_HEAD_LINES = [
    "Rules of the diary:",
    "- The diary covers 24 hours, from 04:00 to 04:00 the next morning, in 15-minute units.",
    "- At every moment the person does exactly one activity (the main one), chosen from these 20 kinds of activities:",
]
SYSTEM_ACTIVITY_LINES = [f"  {k + 1}. {name}" for k, name in enumerate(ACTIVITY_NAMES)]
SYSTEM_RULE_TAIL_LINES = [
    "- 'Commuting to and from school or work' is only the trip between home and the workplace or school.",
    "  Any other trip is 'Moving (excluding commuting)'.",
    "- Travel during work and work brought home are 'Work'.",
    "- Washing, bathing, using the toilet, dressing and grooming are 'Personal care'.",
    "- Dropping off or picking up family members is 'Housework'. Shopping is its own activity.",
    "- Naps and snacks are 'Rest and relaxation'.",
]
SEGMENTS_FORMAT_LINE = 'Output format: a JSON object with a list named "segments".'
SYSTEM_FORMAT_LINES = [
    SEGMENTS_FORMAT_LINE,
    "- Each segment has \"activity\" (one of the 20 names, spelled exactly) and \"end\" (the time the activity ends).",
    "- Times are HH:MM on a 24-hour clock. Times after midnight are written 00:00, 00:15, ..., 04:00.",
    "- The first segment starts at 04:00. Each segment starts when the previous one ends.",
    "- The last segment must end at 04:00.",
]
SYSTEM_PROMPT = "\n".join(SYSTEM_ROLE_LINES + [""] + SYSTEM_RULE_HEAD_LINES + SYSTEM_ACTIVITY_LINES
                          + SYSTEM_RULE_TAIL_LINES + [""] + SYSTEM_FORMAT_LINES)

# プロンプトの区切り方（--prompt-style）。plain は今までの文、xml は同じ文を役割ごとの XML タグで囲む
PROMPT_STYLES = ("plain", "xml")


def xml_block(tag: str, body: str) -> str:
    """文を XML タグで囲む（開きタグと閉じタグはそれぞれ 1 行）

    Args:
        tag: タグの名前（例 "memory"）
        body: 中身の文。複数行でよい

    Returns:
        "<tag>\\nbody\\n</tag>"
    """
    return f"<{tag}>\n{body}\n</{tag}>"


def check_prompt_style(prompt_style: str) -> None:
    """prompt_style が PROMPT_STYLES のどれかでなければ止める"""
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"prompt_style は {PROMPT_STYLES} のどれか（{prompt_style}）")

# 1 日の書き方（--diary-format）。segments は今までの形。outline_first は、15 分刻みの 1 日（segments）の前に、
# その日の大きな塊（outline）を LLM 自身に書かせる（docs/outline_first_setup.md）。骨組みの項目は決めない：
# 「起床・仕事の始終・就寝」のような項目を置くと、「仕事は 1 塊」のような R1〜R4 の中身を型で教えることになる
DIARY_FORMATS = ("segments", "outline_first")
# outline_first では、SYSTEM_PROMPT の SEGMENTS_FORMAT_LINE の 1 行をこの 5 行に差し替える（後ろの segments の説明はそのまま）。
# 設定書の案から 2 点変えた（docs/outline_first_setup.md の「実装で決めた細部」）:
#   - 骨組みの時刻を segments と同じ「終わりの時刻」にした（「始まりの時刻」では 04:00 で終われない応答が出た）
#   - 案の「the diary in 15-minute detail」をやめた（LLM が 15 分ごとに 1 区間と読み、区間の上限 48 個に当たった）
OUTLINE_FORMAT_LINES = [
    'Output format: a JSON object with "outline" first and then "segments".',
    "- \"outline\": the main parts of this person's day in order, 3 to 10 parts. Each part has \"part\" (a few words)",
    '  and "end" (HH:MM, the time the part ends). The first part starts at 04:00 and the last part ends at 04:00.',
    '- "segments": the diary, following the outline. Each segment is one activity until the activity changes,',
    "  so a segment can last many 15-minute units.",
]
# outline_first の出力の型。llama.cpp は項目の順に生成するので、outline が segments より先に書かれる
DIARY_OUTLINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "outline": {
            "type": "array",
            "minItems": 3,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "end": {"type": "string", "pattern": "^([01][0-9]|2[0-3]):(00|15|30|45)$"},
                },
                "required": ["part", "end"],
                "additionalProperties": False,
            },
        },
        "segments": DIARY_SCHEMA["properties"]["segments"],
    },
    "required": ["outline", "segments"],
    "additionalProperties": False,
}


def diary_system_prompt(diary_format: str, prompt_style: str = "plain") -> str:
    """1 日を書かせるときの system プロンプト

    xml では、役割 <role>・決まり <rules>（中に 20 活動の一覧 <activities>）・出力の形式 <output_format> をタグで囲む。
    <activities> を <rules> の中に置くのは、「chosen from these 20 kinds of activities:」の直後に一覧が来る
    今の文の並びを変えないため。

    Args:
        diary_format: DIARY_FORMATS のどれか
        prompt_style: PROMPT_STYLES のどれか

    Returns:
        segments・plain なら SYSTEM_PROMPT そのもの。outline_first なら、出力の形式の 1 行を OUTLINE_FORMAT_LINES に差し替えた文
    """
    if diary_format not in DIARY_FORMATS:
        raise ValueError(f"diary_format は {DIARY_FORMATS} のどれか（{diary_format}）")
    check_prompt_style(prompt_style)
    format_lines = SYSTEM_FORMAT_LINES if diary_format == "segments" else OUTLINE_FORMAT_LINES + SYSTEM_FORMAT_LINES[1:]
    if prompt_style == "plain":
        return "\n".join(SYSTEM_ROLE_LINES + [""] + SYSTEM_RULE_HEAD_LINES + SYSTEM_ACTIVITY_LINES
                         + SYSTEM_RULE_TAIL_LINES + [""] + format_lines)
    rules = "\n".join(SYSTEM_RULE_HEAD_LINES + [xml_block("activities", "\n".join(SYSTEM_ACTIVITY_LINES))]
                      + SYSTEM_RULE_TAIL_LINES)
    return "\n".join([xml_block("role", "\n".join(SYSTEM_ROLE_LINES)), xml_block("rules", rules),
                      xml_block("output_format", "\n".join(format_lines))])


def diary_schema(diary_format: str) -> dict[str, Any] | None:
    """1 日を書かせるときの出力の型。segments なら None（Chat.chat が DIARY_SCHEMA を使う。今までと同じリクエスト）"""
    if diary_format == "segments":
        return None
    if diary_format != "outline_first":
        raise ValueError(f"diary_format は {DIARY_FORMATS} のどれか（{diary_format}）")
    return DIARY_OUTLINE_SCHEMA


# ReAct（--react-checks、docs/xml_react_setup.md）。warmup の後の人には、user の最後に <tool> としてこの説明を載せる。
# 道具 table_gap が返すのは集計表との差だけで、ルール R1〜R4・起床・就寝・切替の回数には触れない
REACT_ACTIONS = ("check", "submit")
REACT_THOUGHT_MAX_CHARS = 300
# 1 回目の応答は必ず check にする（react_schema に ["check"] だけを渡す）。短い本番（11/30、群 10 の 3 人）で、選ばせると
# 3 人とも 1 回目で submit し、道具を使わなかったため（docs/xml_react_setup.md の「実装で決めた細部」）
REACT_TOOL_LINES = [
    "You check your draft with the tool table_gap before you submit. It shows how adding your draft to the",
    "diaries written so far for this group changes the difference from the official survey statistics.",
    'Reply with a JSON object with "thought", "action" and "segments":',
    '- "thought": one or two short sentences. How you will write the day, or what you will change after a check.',
    '- "action": "check" to see the tool\'s result for the diary in "segments", or "submit" to finish.',
    '- "segments": the full diary, in the output format above.',
    'Your first reply is a draft, and its action is "check". {after}',
    "After a check, write the full diary again; keep it or change it. The submitted diary is final.",
]
# --react-hint：<tool> の最後に足す直し方の 1 文（docs/xml_react_boundary_setup.md）。none なら今までと一字一句同じ。
# boundary は、道具が挙げた時間だけに短い区間を差し込む直し方（夜の睡眠が 2 つに分かれた。docs/xml_react_results.md §6）を
# 避けるため、近くの活動の始まり・終わりを動かして直すよう書く。ルール R1〜R4 には触れない
REACT_HINTS: dict[str, str] = {
    "none": "",
    "boundary": ("To change the draft at an hour the tool lists, move the start or end time of the activities "
                 "around that hour, rather than inserting a short new block."),
}


def react_tool_text(react_checks: int, react_hint: str = "none") -> str:
    """<tool> に載せる道具の説明（英語）

    Args:
        react_checks: 1 人が確かめる回数の上限（1 回目の check を含む）
        react_hint: REACT_HINTS のどれか。none 以外なら、その 1 文を最後の行に足す

    Returns:
        道具の説明の文
    """
    if react_hint not in REACT_HINTS:
        raise ValueError(f"react_hint は {tuple(REACT_HINTS)} のどれか（{react_hint}）")
    more = react_checks - 1
    after = (f"After that, you can check {more} more time{'s' if more > 1 else ''} or submit." if more > 0
             else "After that, you submit.")
    lines = [line.replace("{after}", after) for line in REACT_TOOL_LINES]
    if REACT_HINTS[react_hint]:
        lines.append(REACT_HINTS[react_hint])
    return "\n".join(lines)


def react_schema(actions: list[str]) -> dict[str, Any]:
    """ReAct の 1 回の応答の型。llama.cpp は項目の順に生成するので thought → action → segments の順に書かれる

    Args:
        actions: 選べる action。確かめる回数を使い切ったら ["submit"] だけにして、確定しか選べなくする

    Returns:
        JSON Schema
    """
    if not actions or any(a not in REACT_ACTIONS for a in actions):
        raise ValueError(f"actions は {REACT_ACTIONS} から選ぶ（{actions}）")
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string", "maxLength": REACT_THOUGHT_MAX_CHARS},
            "action": {"type": "string", "enum": list(actions)},
            "segments": DIARY_SCHEMA["properties"]["segments"],
        },
        "required": ["thought", "action", "segments"],
        "additionalProperties": False,
    }


def react_followup_text(observation: str, checks_left: int) -> str:
    """道具の答えを返す user の文。<observation> で囲み、次に何を書くかを 1 行添える

    Args:
        observation: table_gap_text の文
        checks_left: あと何回確かめられるか。0 なら submit しか選べないことを伝える

    Returns:
        英語の文
    """
    if checks_left > 0:
        tail = (f"Write the full diary again as a JSON object. You can check {checks_left} more "
                f"time{'s' if checks_left > 1 else ''}, or submit.")
    else:
        tail = 'Write the full diary again as a JSON object. You have no checks left, so the action must be "submit".'
    return "\n".join([xml_block("observation", observation), tail])

AGE_TEXT = ["aged 15-24", "aged 25-34", "aged 35-44", "aged 45-54", "aged 55-64", "aged 65-74", "aged 75 or older"]
SEX_TEXT = ["man", "woman"]
# 調査票 A の問 11「Do you usually work?」の区分に合わせた説明
EMPLOY_TEXT = [
    "who usually does not work (for example: attends school, does housework, or other)",
    "who usually works (work for pay or profit, including part-time work and helping in a family business)",
]
CLOSING_TEXT = ["Choose this person's day so that the group as a whole moves closer to the survey statistics,",
                "while the day stays realistic for one person."]

# 人物像の一覧を書かせるとき（--personas）の system プロンプト。日記の system プロンプトとは別にする
PERSONA_SYSTEM_PROMPT = "\n".join([
    "You know how people living in Japan spend their weekdays.",
    "You describe people for a time-use study (Survey on Time Use and Leisure Activities, Statistics Bureau of Japan).",
])
PERSONA_MAX_TOKENS = 4000      # 人物像の一覧の応答の上限（20 人で 1,000 トークン前後）


def persona_schema(n_personas: int) -> dict[str, Any]:
    """人物像の一覧の出力の型。ちょうど n_personas 人ぶんの説明の並び"""
    return {
        "type": "object",
        "properties": {
            "personas": {
                "type": "array",
                "minItems": n_personas,
                "maxItems": n_personas,
                "items": {
                    "type": "object",
                    "properties": {"description": {"type": "string"}},
                    "required": ["description"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["personas"],
        "additionalProperties": False,
    }


class Chat(Protocol):
    """LLM への問い合わせ。本物のサーバーと空回し用の偽物で同じ形にする"""

    def chat(self, messages: list[dict[str, str]], seed: int, schema: dict[str, Any] | None = None,
             max_tokens: int | None = None) -> tuple[str, dict[str, Any]]:
        """メッセージを送り、(応答の本文, 付随する情報) を返す。schema が None なら日記の型（DIARY_SCHEMA）"""
        ...


class ServerChat:
    """OpenAI 互換の API（/v1/chat/completions）につなぐ

    Args:
        base_url: サーバーの URL（例 http://127.0.0.1:8080）
        model: リクエストに書くモデル名。llama-server は 1 モデルしか持たないので記録用
        temperature: サンプリングの温度
        top_p: nucleus sampling のしきい値
        max_tokens: 応答の上限のトークン数
        extra: リクエストに足す項目（例 {"top_k": 64}）
        timeout: 1 回の応答を待つ秒数
    """

    def __init__(self, base_url: str, model: str, temperature: float, top_p: float, max_tokens: int,
                 extra: dict[str, Any], timeout: float = 900.0) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.extra = extra
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], seed: int, schema: dict[str, Any] | None = None,
             max_tokens: int | None = None) -> tuple[str, dict[str, Any]]:
        """1 回問い合わせる。出力は schema の型に縛る

        Args:
            messages: system と user のメッセージ
            seed: サンプリングの種
            schema: 出力の型。None なら日記の型（DIARY_SCHEMA）
            max_tokens: 応答の上限のトークン数。None なら作ったときの値

        Returns:
            (応答の本文, {"usage": ..., "timings": ...})
        """
        # 型の名前は記録用（llama-server は使わない）。人物像の一覧は "personas"、振り返りは "notes"
        name = "diary" if schema is None else next(iter(schema["properties"]))
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "seed": seed,
            "temperature": self.temperature, "top_p": self.top_p,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": name, "strict": True, "schema": schema or DIARY_SCHEMA}},
            **self.extra,
        }
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as res:
            data = json.load(res)
        content = str(data["choices"][0]["message"]["content"])
        return content, {"usage": data.get("usage", {}), "timings": data.get("timings", {})}


class FakeChat:
    """空回し用。集計表の 1 時間ごとの割合から活動を引いて、1 人ぶんの応答を作る

    Args:
        target: (20, 96) 1 群ぶんの時刻別行動者率
    """

    def __init__(self, target: npt.NDArray[np.float64]) -> None:
        self.hourly = hourly_mean(target)

    def chat(self, messages: list[dict[str, str]], seed: int, schema: dict[str, Any] | None = None,
             max_tokens: int | None = None) -> tuple[str, dict[str, Any]]:
        """日記なら 1 時間ごとに活動を 1 つ引いて JSON にする（型に outline があれば、3 時間ずつ 8 部分の偽の骨組みを先に付ける。
        型に action があれば（ReAct）、偽の thought と、選べるなら check、選べなければ submit を先に付ける）。
        人物像の一覧・振り返りの notes・最適化役の群の文（reason → note）なら、番号と種だけの偽の文を返す"""
        properties: dict[str, Any] = {} if schema is None else schema["properties"]
        if "note" in properties:
            n = int(properties["note"]["maxItems"])
            return json.dumps({"reason": f"Fake reason (seed {seed}).",
                               "note": [f"Fake group note {k} (seed {seed})." for k in range(n)]}), \
                {"usage": {}, "timings": {}}
        if "notes" in properties:
            n = int(properties["notes"]["maxItems"])
            return json.dumps({"notes": [f"Fake note {k} (seed {seed})." for k in range(n)]}), \
                {"usage": {}, "timings": {}}
        if "personas" in properties:
            n = int(properties["personas"]["minItems"])
            return json.dumps({"personas": [{"description": f"Fake person {k} (seed {seed})."} for k in range(n)]}), \
                {"usage": {}, "timings": {}}
        rng = np.random.default_rng(seed)
        row = np.empty(tg.NUM_SLOTS, dtype=np.int8)
        for h in range(24):
            p = self.hourly[:, h] / self.hourly[:, h].sum()
            row[h * SLOTS_PER_HOUR:(h + 1) * SLOTS_PER_HOUR] = rng.choice(tg.NUM_ACT20, p=p)
        diary: dict[str, Any] = {}
        if "action" in properties:
            diary["thought"] = f"Fake thought (seed {seed})."
            diary["action"] = "check" if "check" in properties["action"]["enum"] else "submit"
        if "outline" in properties:
            diary["outline"] = [{"part": f"Fake part {k}", "end": clock((k + 1) * 3 * 60)} for k in range(8)]
        diary["segments"] = slots_to_segments(row)
        return json.dumps(diary), {"usage": {}, "timings": {}}


class SwapPair(NamedTuple):
    """ある時間帯の「多すぎる活動」と「足りない活動」の組

    Attributes:
        hour: 04:00 起点の時間の番号（0 が 04:00〜05:00）
        over: 多すぎる活動の番号
        under: 足りない活動の番号
        size: 組の差の大きさ。多すぎる側と足りない側の差の小さい方（割合）
    """
    hour: int
    over: int
    under: int
    size: float


def clock(minutes_from_origin: int) -> str:
    """04:00 からの経過分を HH:MM にする（1440 分は 04:00）"""
    m = (ORIGIN_MIN + minutes_from_origin) % DAY_MIN
    return f"{m // 60:02d}:{m % 60:02d}"


def slots_to_segments(row: npt.NDArray[np.int8]) -> list[dict[str, str]]:
    """96 スロットの活動を、同じ活動が続く区間の並びにする

    Args:
        row: (96,) 活動コード 0〜19。スロット 0 が 04:00〜04:15

    Returns:
        [{"activity": 活動名, "end": 区間の終わりの時刻}, ...]
    """
    segments: list[dict[str, str]] = []
    for s in range(tg.NUM_SLOTS):
        if s + 1 == tg.NUM_SLOTS or row[s + 1] != row[s]:
            segments.append({"activity": ACTIVITY_NAMES[int(row[s])], "end": clock((s + 1) * SLOT_MIN)})
    return segments


def segments_to_slots(segments: Any, repair: bool = False) -> tuple[npt.NDArray[np.int8] | None, str]:
    """LLM が書いた区間の並びを 96 スロットにする

    区間は 04:00 から始まり、前の区間の終わりから次の区間が始まる。最後の区間は 04:00 で終わる。

    Args:
        segments: [{"activity": 活動名, "end": "HH:MM"}, ...]
        repair: True のとき、時刻が進まない区間を捨て、最後の区間を 04:00 まで延ばして必ず 96 スロットを返す

    Returns:
        (row, problem)。row は (96,) int8。形式が正しくないときは (None, 理由)。
        repair=True で直したときは row と理由の両方を返す
    """
    if not isinstance(segments, list) or not segments:
        return None, "segments が空"
    row = np.full(tg.NUM_SLOTS, -1, dtype=np.int8)
    problem = ""
    start = 0
    for seg in segments:
        name, end = seg.get("activity"), str(seg.get("end", ""))
        if name not in ACTIVITY_CODE or len(end) != 5 or end[2] != ":" or not (end[:2] + end[3:]).isdigit():
            return None, f"区間の形式が違う: {seg}"
        stop = (int(end[:2]) * 60 + int(end[3:]) - ORIGIN_MIN) % DAY_MIN
        stop = DAY_MIN if stop == 0 else stop
        if stop % SLOT_MIN != 0 or stop <= start:
            problem = problem or f"時刻が進んでいない: {end}"
            if not repair:
                return None, problem
            continue
        row[start // SLOT_MIN:stop // SLOT_MIN] = ACTIVITY_CODE[name]
        start = stop
    if start != DAY_MIN:
        problem = problem or f"04:00 で終わっていない（最後は {clock(start)}）"
        if not repair or start == 0:
            return None, problem
        row[start // SLOT_MIN:] = row[start // SLOT_MIN - 1]
    return row, problem


def hourly_mean(rates: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """(20, 96) の時刻別行動者率を 1 時間ごとの平均 (20, 24) にする"""
    return rates.reshape(tg.NUM_ACT20, 24, SLOTS_PER_HOUR).mean(axis=2)


def hour_label(hour: int) -> str:
    """04:00 起点の時間の番号を「HH:MM-HH:MM」にする"""
    return f"{clock(hour * 60)}-{clock((hour + 1) * 60)}"


def clock_hour(hour: int) -> int:
    """04:00 起点の時間の番号を、時計の時（0〜23）にする"""
    return (ORIGIN_MIN // 60 + hour) % 24


def rates_first_text(target: npt.NDArray[np.float64], min_share: float) -> str:
    """群の時刻別行動者率の要点を英語の文にする（--show-rates-first）。1 人目から毎回、同じ文を見せる

    1 時間ごとの平均（hourly_mean）で、min_share 以上の活動を割合の大きい順に並べる。生成済みとの差ではなく、
    集計表の値そのものを見せる点がメモリと違う。

    Args:
        target: (20, 96) 集計表の時刻別行動者率
        min_share: これより小さい割合の活動は挙げない（割合。0.05 は 5%）

    Returns:
        英語の文章（24 時間ぶん 24 行と、前後の説明）
    """
    hourly = hourly_mean(target)
    text = ["SURVEY. Official statistics for this group (weekdays): the share of people doing each activity",
            f"in each hour. Activities below {min_share:.0%} are not listed."]
    for h in range(24):
        order = [int(k) for k in np.argsort(-hourly[:, h], kind="stable") if hourly[k, h] >= min_share]
        text.append(f"- {hour_label(h)}: " + ", ".join(f"{ACTIVITY_NAMES[k]} {hourly[k, h]:.0%}" for k in order))
    text += ["Write a day that is realistic for this person. Across all diaries of this group,",
             "these shares should be reproduced."]
    return "\n".join(text)


def memory_text(X_done: npt.NDArray[np.int8], target: npt.NDArray[np.float64], top_k: int, min_gap: float,
                prompt_style: str = "plain") -> str:
    """条件 memory のメモリ（11/17 の版）。時刻別行動者率の差が大きい箇所を、不足・超過それぞれ上位 top_k 個

    差は 1 時間ごとの平均で比べる（20 活動 × 24 時間）。

    Args:
        X_done: (n, 96) これまでに確定した活動スケジュール
        target: (20, 96) 集計表の時刻別行動者率
        top_k: 不足・超過それぞれで挙げる個数
        min_gap: これより差の小さい箇所は挙げない（割合。0.03 は 3 ポイント）
        prompt_style: PROMPT_STYLES のどれか。xml なら全体を <memory> で囲む

    Returns:
        英語の文章。挙げる箇所が 1 つも無いときは空文字
    """
    check_prompt_style(prompt_style)
    want = hourly_mean(target)
    have = hourly_mean(slot_rates(X_done))
    gap = have - want
    order = np.argsort(gap, axis=None)

    def lines(flat_indices: npt.NDArray[np.intp], sign: int) -> list[str]:
        out: list[str] = []
        for flat in flat_indices[:top_k]:
            k, h = divmod(int(flat), 24)
            if sign * gap[k, h] < min_gap:
                break
            out.append(f"- {ACTIVITY_NAMES[k]}, {hour_label(h)}: "
                       f"survey {want[k, h]:.0%}, diaries so far {have[k, h]:.0%}")
        return out

    too_few, too_many = lines(order, -1), lines(order[::-1], 1)
    if not too_few and not too_many:
        return ""
    text = [f"MEMORY. {len(X_done)} diaries have been written for this group so far. Compared with the",
            "official survey statistics (share of people doing each activity in each hour):"]
    if too_few:
        text += ["Too FEW people so far are doing:"] + too_few
    if too_many:
        text += ["Too MANY people so far are doing:"] + too_many
    text += CLOSING_TEXT
    return xml_block("memory", "\n".join(text)) if prompt_style == "xml" else "\n".join(text)


def hour_swap_pairs(X_done: npt.NDArray[np.int8], target: npt.NDArray[np.float64], top_k: int,
                    min_gap: float) -> list[SwapPair]:
    """時間帯ごとに「最も多すぎる活動」と「最も足りない活動」の組を作り、組の差が大きい順に top_k 個

    組の差は、多すぎる側の差と足りない側の差の小さい方。1 人がその時間帯の活動を入れ替えると、
    両方の差が同時に縮む。

    Args:
        X_done: (n, 96) これまでに確定した活動スケジュール
        target: (20, 96) 集計表の時刻別行動者率
        top_k: 挙げる組の数の上限
        min_gap: 組の差がこれより小さい時間帯は挙げない（割合）

    Returns:
        SwapPair の並び（組の差が大きい順）
    """
    gap = hourly_mean(slot_rates(X_done)) - hourly_mean(target)     # (20, 24)
    hours = np.arange(24)
    over, under = gap.argmax(axis=0), gap.argmin(axis=0)
    size = np.minimum(gap[over, hours], -gap[under, hours])
    pairs: list[SwapPair] = []
    for h in np.argsort(-size, kind="stable")[:top_k]:
        if size[h] < min_gap:
            break
        pairs.append(SwapPair(int(h), int(over[h]), int(under[h]), float(size[h])))
    return pairs


def memory_day_text(X_done: npt.NDArray[np.int8], target: npt.NDArray[np.float64], part: npt.NDArray[np.float64],
                    top_k: int, min_gap: float, prompt_style: str = "plain") -> str:
    """条件 memory_day のメモリ。日次行動者率の差と、時間帯ごとの「多すぎる・足りない」の組。集団の数字だけ

    Args:
        X_done: (n, 96) これまでに確定した活動スケジュール
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値
        top_k: 日次は不足・超過それぞれ、時間帯は組の数で、挙げる個数の上限
        min_gap: これより差の小さい箇所は挙げない（割合）
        prompt_style: PROMPT_STYLES のどれか。xml なら全体を <memory> で囲み、行動者率の差を <participation_gap>、
            時間帯の組を <hourly_gap> で囲む。文は plain と同じ

    Returns:
        英語の文章。挙げる箇所が 1 つも無いときは空文字
    """
    check_prompt_style(prompt_style)
    have = participation(X_done)
    gap = have - part
    order = np.argsort(-np.abs(gap), kind="stable")
    many = [int(k) for k in order if gap[k] >= min_gap][:top_k]
    few = [int(k) for k in order if -gap[k] >= min_gap][:top_k]
    pairs = hour_swap_pairs(X_done, target, top_k, min_gap)
    if not many and not few and not pairs:
        return ""
    want_h, have_h = hourly_mean(target), hourly_mean(slot_rates(X_done))
    head = [f"MEMORY. {len(X_done)} diaries have been written for this group so far. Compared with the",
            "official survey statistics:"]
    day_lines: list[str] = []
    if many or few:
        day_lines.append("Share of people who do the activity at some time in the day:")
        if many:
            day_lines += ["Too MANY people so far are doing:"]
            day_lines += [f"- {ACTIVITY_NAMES[k]}: survey {part[k]:.0%}, diaries so far {have[k]:.0%}" for k in many]
        if few:
            day_lines += ["Too FEW people so far are doing:"]
            day_lines += [f"- {ACTIVITY_NAMES[k]}: survey {part[k]:.0%}, diaries so far {have[k]:.0%}" for k in few]
    hour_lines: list[str] = []
    if pairs:
        hour_lines.append("Hours with the largest differences (share of people doing the activity in that hour):")
        for p in pairs:
            hour_lines.append(f"- {hour_label(p.hour)}: too many doing {ACTIVITY_NAMES[p.over]} "
                              f"(survey {want_h[p.over, p.hour]:.0%}, diaries so far {have_h[p.over, p.hour]:.0%}), "
                              f"too few doing {ACTIVITY_NAMES[p.under]} "
                              f"(survey {want_h[p.under, p.hour]:.0%}, diaries so far {have_h[p.under, p.hour]:.0%})")
    if prompt_style == "plain":
        return "\n".join(head + day_lines + hour_lines + CLOSING_TEXT)
    blocks = head.copy()
    if day_lines:
        blocks.append(xml_block("participation_gap", "\n".join(day_lines)))
    if hour_lines:
        blocks.append(xml_block("hourly_gap", "\n".join(hour_lines)))
    return xml_block("memory", "\n".join(blocks + CLOSING_TEXT))


def person_conditions(X_done: npt.NDArray[np.int8], target: npt.NDArray[np.float64], part: npt.NDArray[np.float64],
                      n_people: int, told: npt.NDArray[np.int8], u: npt.NDArray[np.float64], person_lines: int,
                      min_gap: float) -> list[dict[str, Any]]:
    """次の 1 人に付ける条件を引く（条件 memory_person）

    日次の条件: 生成済みの日次行動者率が公表値と min_gap 以上違う活動 k について、残りの人数で
    公表値に届くのに要る実施率 q_k = (t_k·N − H_k)/(N − n) を出す（0〜1 に収める）。条件を付けなかった人で
    の実施率 b_k と比べ、q_k < b_k なら確率 1 − q_k/b_k で「k をしない」、q_k > b_k なら確率
    (q_k − b_k)/(1 − b_k) で「k をする」を付ける。LLM が条件に従い、条件の無い人が b_k の率で k をするなら、
    N 人目で日次行動者率が公表値に届く。付いた条件が person_lines を超えたら |q_k − b_k| の小さい方から落とす。

    時刻の条件: hour_swap_pairs の組を差の大きい順に見て、日次の条件と矛盾しない最初の 1 組を
    「その時間帯は足りない活動をしている（多すぎる活動ではない）」として付ける。

    Args:
        X_done: (n, 96) これまでに確定した活動スケジュール
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値
        n_people: 群で書く人数 N
        told: (n, 20) これまでの人に付けた日次の条件。+1 = する、−1 = しない、0 = 条件なし
        u: (20,) この人のための一様乱数。活動 k の条件を付けるかは u[k] < 確率 で決める
        person_lines: 日次の条件の数の上限
        min_gap: 日次・時刻とも、これより差の小さい箇所には条件を付けない（割合）

    Returns:
        条件の並び。{"kind": "not" | "do", "activity": k, "priority": |q_k − b_k|} と
        {"kind": "swap", "activity": 足りない活動, "instead_of": 多すぎる活動, "hour": 時計の時}
    """
    n = len(X_done)
    present = np.stack([(X_done == k).any(axis=1) for k in range(tg.NUM_ACT20)], axis=1)   # (n, 20)
    have = present.mean(axis=0)
    conds: list[dict[str, Any]] = []
    for k in range(tg.NUM_ACT20):
        if abs(have[k] - part[k]) < min_gap:
            continue
        q = float(np.clip((part[k] * n_people - present[:, k].sum()) / (n_people - n), 0.0, 1.0))
        free = told[:n, k] == 0
        b = float(present[free, k].mean()) if free.any() else float(have[k])
        if q < b:
            kind, prob = "not", 1.0 - q / b
        elif q > b and b < 1.0:
            kind, prob = "do", (q - b) / (1.0 - b)
        else:
            continue
        if u[k] < prob:
            conds.append({"kind": kind, "activity": k, "priority": round(abs(q - b), 4)})
    conds = sorted(conds, key=lambda c: -c["priority"])[:person_lines]
    excluded = {c["activity"] for c in conds if c["kind"] == "not"}
    for p in hour_swap_pairs(X_done, target, 24, min_gap):
        if p.under in excluded:
            continue
        conds.append({"kind": "swap", "activity": p.under, "instead_of": p.over, "hour": clock_hour(p.hour)})
        break
    return conds


def person_text(conds: list[dict[str, Any]], prompt_style: str = "plain") -> str:
    """「この人の条件」を英語の文にする。条件が無いときは空文字

    Args:
        conds: person_conditions の戻り値
        prompt_style: PROMPT_STYLES のどれか。xml なら全体を <conditions> で囲む

    Returns:
        英語の文章
    """
    check_prompt_style(prompt_style)
    if not conds:
        return ""
    lines = ["This person (so that the group moves closer to the survey):"]
    for c in conds:
        name = ACTIVITY_NAMES[c["activity"]]
        if c["kind"] == "not":
            lines.append(f"- does not do {name} at any time today.")
        elif c["kind"] == "do":
            lines.append(f"- does {name} at some time today.")
        else:
            h = int(c["hour"])
            lines.append(f"- During {h:02d}:00-{(h + 1) % 24:02d}:00 this person is doing {name}, "
                         f"not {ACTIVITY_NAMES[c['instead_of']]}.")
    lines.append("Keep the rest of the day realistic for this person.")
    return xml_block("conditions", "\n".join(lines)) if prompt_style == "xml" else "\n".join(lines)


def draft_distance(X_done: npt.NDArray[np.int8], target: npt.NDArray[np.float64], row: npt.NDArray[np.int8]) -> float:
    """書き終えた i 人に下書き row を足したときの時刻別 MAE（96 スロット × 20 活動の平均、ポイント）

    道具 table_gap が書く係に返す「with your draft」の値と同じ式。ToT（--tot-branches）で枝を選ぶ基準にも使う。

    Args:
        X_done: (i, 96) 書き終えた人の活動スケジュール
        target: (20, 96) 集計表の時刻別行動者率
        row: (96,) 下書きの 1 日

    Returns:
        時刻別 MAE（ポイント）
    """
    X_new = np.vstack([X_done, row[None, :]]).astype(np.int8)
    return float(np.abs(slot_rates(X_new) - target).mean() * 100)


def table_gap_text(X_done: npt.NDArray[np.int8], target: npt.NDArray[np.float64], part: npt.NDArray[np.float64],
                   row: npt.NDArray[np.int8], top_k: int, min_gap: float) -> str:
    """道具 table_gap の答え。下書き 1 本を、書き終えた i 人に足したときの集計表との差を英語の文にする（ReAct）

    挙げるのは次の 3 つ。どれも集計表（時刻別行動者率・日次行動者率）との差だけで、ルール・起床・就寝・切替には触れない。
      1. 距離：時刻別 MAE（96 スロット × 20 活動の平均、ポイント）の、足す前と足した後
      2. 時間帯（1 時間平均）：足した後も多すぎ（min_gap 以上）のマスのうち、下書きがその時間にその活動を
         少しでもしているもの。足りない（min_gap 以上）マスのうち、下書きがその時間に主にしている活動（4 スロットで
         最も多い活動。同数なら番号の小さい方）が別のもの。それぞれ差の大きい順に top_k 個まで。足りないマスには、
         下書きがその時間に主にしている活動を添える
      3. 日次行動者率：足した後も多すぎの活動のうち下書きに入っているもの、足りない活動のうち下書きに無いもの。top_k 個まで

    Args:
        X_done: (i, 96) 書き終えた人の活動スケジュール。i ≥ 1
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値
        row: (96,) 下書きの 1 日
        top_k: 各側で挙げる個数の上限
        min_gap: これより差の小さいマスは挙げない（割合）

    Returns:
        英語の文章
    """
    if len(X_done) == 0:
        raise ValueError("table_gap_text は書き終えた人が 1 人以上いるときだけ使う")
    X_new = np.vstack([X_done, row[None, :]]).astype(np.int8)
    before = float(np.abs(slot_rates(X_done) - target).mean() * 100)
    after = draft_distance(X_done, target, row)
    want_h, have_h = hourly_mean(target), hourly_mean(slot_rates(X_new))
    draft_h = hourly_mean(slot_rates(row[None, :]))                # (20, 24) 下書きがその時間にその活動をしている割合
    draft_main = draft_h.argmax(axis=0)                             # (24,) 下書きがその時間に主にしている活動
    gap = have_h - want_h
    lines = [f"Diaries written so far for this group: {len(X_done)}. Your draft would be diary {len(X_done) + 1}.",
             "Distance from the survey (mean absolute difference over all activities and times, in percentage points;",
             f"lower is better): {before:.2f} now, {after:.2f} with your draft."]

    over = [(k, h) for k, h in zip(*np.nonzero((gap >= min_gap) & (draft_h > 0)))]
    over = sorted(over, key=lambda kh: -gap[kh])[:top_k]
    if over:
        lines.append("Hours where your draft adds to an activity that already has too MANY people:")
        lines += [f"- {ACTIVITY_NAMES[k]}, {hour_label(h)}: survey {want_h[k, h]:.0%}, with your draft {have_h[k, h]:.0%}"
                  for k, h in over]
    elsewhere = draft_main[None, :] != np.arange(tg.NUM_ACT20)[:, None]   # (20, 24) 下書きがその時間に主に別の活動をしている
    under = [(k, h) for k, h in zip(*np.nonzero((-gap >= min_gap) & elsewhere))]
    under = sorted(under, key=lambda kh: gap[kh])[:top_k]
    if under:
        lines.append("Hours where too FEW people are doing an activity and your draft does something else:")
        lines += [f"- {ACTIVITY_NAMES[k]}, {hour_label(h)}: survey {want_h[k, h]:.0%}, with your draft {have_h[k, h]:.0%}; "
                  f"your draft: {ACTIVITY_NAMES[int(draft_main[h])]}" for k, h in under]

    have_p = participation(X_new)
    in_draft = np.array([(row == k).any() for k in range(tg.NUM_ACT20)])
    many = sorted([k for k in range(tg.NUM_ACT20) if in_draft[k] and have_p[k] - part[k] >= min_gap],
                  key=lambda k: -(have_p[k] - part[k]))[:top_k]
    few = sorted([k for k in range(tg.NUM_ACT20) if not in_draft[k] and part[k] - have_p[k] >= min_gap],
                 key=lambda k: have_p[k] - part[k])[:top_k]
    if many:
        lines.append("Activities in your draft that too MANY people do at some time in the day:")
        lines += [f"- {ACTIVITY_NAMES[k]}: survey {part[k]:.0%}, with your draft {have_p[k]:.0%}" for k in many]
    if few:
        lines.append("Activities that too FEW people do at some time in the day and your draft does not include:")
        lines += [f"- {ACTIVITY_NAMES[k]}: survey {part[k]:.0%}, with your draft {have_p[k]:.0%}" for k in few]
    if not (over or under or many or few):
        lines.append("No large differences remain around your draft.")
    lines.append("Change the draft only where it is still realistic for this person.")
    return "\n".join(lines)


class ReactResult(NamedTuple):
    """react_diary の戻り値

    Attributes:
        row: (96,) 確定した 1 日（最後の submit の segments）
        problem: 確定した応答を直して採用したときの理由。直していなければ空文字
        steps: 応答ごとの記録。{"turn", "thought", "action", "content", "problem", "row", "observation"（check のとき）,
            "usage", "timings"}
        tries: 送った応答の数（形式のやり直しを含む）
    """
    row: npt.NDArray[np.int8]
    problem: str
    steps: list[dict[str, Any]]
    tries: int


TOT_SEED_OFFSET = 50000   # ToT の枝 b ≥ 1 の種のずらし。日記（+ i · 10 + t）・人物像（+ 99990 + t）の種と重ならない


def branch_seed(seed: int, i: int, branch: int, t: int, max_tries: int) -> int:
    """ReAct の 1 回目を枝分かれさせたとき（ToT）の、枝 branch の t 回目の応答の種

    枝 0 は今までの式（seed · 100000 + i · 10 + t。t は本筋の応答の通し番号）そのままなので、枝 0 の下書きは
    枝分かれさせない回（XR）の 1 回目と同じ種で書かれる。枝 b ≥ 1 は seed · 100000 + TOT_SEED_OFFSET + i · 10
    + (b − 1) · max_tries + t（t は枝の中のやり直しの番号）。

    Args:
        seed: 回の種
        i: この人の番号
        branch: 枝の番号（0 から）
        t: 枝 0 なら本筋の応答の通し番号、枝 b ≥ 1 なら枝の中のやり直しの番号（0 から）
        max_tries: 1 回の応答で形式をやり直す上限

    Returns:
        種
    """
    if branch == 0:
        return seed * 100000 + i * 10 + t
    return seed * 100000 + TOT_SEED_OFFSET + i * 10 + (branch - 1) * max_tries + t


class ReactTurn(NamedTuple):
    """react_turn の戻り値（ReAct の 1 回の応答。形式のやり直しを含む）

    Attributes:
        row: (96,) 応答の segments
        problem: 最後の応答を直して採用したときの理由。直していなければ空文字
        content: 採用した応答の本文
        meta: 採用した応答の {"usage", "timings"}
        reply: 採用した応答の JSON
        tries: 送った応答の数
    """
    row: npt.NDArray[np.int8]
    problem: str
    content: str
    meta: dict[str, Any]
    reply: dict[str, Any]
    tries: int


def react_turn(client: Chat, conversation: list[dict[str, str]], schema: dict[str, Any], seeds: Callable[[int], int],
               i: int, turn: int, max_tries: int) -> ReactTurn:
    """ReAct の 1 回の応答を得る。形式が正しくなければ max_tries 回までやり直し、最後は直して採用する

    Args:
        client: LLM への問い合わせ
        conversation: ここまでの会話
        schema: 出力の型（react_schema）
        seeds: やり直しの番号 t（0 から）→ その応答の種
        i: この人の番号（エラーの文に使う）
        turn: 何回目の応答か（エラーの文に使う）
        max_tries: 形式をやり直す上限

    Returns:
        ReactTurn
    """
    row: npt.NDArray[np.int8] | None = None
    problem, content, meta, reply = "", "", {}, {}
    t = 0
    while row is None:
        content, meta = client.chat(conversation, seeds(t), schema=schema)
        t += 1
        try:
            reply = json.loads(content)
            segments = reply.get("segments")
        except (json.JSONDecodeError, AttributeError):
            reply, segments = {}, None
        row, problem = segments_to_slots(segments, repair=t >= max_tries)
        if row is None and t >= max_tries:
            raise RuntimeError(f"{i} 人目の ReAct の {turn} 回目: {max_tries} 回やり直しても形式が直らない（{problem}）")
    return ReactTurn(row, problem, content, meta, reply, t)


def react_diary(client: Chat, messages: list[dict[str, str]], X_done: npt.NDArray[np.int8],
                target: npt.NDArray[np.float64], part: npt.NDArray[np.float64], seed: int, i: int, top_k: int,
                min_gap: float, react_checks: int, max_tries: int, tot_branches: int = 1) -> ReactResult:
    """1 人ぶんを ReAct で書く。下書き → 道具（table_gap_text）→ 書き直し を最大 react_checks 回まわしてから確定する

    1 回の応答は {"thought", "action", "segments"}。action が check なら、道具の答えを <observation> で返し、
    応答と答えを会話に足してもう一度書かせる。1 回目は出力の型で check しか選べなくし（必ず 1 度は確かめる）、
    react_checks 回確かめた後は submit しか選べなくする。その間は書く係が選ぶ。
    形式が正しくない応答は、その回の中で max_tries 回までやり直し、最後は直して採用する。

    tot_branches ≥ 2 なら（ToT、docs/xml_react_tot_setup.md）、1 回目だけ同じ会話から tot_branches 本の応答を
    別の種（branch_seed）で書かせ、draft_distance が最も小さい枝（同じなら番号の小さい枝）で会話を続ける。
    枝はすべて steps[0]["branches"] に残す。tot_branches = 1 なら今までと一字一句同じ動き。

    Args:
        client: LLM への問い合わせ
        messages: 最初のメッセージ（build_messages。user の最後に <tool> がある）
        X_done: (i, 96) 書き終えた人
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値
        seed: 回の種。本筋の応答は seed · 100000 + i · 10 + tries（tries は確かめた回とやり直しの通し番号）
        i: この人の番号
        top_k: 道具の答えに挙げる個数（table_gap_text）
        min_gap: 道具の答えに挙げる差の下限（割合）
        react_checks: 確かめる回数の上限
        max_tries: 1 回の応答で形式をやり直す上限
        tot_branches: 1 回目に書かせる枝の数

    Returns:
        ReactResult。tries は枝の応答も含めた数
    """
    if react_checks < 1:
        raise ValueError("react_diary は react_checks ≥ 1 で使う")
    if (react_checks + 1) * max_tries > 10:
        raise ValueError("応答の数が 1 人 10 回を超えると、次の人の種と重なる（(react_checks + 1) · max_tries ≤ 10）")
    if tot_branches < 1:
        raise ValueError(f"tot_branches は 1 以上（{tot_branches}）")
    if (tot_branches - 1) * max_tries > 10:
        raise ValueError("枝の応答が 1 人 10 回を超えると、次の人の枝の種と重なる（(tot_branches − 1) · max_tries ≤ 10）")
    steps: list[dict[str, Any]] = []
    conversation = list(messages)
    tries = 0                 # 本筋（枝 0 と 2 回目以降）の応答の通し番号。種に使う
    branch_tries = 0          # 枝 1 以降の応答の数
    checks = 0
    while True:
        actions: list[str]
        if checks >= react_checks:
            actions = ["submit"]
        elif not steps:
            actions = ["check"]
        else:
            actions = list(REACT_ACTIONS)
        schema = react_schema(actions)
        start = tries
        turns = [react_turn(client, conversation, schema, lambda t: branch_seed(seed, i, 0, start + t, max_tries),
                            i, len(steps), max_tries)]
        for b in range(1, tot_branches if not steps else 1):
            turns.append(react_turn(client, conversation, schema,
                                    lambda t, b=b: branch_seed(seed, i, b, t, max_tries), i, len(steps), max_tries))
        tries += turns[0].tries
        branch_tries += sum(tt.tries for tt in turns[1:])
        branches: list[dict[str, Any]] = []
        chosen = 0
        if len(turns) > 1:
            distances = [draft_distance(X_done, target, tt.row) for tt in turns]
            chosen = int(np.argmin(distances))          # 同じ距離なら番号の小さい枝
            branches = [{"branch": b, "distance": round(dist, 4), "row": tt.row.tolist(), "content": tt.content,
                         "problem": tt.problem, "tries": tt.tries, **tt.meta}
                        for b, (tt, dist) in enumerate(zip(turns, distances))]
        turn = turns[chosen]
        row, problem, content, reply = turn.row, turn.problem, turn.content, turn.reply
        action = str(reply.get("action", "submit"))
        step: dict[str, Any] = {"turn": len(steps), "thought": str(reply.get("thought", "")), "action": action,
                                "content": content, "problem": problem, "row": row.tolist(), **turn.meta}
        if branches:
            step["branches"] = branches
            step["chosen_branch"] = chosen
        if action == "check" and checks < react_checks:
            observation = table_gap_text(X_done, target, part, row, top_k, min_gap)
            step["observation"] = observation
            steps.append(step)
            checks += 1
            conversation = conversation + [{"role": "assistant", "content": content},
                                           {"role": "user", "content": react_followup_text(observation, react_checks - checks)}]
            continue
        steps.append(step)
        return ReactResult(row, problem, steps, tries + branch_tries)


def group_text(d: int) -> str:
    """群の番号 d = (性 · 7 + 年齢) · 2 + 就業 を英語の人物の説明にする"""
    g, rest = divmod(d, tg.N_A * tg.N_E)
    a, e = divmod(rest, tg.N_E)
    return f"a {SEX_TEXT[g]} {AGE_TEXT[a]} living in Japan {EMPLOY_TEXT[e]}"


def persona_menu_messages(d: int, n_personas: int, hint: str = "", prompt_style: str = "plain") -> list[dict[str, str]]:
    """群 d の人物像の一覧を書かせるプロンプト。平日の過ごし方が互いに違う人を、よくある人も少ない人も含めて挙げさせる

    Args:
        d: 群の番号
        n_personas: 書かせる人数
        hint: 出力の形式の行の前に足す文（reflexion_trial.persona_hint）。空なら足さず、--personas の回と同じ文になる
        prompt_style: PROMPT_STYLES のどれか。xml なら system を <role>、user を <instruction>・<output_format> で囲む
            （hint は <instruction> の最後に空行を挟んで置く）。文は plain と同じ

    Returns:
        system と user のメッセージ
    """
    check_prompt_style(prompt_style)
    instruction = [f"List {n_personas} different kinds of people who are {group_text(d)}.",
                   "Choose them so that their usual weekdays differ from each other, for example in working or school hours,",
                   "commuting, housework, and evening activities. Include both common and less common kinds of people in this group.",
                   "For each, write one or two sentences about who the person is and what a usual weekday looks like."]
    if hint:
        instruction += ["", hint]
    output_format = 'Output format: a JSON object with a list named "personas". Each item has "description".'
    if prompt_style == "xml":
        system = xml_block("role", PERSONA_SYSTEM_PROMPT)
        user = "\n".join([xml_block("instruction", "\n".join(instruction)), xml_block("output_format", output_format)])
    else:
        system = PERSONA_SYSTEM_PROMPT
        user = "\n".join(instruction + ["", output_format])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def persona_menu(client: Chat, d: int, n_personas: int, seed: int, max_tries: int,
                 hint: str = "", prompt_style: str = "plain") -> tuple[list[str], str]:
    """群 d の人物像を LLM に n_personas 人ぶん書かせる（群ごとに 1 回）

    Args:
        client: LLM への問い合わせ
        d: 群の番号
        n_personas: 書かせる人数
        seed: 種。try 回目は seed · 100000 + 99990 + try を使う（日記の種と重ならない）
        max_tries: 形式が正しくないときにやり直す回数の上限
        hint: プロンプトに足す文（persona_menu_messages）。空なら --personas の回と同じプロンプト
        prompt_style: PROMPT_STYLES のどれか（persona_menu_messages）

    Returns:
        (人物像の説明の並び, 採用した応答の本文)
    """
    messages = persona_menu_messages(d, n_personas, hint, prompt_style)
    problem = ""
    for tries in range(max_tries):
        content, _ = client.chat(messages, seed * 100000 + 99990 + tries, schema=persona_schema(n_personas),
                                 max_tokens=PERSONA_MAX_TOKENS)
        try:
            items = json.loads(content)["personas"]
            personas = [str(item["description"]).strip() for item in items]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            problem = f"形式が違う（{e}）"
            continue
        if len(personas) == n_personas and all(personas):
            return personas, content
        problem = f"人数が {len(personas)} 人、または空の説明がある"
    raise RuntimeError(f"群 {d} の人物像: {max_tries} 回やり直しても形式が直らない（{problem}）")


def persona_order(n_people: int, n_personas: int, seed: int, d: int) -> npt.NDArray[np.intp]:
    """i 人目に添える人物像の番号。人物像を 1 周ずつ並べ替えてつなぐので、どの人物像もほぼ同じ回数使う

    乱数は (seed, d, 77) から作る。条件によらず同じ並びになるので、none と memory_person を人物像で対にして比べられる。
    """
    rng = np.random.default_rng([seed, d, 77])
    rounds = -(-n_people // n_personas)
    return np.concatenate([rng.permutation(n_personas) for _ in range(rounds)])[:n_people].astype(np.intp)


def build_messages(d: int, memory: str, rates_first: str = "", persona: str = "",
                   diary_format: str = "segments", prompt_style: str = "plain",
                   tool: str = "") -> list[dict[str, str]]:
    """1 人ぶんのプロンプトを作る。並びは 依頼 → 人物 → 人物像 → 時刻別行動者率初回から見せ → メモリ → 道具

    xml では、依頼の 1 行目を <instruction>、人物の 2 行を <person>、人物像を <persona>、時刻別行動者率初回から見せを
    <survey>、道具の説明を <tool> で囲む。メモリと条件は、作るとき（memory_day_text・person_text）にもうタグで囲んである。
    文と並びは plain と同じ。

    Args:
        d: 群の番号
        memory: メモリの文章。メモリなしのときは空文字
        rates_first: rates_first_text の文章。見せないときは空文字
        persona: この人の人物像（persona_menu の 1 つ）。添えないときは空文字
        diary_format: DIARY_FORMATS のどれか。system プロンプトだけが変わる（diary_system_prompt）
        prompt_style: PROMPT_STYLES のどれか
        tool: 道具の説明（react_tool_text）。空なら載せない

    Returns:
        system と user のメッセージ
    """
    check_prompt_style(prompt_style)
    system = {"role": "system", "content": diary_system_prompt(diary_format, prompt_style)}
    task = "Write the diary of one person for a weekday (Monday to Friday) in October 2021."
    person = [f"Person: {group_text(d)}.", "Write one individual from this group."]
    persona_line = f"About this individual (a usual weekday for them; today may differ): {persona}" if persona else ""
    if prompt_style == "xml":
        blocks = [xml_block("instruction", task), xml_block("person", "\n".join(person))]
        if persona:
            blocks.append(xml_block("persona", persona_line))
        if rates_first:
            blocks.append(xml_block("survey", rates_first))
        if memory:
            blocks.append(memory)
        if tool:
            blocks.append(xml_block("tool", tool))
        return [system, {"role": "user", "content": "\n".join(blocks)}]
    user = [task, *person]
    if persona:
        user.append(persona_line)
    if rates_first:
        user += ["", rates_first]
    if memory:
        user += ["", memory]
    if tool:
        user += ["", tool]
    return [system, {"role": "user", "content": "\n".join(user)}]


def generate_group(d: int, condition: str, n_people: int, target: npt.NDArray[np.float64],
                   part: npt.NDArray[np.float64], client: Chat, seed: int, top_k: int, min_gap: float, warmup: int,
                   max_tries: int, log_path: Path,
                   person_lines: int = 5, rates_first: str = "", personas: list[str] | None = None,
                   diary_format: str = "segments",
                   group_note: str = "", prompt_style: str = "plain",
                   react_checks: int = 0,
                   react_hint: str = "none",
                   tot_branches: int = 1) -> tuple[npt.NDArray[np.int8], list[list[dict[str, Any]]]]:
    """1 群ぶんを 1 人ずつ生成する。書いた活動スケジュールは確定で、後から直さない

    Args:
        d: 群の番号
        condition: CONDITIONS のどれか
        n_people: 生成する人数 N
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値（memory_day・memory_person で使う）
        client: LLM への問い合わせ
        seed: 種。i 人目の try 回目は seed · 100000 + i · 10 + try を使う。条件を引く乱数は (seed, d, 条件の番号) から作る
        top_k: メモリに挙げる個数
        min_gap: メモリに挙げる差の下限
        warmup: この人数までは、どの条件でもメモリを渡さない（集計が粗すぎるため）
        max_tries: 形式が正しくないときにやり直す回数の上限。超えたら直して採用する
        log_path: 1 人 1 行の記録の書き出し先（jsonl）
        person_lines: memory_person の日次の条件の数の上限
        rates_first: rates_first_text の文章。空でなければ、warmup の間も含めて 1 人目から毎回見せる
        personas: 人物像の一覧（persona_menu）。None でなければ、persona_order の順に 1 人に 1 つ添える
        diary_format: DIARY_FORMATS のどれか。outline_first なら骨組み（outline）を先に書かせ、jsonl の outline に残す。
            採点に使うのはどちらも segments だけ
        group_note: 群の文（opro_trial.note_memory_text。docs/opro_memory_setup.md）。memory_person でだけ使える。
            空でなければ memory_day_text の代わりに、1 人目から全員に同じ文を見せる（回の前に書いた文なので、
            書き終えた人に依らない）。1 人ぶんの条件は今までどおり warmup の後から足す。空なら今までと一字一句同じ
        prompt_style: PROMPT_STYLES のどれか。xml ならプロンプトを XML タグで区切る（文は同じ）。group_note とは併用しない
        react_checks: 0 より大きければ、warmup の後の人を ReAct で書く（react_diary）。1 人が道具で確かめる回数の上限。
            warmup までの人は 0 のときと同じ 1 回の応答で書く。outline_first とは併用しない
        react_hint: REACT_HINTS のどれか。ReAct の <tool> の最後に足す直し方の 1 文。none なら今までと一字一句同じ
        tot_branches: ReAct の 1 回目に書かせる枝の数（ToT、react_diary）。2 以上は react_checks > 0 のときだけ。
            1 なら今までと一字一句同じ

    Returns:
        X (N, 96) int8 と、人ごとに付けた条件の並び（memory_person 以外は空の並び）
    """
    check_prompt_style(prompt_style)
    if group_note and condition != "memory_person":
        raise ValueError(f"group_note は memory_person でだけ使える（{condition}）")
    if group_note and prompt_style != "plain":
        raise ValueError("group_note は prompt_style = plain でだけ使える")
    if react_checks and diary_format != "segments":
        raise ValueError("react_checks は diary_format = segments でだけ使える")
    if tot_branches > 1 and not react_checks:
        raise ValueError("tot_branches ≥ 2 は react_checks > 0 のときだけ使える（ReAct の 1 回目を枝分かれさせる）")
    joiner = "\n" if prompt_style == "xml" else "\n\n"      # xml ではメモリと条件がそれぞれタグで囲まれている
    X = np.empty((n_people, tg.NUM_SLOTS), dtype=np.int8)
    told = np.zeros((n_people, tg.NUM_ACT20), dtype=np.int8)
    conditions: list[list[dict[str, Any]]] = []
    rng = np.random.default_rng([seed, d, CONDITIONS.index(condition)])
    order = persona_order(n_people, len(personas), seed, d) if personas else None
    with open(log_path, "w", encoding="utf-8") as log:
        for i in range(n_people):
            memory = ""
            conds: list[dict[str, Any]] = []
            u = rng.random(tg.NUM_ACT20)              # 人ごとに必ず 20 個引く（条件の有無で乱数の並びがずれない）
            if group_note:
                memory = group_note
                if i >= warmup:
                    conds = person_conditions(X[:i], target, part, n_people, told, u, person_lines, min_gap)
                    memory = "\n\n".join(t for t in (memory, person_text(conds)) if t)
            elif i >= warmup:
                if condition == "memory":
                    memory = memory_text(X[:i], target, top_k, min_gap, prompt_style)
                elif condition in ("memory_day", "memory_person"):
                    memory = memory_day_text(X[:i], target, part, top_k, min_gap, prompt_style)
                    if condition == "memory_person":
                        conds = person_conditions(X[:i], target, part, n_people, told, u, person_lines, min_gap)
                        memory = joiner.join(t for t in (memory, person_text(conds, prompt_style)) if t)
            for c in conds:
                if c["kind"] in ("not", "do"):
                    told[i, c["activity"]] = 1 if c["kind"] == "do" else -1
            conditions.append(conds)
            persona_index = int(order[i]) if order is not None else -1
            persona = personas[persona_index] if personas and order is not None else ""
            use_react = react_checks > 0 and i >= warmup
            tool = react_tool_text(react_checks, react_hint) if use_react else ""
            messages = build_messages(d, memory, rates_first, persona, diary_format, prompt_style, tool)
            schema = diary_schema(diary_format)
            row, problem, content, meta, tries = None, "", "", {}, 0
            outline: Any = None
            react_steps: list[dict[str, Any]] = []
            t0 = time.time()
            if use_react:
                result = react_diary(client, messages, X[:i], target, part, seed, i, top_k, min_gap, react_checks,
                                     max_tries, tot_branches)
                row, problem, react_steps, tries = result.row, result.problem, result.steps, result.tries
                last = react_steps[-1]
                content, meta = last["content"], {"usage": last.get("usage", {}), "timings": last.get("timings", {})}
            while row is None:
                content, meta = client.chat(messages, seed * 100000 + i * 10 + tries, schema=schema)
                tries += 1
                try:
                    reply = json.loads(content)
                    segments, outline = reply.get("segments"), reply.get("outline")
                except (json.JSONDecodeError, AttributeError):
                    segments, outline = None, None
                row, problem = segments_to_slots(segments, repair=tries >= max_tries)
                if row is None and tries >= max_tries:
                    raise RuntimeError(f"群 {d} の {i} 人目: {max_tries} 回やり直しても形式が直らない（{problem}）")
            X[i] = row
            sec = time.time() - t0
            log.write(json.dumps({"group": d, "condition": condition, "i": i, "tries": tries, "repaired": bool(problem),
                                  "problem": problem, "seconds": round(sec, 2),
                                  "rates_first_shown": bool(rates_first), "persona_index": persona_index,
                                  "persona": persona, "memory": memory, "diary_format": diary_format,
                                  "prompt_style": prompt_style, "react_checks": react_checks if use_react else 0,
                                  "react_hint": react_hint if use_react else "none",
                                  "tot_branches": tot_branches if use_react else 1, "react_steps": react_steps,
                                  "outline": outline, "conditions": conds, "content": content, **meta},
                                 ensure_ascii=False) + "\n")
            log.flush()
            checked = sum(1 for st in react_steps if st["action"] == "check" and "observation" in st)
            print(f"[llm] 群 {d:02d} {condition:<13} {i + 1:>4}/{n_people}  {sec:6.1f} 秒  try {tries}"
                  f"{f'  check {checked}' if use_react else ''}"
                  f"{'  直した: ' + problem if problem else ''}", flush=True)
    return X, conditions


def group_tables(stem: str, d: int, condition: str, X: npt.NDArray[np.int8], conditions: list[list[dict[str, Any]]],
                 target: npt.NDArray[np.float64], part: npt.NDArray[np.float64], show_rates_first: bool,
                 n_personas: int, minutes: float) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """1 群 × 1 条件ぶんの、summary.csv の 1 行・curve.csv の行・participation.csv の行を作る

    Args:
        stem: 出力フォルダの名前
        d: 群の番号
        condition: CONDITIONS のどれか
        X: (N, 96) 生成した活動スケジュール
        conditions: 人ごとに付けた条件（generate_group の戻り値。memory_person 以外は空の並び）
        target: (20, 96) 集計表の時刻別行動者率
        part: (20,) 日次行動者率の公表値
        show_rates_first: 時刻別行動者率初回から見せをしたか
        n_personas: 人物像の数（--personas。添えないときは 0）
        minutes: 生成にかかった時間（分）

    Returns:
        (summary の 1 行, curve の行の並び, participation の行の並び)
    """
    key = {"stem": stem, "group": d, "condition": condition, "show_rates_first": show_rates_first,
           "personas": n_personas}
    follow = follow_rates(X, conditions) if condition == "memory_person" else {}
    summary = {**key, "n_people": len(X), **evaluate(X, target, part), **follow, "minutes": minutes}
    curve = [{**key, **row} for row in error_curve(X, target, step=10)]
    parts = [{**key, "activity": ACTIVITY_NAMES[k], "published": float(part[k]),
              "generated": float((X == k).any(axis=1).mean())} for k in range(tg.NUM_ACT20)]
    return summary, curve, parts


def write_tables(out_dir: Path, summary: list[dict[str, Any]], curves: list[dict[str, Any]],
                 parts: list[dict[str, Any]]) -> None:
    """summary.csv・curve.csv・participation.csv を書く。群と条件が 1 つ終わるごとに、それまでの全行で書き直す"""
    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(curves).to_csv(out_dir / "curve.csv", index=False)
    pd.DataFrame(parts).to_csv(out_dir / "participation.csv", index=False)


class TableWriter:
    """群 × 条件ごとの表の行を集め、1 つ増えるたびに write_tables で書き直す。複数のスレッドから呼んでよい

    行の並びは、終わった順ではなく「--groups の順 × --conditions の順」にそろえる。
    そのため群を並列に回しても、順に回したときと同じ並びの表になる。

    Args:
        out_dir: 表を書くフォルダ
        groups: 群の番号の並び（--groups の順）
        conditions: 条件の並び（--conditions の順）
    """

    def __init__(self, out_dir: Path, groups: list[int], conditions: list[str]) -> None:
        self.out_dir = out_dir
        self.position = {(d, c): k for k, (d, c) in enumerate((d, c) for d in groups for c in conditions)}
        self.rows: dict[int, tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = {}
        self.lock = threading.Lock()

    def add(self, d: int, condition: str, row: dict[str, Any], curve_rows: list[dict[str, Any]],
            part_rows: list[dict[str, Any]]) -> None:
        """群 d・条件 condition の行を足し、それまでの全行で 3 つの表を書き直す（group_tables の戻り値をそのまま渡す）"""
        with self.lock:
            self.rows[self.position[(d, condition)]] = (row, curve_rows, part_rows)
            write_tables(self.out_dir, self.summary(), [r for k in sorted(self.rows) for r in self.rows[k][1]],
                         [r for k in sorted(self.rows) for r in self.rows[k][2]])

    def summary(self) -> list[dict[str, Any]]:
        """summary.csv の行（群の順 × 条件の順）"""
        return [self.rows[k][0] for k in sorted(self.rows)]


def run_stem(model_tag: str, n_people: int, seed: int, tag: str) -> str:
    """出力フォルダの名前（例 llm_gemma4-12b_N100_seed42_persona_xml）。run_seeds.py も同じ名前を使う"""
    return f"llm_{model_tag}_N{n_people}_seed{seed}" + (f"_{tag}" if tag else "")


def personas_dir(src_dirs: list[Path], d: int) -> Path:
    """--personas-from の候補のフォルダのうち、群 d の人物像（group{d:02d}_personas.json）がある最初のフォルダ

    群ごとに比べる相手の回のフォルダが違うとき（例 群 10・26 は persona_xml_react、群 5・0 は persona_xml_react_g50）に、
    フォルダを並べて渡せるようにする。どれにも無ければ最初のフォルダを返し、load_personas が止める。

    Args:
        src_dirs: 候補のフォルダ（渡した順に探す）
        d: 群の番号

    Returns:
        フォルダ
    """
    for src_dir in src_dirs:
        if (src_dir / f"group{d:02d}_personas.json").exists():
            return src_dir
    return src_dirs[0]


def load_personas(src_dir: Path, d: int, n_personas: int) -> dict[str, Any]:
    """別の回が書いた群 d の人物像の一覧（group{d:02d}_personas.json）を読む（--personas-from）

    並列に回すと、同じ種でも LLM の応答が一字一句同じになる保証がない。比べる相手の回と人物像の一覧を
    そろえたいときに、その回の一覧をそのまま使う。

    Args:
        src_dir: 写し元の回の出力フォルダ
        d: 群の番号
        n_personas: 使う人数（--personas）。写し元の人数と違えば止める

    Returns:
        写し元の personas.json の中身に、写し元のパス（copied_from）を足した辞書。人物像の並びは "personas"
    """
    path = src_dir / f"group{d:02d}_personas.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} が無い（--personas-from には人物像を書いた回のフォルダを渡す）")
    record = json.loads(path.read_text(encoding="utf-8"))
    personas = [str(p) for p in record["personas"]]
    if len(personas) != n_personas:
        raise ValueError(f"{path} の人物像は {len(personas)} 人で、--personas {n_personas} と合わない")
    return {**record, "personas": personas, "copied_from": str(path)}


def run_one_group(d: int, args: argparse.Namespace, stem: str, out_dir: Path, target: npt.NDArray[np.float64],
                  part: npt.NDArray[np.float64], writer: TableWriter) -> None:
    """1 群ぶんを、人物像 → 条件ごとの生成 → 表の行まで進める（--parallel-groups では群ごとに 1 つのスレッドで呼ぶ）

    群の中では 1 人ずつ順に書く（i 人目のメモリは 0〜i−1 人目の 1 日から作るため）。
    群どうしは乱数も出力ファイルも別なので、同時に回しても結果は変わらない（偽の応答のとき。テスト aa）。

    Args:
        d: 群の番号
        args: parse_args の戻り値
        stem: 出力フォルダの名前（run_stem）
        out_dir: 出力フォルダ
        target: (20, 96) 群 d の時刻別行動者率
        part: (20,) 群 d の日次行動者率の公表値
        writer: summary.csv などを書く TableWriter（全群で 1 つを共有する）
    """
    rates_first = rates_first_text(target, args.rates_first_min_share) if args.show_rates_first else ""
    if rates_first:
        (out_dir / f"group{d:02d}_rates_first.txt").write_text(rates_first + "\n", encoding="utf-8")
    client: Chat = FakeChat(target) if args.dry_run else ServerChat(
        args.base_url, args.model_tag, args.temperature, args.top_p, args.max_tokens,
        json.loads(args.extra_json))
    personas: list[str] | None = None
    if args.personas:
        if args.personas_from:
            record = load_personas(personas_dir([Path(p) for p in args.personas_from], d), d, args.personas)
            menu = [str(p) for p in record["personas"]]
        else:
            menu, content = persona_menu(client, d, args.personas, args.seed, args.max_tries,
                                         prompt_style=args.prompt_style)
            record = {"group": d, "personas": menu,
                      "messages": persona_menu_messages(d, args.personas, prompt_style=args.prompt_style),
                      "content": content}
        (out_dir / f"group{d:02d}_personas.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
        print(f"[llm] 群 {d:02d} 人物像 {len(menu)} 人: {menu[0][:80]} ...", flush=True)
        personas = menu
    for condition in args.conditions:
        t0 = time.time()
        X, conditions = generate_group(d, condition, args.N, target, part, client, args.seed, args.top_k,
                                       args.min_gap, args.warmup, args.max_tries,
                                       out_dir / f"group{d:02d}_{condition}.jsonl", args.person_lines, rates_first,
                                       personas, args.diary_format, prompt_style=args.prompt_style,
                                       react_checks=args.react_checks, react_hint=args.react_hint,
                                       tot_branches=args.tot_branches)
        np.savez_compressed(out_dir / f"group{d:02d}_{condition}.npz", X=X)
        row, curve_rows, part_rows = group_tables(stem, d, condition, X, conditions, target, part,
                                                  bool(rates_first), args.personas, (time.time() - t0) / 60)
        # 群と条件が 1 つ終わるごとに書く。途中で止まっても、終わった分の指標が残る
        writer.add(d, condition, row, curve_rows, part_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI の引数を読む（argv が None ならコマンドラインから）。run_seeds.py も保存先を求めるのに使う"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, nargs="+", default=[5, 0], help="生成する群の番号")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["none", "memory"])
    ap.add_argument("--N", type=int, default=100, help="群あたりの人数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=6, help="メモリに挙げる個数")
    ap.add_argument("--min-gap", type=float, default=0.03, help="メモリに挙げる差・条件を付ける差の下限（割合）")
    ap.add_argument("--warmup", type=int, default=5, help="この人数まではメモリを渡さない")
    ap.add_argument("--person-lines", type=int, default=5, help="memory_person の日次の条件の数の上限")
    ap.add_argument("--max-tries", type=int, default=3, help="形式が正しくないときにやり直す回数の上限")
    ap.add_argument("--show-rates-first", action="store_true",
                    help="群の時刻別行動者率の要点を 1 人目から毎回プロンプトに載せる")
    ap.add_argument("--rates-first-min-share", type=float, default=0.05,
                    help="時刻別行動者率初回から見せに挙げる活動の割合の下限（1 時間平均）")
    ap.add_argument("--personas", type=int, default=0,
                    help="群ごとに LLM に書かせる人物像の数。1 人に 1 つ添える（0 なら添えない）")
    ap.add_argument("--diary-format", choices=DIARY_FORMATS, default="segments",
                    help="1 日の書き方。outline_first は 15 分刻みの 1 日の前に、その日の骨組みを書かせる")
    ap.add_argument("--prompt-style", choices=PROMPT_STYLES, default="plain",
                    help="プロンプトの区切り方。xml は同じ文を役割ごとの XML タグで囲む")
    ap.add_argument("--react-checks", type=int, default=0,
                    help="0 より大きければ warmup の後の人を ReAct で書き、道具 table_gap で確かめる回数の上限にする")
    ap.add_argument("--react-hint", choices=tuple(REACT_HINTS), default="none",
                    help="ReAct の道具の説明の最後に足す直し方の 1 文。boundary は近くの活動の境目を動かして直すよう書く")
    ap.add_argument("--tot-branches", type=int, default=1,
                    help="ReAct の 1 回目に書かせる下書きの数（ToT）。道具と同じ距離が最小の 1 本で続ける。1 なら今と同じ")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI 互換のサーバーの URL")
    ap.add_argument("--model-tag", default="dry", help="保存名に入れるモデルの呼び名（例 gemma4-12b）")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--extra-json", default="{}", help='リクエストに足す項目の JSON（例 \'{"top_k": 64}\'）')
    ap.add_argument("--tag", default="", help="保存名の末尾に付ける印（試し回しの区別用）")
    ap.add_argument("--dry-run", action="store_true", help="サーバーにつながず、偽の応答で回す")
    ap.add_argument("--parallel-groups", type=int, default=1,
                    help="同時に回す群の数。llama-server のスロット数（-np）を超えない値にする。1 なら群を順に回す")
    ap.add_argument("--personas-from", nargs="+", default=[],
                    help="人物像を LLM に書かせず、これらの回のフォルダのうち group{d:02d}_personas.json がある最初の"
                         "フォルダの一覧を使う（比べる相手とそろえる）")
    ap.add_argument("--out-root", default=str(OUT_ROOT), help="出力フォルダを作る場所（テスト用）")
    args = ap.parse_args(argv)
    if args.parallel_groups < 1:
        ap.error("--parallel-groups は 1 以上")
    if len(set(args.groups)) != len(args.groups):
        ap.error("--groups に同じ群が 2 回ある")
    if args.personas_from and not args.personas:
        ap.error("--personas-from は --personas（人数）と一緒に使う")
    if args.tot_branches < 1:
        ap.error("--tot-branches は 1 以上")
    if args.tot_branches > 1 and not args.react_checks:
        ap.error("--tot-branches 2 以上は --react-checks 1 以上と一緒に使う")
    return args


def run_trial(args: argparse.Namespace) -> Path:
    """1 つの種の回を最後まで回し、出力フォルダを返す

    群は --parallel-groups 本ずつ同時に回す（run_one_group を群ごとに 1 スレッド）。1 つの群が失敗したら、
    まだ始まっていない群は回さず、回っている群が終わるのを待ってから例外をそのまま投げる。

    Args:
        args: parse_args の戻り値

    Returns:
        出力フォルダ（{out_root}/{run_stem(...)}）
    """
    stem = run_stem(args.model_tag, args.N, args.seed, args.tag)
    out_dir = Path(args.out_root) / stem
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} に既に出力がある（取り違え防止）。--tag を変えるか、フォルダを消してから回す")
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = {"system_prompt": diary_system_prompt(args.diary_format, args.prompt_style)}
    if args.personas:
        prompts["persona_system_prompt"] = persona_menu_messages(0, args.personas, "", args.prompt_style)[0]["content"]
    if args.react_checks:
        prompts["react_tool_text"] = react_tool_text(args.react_checks, args.react_hint)
    (out_dir / "args.json").write_text(json.dumps({**vars(args), **prompts}, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    rates20, part20 = tg.load_rates20(), tg.load_participation20()
    writer = TableWriter(out_dir, args.groups, args.conditions)
    workers = min(args.parallel_groups, len(args.groups))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one_group, d, args, stem, out_dir, rates20[d], part20[d], writer)
                   for d in args.groups]
        try:
            for future in as_completed(futures):
                future.result()                  # 群のスレッドで起きた例外をここで投げ直す
        except BaseException:
            for future in futures:
                future.cancel()                  # まだ始まっていない群は回さない
            raise
    print(pd.DataFrame(writer.summary()).drop(columns=["stem"]).round(3).to_string(index=False), flush=True)
    print(f"[llm] 書いた: {out_dir}", flush=True)
    return out_dir


def main() -> None:
    """CLI"""
    run_trial(parse_args())


if __name__ == "__main__":
    main()
