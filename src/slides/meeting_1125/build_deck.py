"""
build_deck.py
=============
2026-11-25 の進捗報告（LLM で合成する手法）を、all-meeting.pptx の写しに書き込む。

ユーザーが作った下書き 8 枚（表紙「進捗報告2026-11-25」から「まとめ」まで）を見出しで探して本文を書き、
追加の 8 枚を末尾に作ってから下書きの間へ移す。原本（SRC_DECK）は上書きせず、写し（OUT_DECK）に保存する。
数値はすべて make_deck_data.py が書いた DATA_JSON から読む。言葉と構成は
docs/qa60/QA60_20261123_persona_mp_select.md にそろえる（1 日のうちにした人の割合は「行動者率」と書く）。

スライドの並び（★は追加）:

    進捗報告2026-11-25 → 進捗 → アイデア → ★関連研究 → ★関連研究: 各研究との比較 → 手法
    → ★手法: プロンプトの例 → ★手法: LLM が書いた 1 日の例 → ★手法: 選び直し → データセット → ★実験設定
    → 評価指標 → 結果: 集計表との MAE（下書きの「結果」） → ★結果: 2 段階学習との比較
    → ★結果: うまくいかなかった点 → まとめ

```mermaid
flowchart TD
    SRC["SRC_DECK<br/>all-meeting.pptx（原本）"] --> PRS["prs（読み込み）"]
    DATA["DATA_JSON<br/>make_deck_data.py"] --> D["data"]
    PRS --> FIND["find_drafts(prs)<br/>drafts[見出し]"]
    FIND --> FILL["fill_progress / fill_idea / fill_method / fill_dataset<br/>fill_metrics / fill_fit / fill_summary"]
    D --> FILL
    PRS --> NEW["slide_related_map / slide_related_table / slide_prompt / slide_day<br/>slide_selection / slide_setup / slide_vs_dgm / slide_failure"]
    D --> NEW
    NEW --> MOVE["move_after(prs, 追加のスライド, 下書き)"]
    MOVE --> NUM["copy_slide_number・set_slide_number_text"]
    FILL --> NUM
    NUM --> SAVE["prs.save(OUT_DECK)"]
```

使い方（リポジトリの直下で）:
    .venv/bin/python src/slides/meeting_1125/make_deck_data.py      # 先に 1 回
    .venv/bin/python src/slides/meeting_1125/build_deck.py           # 写しが既にあれば止まる
    .venv/bin/python src/slides/meeting_1125/build_deck.py --overwrite
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pptx
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.presentation import Presentation
from pptx.slide import Slide
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src（pyrightconfig の extraPaths と同じ）
from slides.meeting_1125.deck_parts import (  # noqa: E402
    BLACK, FILL_CODE, FILL_DATA, FILL_LLM, GRID, NAVY, WHITE, add_arrow, add_box, add_day_chart, add_label, add_line,
    add_note, add_table, add_text, copy_slide_number, fill_body_placeholder, move_after, new_slide,
    remove_body_placeholder, set_font, set_notes, set_slide_number_text, set_title, slide_title)

REPO = Path(__file__).resolve().parents[3]
SRC_DECK = Path("/Users/balane/Desktop/MurataLab/all-meeting.pptx")
OUT_DECK = SRC_DECK.with_name("all-meeting_2026-11-25.pptx")
DATA_JSON = REPO / "outputs" / "slides" / "meeting_1125" / "deck_data.json"
QA60_DOC = "docs/qa60/QA60_20261123_persona_mp_select.md"

DRAFT_COVER = "進捗報告2026-11-25"
DRAFT_TITLES = ["進捗", "アイデア", "手法", "データセット", "評価指標", "結果", "まとめ"]

REF_SA = "[1] Matsumura & Murata, IEEE SMC 2025"
# 関連研究の 2 枚の文献（番号はページごとに 1 から）。書誌は Write/Conferences/2027-6-29_PAKDD/survey/ochiai/ の各メモ
REFS_RELATED = [
    "[1] Matsumura & Murata, IEEE SMC 2025　[2] He et al., arXiv 2026",
    "[3] Tang et al., KDD 2026　[4] Bougie et al., arXiv 2026",
    "[5] Yan et al., arXiv 2026　[6] Liu et al., IEEE ITSC 2025",
]
REFS_RELATED_FULL = [
    "[1] Matsumura & Murata. Daily Activity Schedule Generation Based on Survey on Time Use and Leisure "
    "Activities in Japan. IEEE SMC 2025, pp. 456–461.",
    "[2] He et al. MobEvolve: An Agentic Self-Evolving Heuristic System for Interpretable Human Mobility "
    "Generation. arXiv:2606.01640, 2026.",
    "[3] Tang et al. LLMSynthor: Macro-Aligned Micro-Records Synthesis with Large Language Models. KDD 2026.",
    "[4] Bougie et al. CityReal: Human-Aligned Urban Behavior and City Dynamics Simulation with Large-Scale "
    "LLM Agents. arXiv:2608.16897, 2026.",
    "[5] Yan et al. Bridging Individual and Collective Realism in LLM-Based Human Mobility Simulation via "
    "Mobility Scaling-Law Guidance (COMPASS). arXiv:2602.16726, 2026.",
    "[6] Liu et al. Human Mobility Modeling with Household Coordination Activities Under Limited Information "
    "via Retrieval-Augmented LLMs. IEEE ITSC 2025.",
]

# 例の人の人物像（LLM が書いた英文）と、スライドに載せる和訳。英文が変わったら和訳も直す
PERSONA_EN = ("A salaryman at a major manufacturing firm in Tokyo who works a standard 9-to-5 with a long commute. "
              "His day is defined by a rigid office routine, followed by a train commute and a quiet evening of "
              "watching TV alone.")
PERSONA_JA = "東京の大手製造業の会社員．9 時〜17 時の定時勤務で，通勤が長い．夜はひとりで静かにテレビを見る"


# ---------------------------------------------------------------- 値の書き方

def pair(per_group: dict[str, dict[str, Any]], key: str, groups: list[int], digits: int = 2) -> str:
    """群ごとの値を「群 5 / 群 0」の順に並べた文字（例 0.91 / 0.94）。"""
    return " / ".join(f"{per_group[str(g)][key]:.{digits}f}" for g in groups)


def pm_pair(gen_only: dict[str, dict[str, float]], key: str, groups: list[int]) -> str:
    """6 回の平均 ± 標準偏差を「群 5 / 群 0」の順に並べた文字。"""
    return " / ".join(f"{gen_only[str(g)][key + '_mean']:.2f} ± {gen_only[str(g)][key + '_sd']:.2f}"
                      for g in groups)


def source_note(data: dict[str, Any], keys: list[str], extra: list[str] | None = None) -> str:
    """ノートに書く出どころ（出力のパス）と、数値を集めたコードの版。"""
    lines = ["出どころ（実験の出力。リポジトリ ScheduleAgent の直下から）:"]
    for k in keys:
        lines += [f"- {p}" for p in data["sources"][k]]
    lines += extra or []
    lines.append(f"数値は src/slides/meeting_1125/make_deck_data.py（{data['code_version']}）で集め，"
                 f"{QA60_DOC} の表と突き合わせた．")
    return "\n".join(lines)


# ---------------------------------------------------------------- 下書きを探す

def find_drafts(prs: Presentation) -> dict[str, Slide]:
    """下書きの表紙と、その後ろに続く 7 枚を見出しで探す。

    Returns:
        {"表紙": 表紙, "進捗": …, …, "まとめ": …}。

    Raises:
        RuntimeError: 表紙が 1 枚でない、後ろの見出しの並びが DRAFT_TITLES と違う、または下書きの後ろにスライドがあるとき。
    """
    slides = list(prs.slides)
    covers = [k for k, s in enumerate(slides) if slide_title(s) == DRAFT_COVER]
    if len(covers) != 1:
        raise RuntimeError(f"表紙「{DRAFT_COVER}」が {len(covers)} 枚ある")
    k0 = covers[0]
    following = slides[k0 + 1:]
    titles = [slide_title(s) for s in following]
    if titles != DRAFT_TITLES:
        raise RuntimeError(f"下書きの並びが想定と違う: {titles}")
    drafts = {"表紙": slides[k0]}
    drafts.update(dict(zip(DRAFT_TITLES, following)))
    return drafts


# ---------------------------------------------------------------- 下書きを埋める

def fill_progress(slide: Slide) -> None:
    """進捗：ユーザーの「LLMでの合成手法」の下に、今回の要点を 3 行足す。"""
    fill_body_placeholder(slide, [
        ("LLMでの合成手法", 0),
        ("LLM が書いた候補から，コードが 100 人を選ぶ手法を作った", 1),
        ("2 群で，選んだ 100 人の誤差が，標本誤差の床と同程度になった", 1),
        ("選び直しを MIP で厳密に解き，今の選び方で最適だと確かめた", 1),
    ])
    set_notes(slide, f"まとめのもと：{QA60_DOC}（2026-11-23）．群 5 は有業の男性 35〜44 歳，群 0 は無業の男性 15〜24 歳")


def fill_idea(slide: Slide, data: dict[str, Any]) -> None:
    """アイデア：集計表が決めない部分を何で埋めるか（SA・2 段階学習・本手法）と、LLM に割合を任せない理由。"""
    remove_body_placeholder(slide)
    q = data["quoted"]["sa_switches"]
    rf = data["rates_first_sleep"]
    add_text(slide, [
        "集計表が決めるのは，時刻別行動者率と行動者率（1 日のうちにした人の割合）だけ",
        "活動の順序・回数・継続時間は決まらない．この空白を何で埋めるかで，手法が分かれる",
    ], left=0.5, top=1.15, width=12.3, height=1.0, size=20)

    boxes = [
        ([("SA [1]", 20, True), ("人手の規則と目的関数", 18, False)], FILL_DATA, False,
         f"設定しだいで，切り替え回数が\n{q['N100_K1e5']}〜{q['N2000_K1e4']} 回と動く"),
        ([("2 段階学習", 20, True), ("米国の個票（ATUS）", 18, False)], FILL_DATA, False,
         "対象の国とは別の国の個票が要る"),
        ([("本手法", 20, True), ("LLM の知識", 18, False)], NAVY, True, "規則も個票も使わない"),
    ]
    for k, (lines, fill, dark, caption) in enumerate(boxes):
        x = 0.6 + k * 4.15
        add_box(slide, x, 2.3, 3.85, 1.05, lines, fill=fill, text_color=WHITE if dark else BLACK, border=not dark)
        add_label(slide, caption, x, 3.42, 3.85, 0.7, size=16, align=PP_ALIGN.CENTER)

    add_text(slide, [
        "LLM は「起床 → 身支度 → 食事 → 通勤」のような 1 日のつながりを，大量の文章から知っている",
        f"ただし割合は守れない：時刻別行動者率を見せると，6〜7 時の睡眠が "
        f"{rf['generated_pct']:.0f}%（集計表 {rf['survey_pct']:.0f}%）",
        "そこで LLM には 1 人分の並びだけを書かせ，割合はコードの側で集計表に合わせる",
    ], left=0.5, top=4.3, width=12.3, height=2.0, size=20)
    add_note(slide, f"{REF_SA}．数値は実験の出力（出どころはノート）")
    set_notes(slide, source_note(data, ["rates_first_sleep"], [
        f"切り替え回数（28 群を ATUS の構成で加重した平均）：SA の群 100 人・K = 10⁵ で {q['N100_K1e5']} 回，"
        f"群 2,000 人・K = 10⁴ で {q['N2000_K1e4']} 回，米国 ATUS の個票は {q['atus']} 回．"
        "DomainTransfer_trial の SA_K100000_N100_results.md §1（QA60 1-4）",
        f"睡眠：LLM だけ（メモリなし）に群 5 の時刻別行動者率を 1 人目から見せた 100 人の，06:00〜07:00 に睡眠の割合 "
        f"{rf['generated_pct']:.1f}%．集計表は {rf['survey_pct']:.1f}%",
    ]))


def fill_method(slide: Slide, data: dict[str, Any]) -> None:
    """手法：全体の流れの図（① 人物像 → ② 1 人ずつ書く ⇄ メモリ → 候補 → ③ 選び直し → 出力）。"""
    remove_body_placeholder(slide)
    st = data["settings"]
    y1, y2, h, w = 1.35, 3.15, 1.1, 2.2
    xs = [0.45, 3.0, 5.55, 8.1, 10.65]
    row1 = [
        ([("① 人物像を書く", 18, True), (f"LLM・群ごとに {st['personas']} 人", 14, False)], FILL_LLM),
        ([("② 1 人ずつ書く", 18, True), (f"LLM・{st['N']} 人×{st['n_runs']} 回", 14, False)], FILL_LLM),
        ([("候補", 18, True), (f"{st['N'] * st['n_runs']} 人分の 1 日", 14, False)], FILL_DATA),
        ([(f"③ {st['n_pick']} 人を選ぶ", 18, True), ("コード", 14, False)], FILL_CODE),
        ([("出力", 18, True), (f"{st['n_pick']} 人分の 1 日", 14, False)], FILL_DATA),
    ]
    for x, (lines, fill) in zip(xs, row1):
        add_box(slide, x, y1, w, h, lines, fill=fill)
    for x_left, x_right in zip(xs[:-1], xs[1:]):
        add_arrow(slide, x_left + w, y1 + h / 2, x_right, y1 + h / 2)

    # メモリ（② の下）と集計表（候補と ③ の下）
    add_box(slide, xs[1], y2, w, h, [("メモリ", 18, True), ("集計表との差", 14, False), ("1 人ぶんの条件", 14, False)],
            fill=FILL_CODE)
    x_t, w_t = 6.1, 3.4
    add_box(slide, x_t, y2, w_t, h, [("集計表", 18, True), ("時刻別行動者率・行動者率", 14, False)], fill=FILL_DATA)
    add_arrow(slide, xs[1] + 0.55, y1 + h, xs[1] + 0.55, y2)            # ② → メモリ
    add_arrow(slide, xs[1] + 1.65, y2, xs[1] + 1.65, y1 + h)            # メモリ → ②
    add_label(slide, "書いた人を確定", 1.2, y1 + h + 0.15, 2.3, 0.35, size=14, align=PP_ALIGN.RIGHT)
    add_label(slide, "次の人へ", xs[1] + 1.75, y1 + h + 0.15, 1.3, 0.35, size=14)
    add_arrow(slide, x_t, y2 + h / 2, xs[1] + w, y2 + h / 2)            # 集計表 → メモリ
    add_arrow(slide, 9.0, y2, 9.0, y1 + h)                              # 集計表 → ③

    add_text(slide, [
        "LLM（Gemma 4 12B）は 1 人分の 1 日の並びを書く．重みは固定し，学習しない",
        "メモリ：確定した人の集計と集計表の差を，英語の文にしたもの",
        "1 人ぶんの条件：次の 1 人に付ける「今日は家事をしない」などの指示",
        "集団の割合は，書く途中はメモリが，書いた後は選び直しが集計表に近づける",
    ], left=0.5, top=4.6, width=12.3, height=2.0, size=20)
    set_notes(slide, "\n".join([
        "② は群ごとに 100 人ずつ書き，種を変えて 6 回（種 42〜47）．メモリは回ごとに 0 人から作り直す．",
        f"最初の {st['warmup']} 人はメモリなし（集計が粗すぎるため）．1 人ぶんの条件は {st['person_lines']} 行まで．",
        "コード：src/llm_memory_trial.py（generate_group・memory_day_text・person_conditions），"
        "src/pool_coverage.py（greedy_pick・swap_refine），src/mip_select.py．",
    ]))


def fill_dataset(slide: Slide) -> None:
    """データセット：使う 2 つの集計表と、群・活動の分け方。"""
    remove_body_placeholder(slide)
    add_table(slide, [
        ["集計表", "内容", "1 群あたりの大きさ"],
        ["第 8-1 表（時間帯編）", "平日の時刻別行動者率\n15 分ごとに，その活動をしていた人の割合", "20 活動 × 96 スロット"],
        ["第 70-3 表（生活時間編）", "平日の行動者率\n1 日のうちにその活動をした人の割合", "20 活動"],
    ], left=0.45, top=1.2, col_widths=[3.7, 5.7, 3.0], size=18, row_h=0.5)
    add_text(slide, [
        "社会生活基本調査 2021（総務省統計局）の公表された集計表 2 つだけを使う．個票は使わない",
        "群：性 2 × 年齢 7 区分（15〜24 歳 … 75 歳以上）× 就業状態 2 ＝ 28 群",
        "活動は調査の 20 分類．1 日は 04:00 から翌 04:00（集計表と同じ）",
        "2 段階学習と比べるときだけ，20 分類を共通の 12 分類にまとめる",
    ], left=0.5, top=3.45, width=12.3, height=2.5, size=20)
    set_notes(slide, "\n".join([
        "読み込み：src/stula_targets.py（rates20 (28, 20, 96)・part20 (28, 20)）．"
        "DomainTransfer_trial の sa_targets.py の写しで，同じ値が返ることをテスト g で確かめている．",
        "時刻別行動者率の表は年齢が 5 歳 15 区分なので，10 歳の 7 区分にまとめた（AGE15_TO_7）．",
        "群の番号は d = 14g + 2a + e（g：性，a：年齢 7 区分，e：就業状態）．",
    ]))


def fill_metrics(slide: Slide, data: dict[str, Any]) -> None:
    """評価指標：2 表の MAE と床。"""
    remove_body_placeholder(slide)
    groups = data["groups"]
    floor = data["fit20"]["floor"]
    add_table(slide, [
        ["指標", "定義（単位は pt ＝ 割合 × 100）", "床（群 5 / 群 0）"],
        ["時刻別行動者率の MAE", "100 人の時刻別行動者率と集計表の差の絶対値を，\n20 活動 × 96 スロットで平均",
         pair(floor, "rate", groups)],
        ["行動者率の MAE", "100 人の行動者率と集計表の差の絶対値を，\n20 活動で平均", pair(floor, "part", groups)],
    ], left=0.45, top=1.2, col_widths=[3.3, 6.4, 2.7], size=18, row_h=0.5)
    add_text(slide, [
        "合格の線は「床と同程度」．床より下まで合わせることは求めない",
        "床：集計表どおりの分布から 100 人を独立に引いたときの MAE の期待値（式で計算）",
        ("本物の標本でも，この程度はずれる", 1),
        "2 段階学習とは 12 分類にまとめて比べる（行動者率は 1 対 1 で対応する 7 活動だけ）",
    ], left=0.5, top=3.2, width=12.3, height=2.4, size=20)
    add_note(slide, "床の値は式で計算（正規近似）．ほかのスライドの MAE は実験の出力")
    set_notes(slide, "\n".join([
        "MAE_rate = 100/(20·96) Σ_c Σ_s |Ã_cs − A*_cs|，MAE_part = 100/20 Σ_c |P̃_c − P*_c|．",
        "床 F = 100/(20·96) Σ_c Σ_s sqrt(2 A*(1 − A*) / (π n))（行動者率も同じ式）．"
        "src/schedule_metrics.py の floor_mae_pt．",
    ] + [source_note(data, ["fit"])]))


def fill_fit(slide: Slide, data: dict[str, Any]) -> None:
    """結果: 集計表との MAE（20 分類）。見出しを「結果」から書き換える。"""
    set_title(slide, "結果: 集計表との MAE")
    remove_body_placeholder(slide)
    g = data["groups"]
    f = data["fit20"]
    go = data["gen_only"]
    st = data["settings"]
    sa_part = [f["sa"][str(x)]["part"] for x in g]
    prop_part = [f["proposed"][str(x)]["part"] for x in g]
    ratio = max(p / s for p, s in zip(prop_part, sa_part))
    if ratio > 1 / 3:
        raise RuntimeError("行動者率の MAE が SA の 3 分の 1 を超えた．本文を直す")
    add_table(slide, [
        ["手法", "時刻別行動者率の MAE", "行動者率の MAE"],
        ["床（100 人，式で計算）", pair(f["floor"], "rate", g), pair(f["floor"], "part", g)],
        [f"**提案手法（{st['N'] * st['n_runs']} 人分から {st['n_pick']} 人）**",
         f"**{pair(f['proposed'], 'rate', g)}**", f"**{pair(f['proposed'], 'part', g)}**"],
        [f"提案手法の生成だけ（1 回 {st['N']} 人）\n{st['n_runs']} 回の平均 ± 標準偏差", pm_pair(go, "rate", g),
         pm_pair(go, "part", g)],
        ["LLM だけ（メモリ・人物像なし）", pair(f["llm_only"], "rate", g), pair(f["llm_only"], "part", g)],
        ["SA [1]", pair(f["sa"], "rate", g), pair(f["sa"], "part", g)],
    ], left=0.45, top=1.2, col_widths=[4.6, 3.9, 3.9], size=18, row_h=0.5)
    add_text(slide, [
        "**選んだ 100 人は，2 表とも床と同程度まで合った**",
        "行動者率の MAE は SA の 3 分の 1 以下",
        "時刻別行動者率は SA のほうが小さい：SA は各スロットの人数を表どおりに置く",
        "1 回の生成だけでは床に届かない．6 回分から選び直して届いた",
    ], left=0.5, top=4.5, width=12.3, height=1.9, size=20)
    add_note(slide, ["値は pt（群 5 / 群 0，各 100 人，20 分類）．床は式で計算，ほかは実験の出力",
                     f"{REF_SA}（K = 10⁵，群 100 人，種 42）"], top=6.55)
    set_notes(slide, source_note(data, ["fit"]))


def fill_summary(slide: Slide, data: dict[str, Any]) -> None:
    """まとめ：結果・課題・次の作業。"""
    st = data["settings"]
    fill_body_placeholder(slide, [
        ("LLM が書いた候補から，コードが 100 人を選ぶ手法を作った", 0),
        ("人物像を添えて 1 人ずつ書く．規則も個票も使わない", 1),
        (f"2 群で，{st['N'] * st['n_runs']} 人分から選んだ 100 人が 2 表とも床と同程度", 0),
        ("行動者率の MAE は SA の 3 分の 1 以下", 1),
        ("12 分類の時刻別行動者率は 2 段階学習と同程度", 1),
        ("課題：夕方の身の回りの用事が候補にほとんど無い", 0),
        ("次：6 回で足りるかの確認（種 48〜51），28 群への拡大", 0),
    ])
    set_notes(slide, "次の作業の見積もり（QA60 7-5）：種 48〜51 の追加は M5 で約 4 時間，"
                     "28 群への拡大は 1 群 6 回で約 3 時間（残り 26 群で約 3 日）")


# ---------------------------------------------------------------- 追加のスライド

def slide_related_map(prs: Presentation) -> Slide:
    """関連研究：立ち位置の図。横＝表が決めない部分を何で埋めるか、縦＝合わせる集計量の細かさ。"""
    s = new_slide(prs, "関連研究")
    x0, y0, row_h = 2.75, 1.2, 1.6
    col_w = [2.9, 3.25, 3.9]                       # 人手の規則・個票・LLM の知識（LLM の列に 4 つ置く）
    col_x = [x0 + sum(col_w[:c]) for c in range(4)]
    # 6 つの区画の罫線
    for x in col_x:
        add_line(s, x, y0, x, y0 + 2 * row_h)
    for r in range(3):
        add_line(s, x0, y0 + r * row_h, col_x[-1], y0 + r * row_h)
    # 縦軸（行の見出し）と横軸（列の見出し）
    add_box(s, 0.45, y0 + 0.1, 2.2, row_h - 0.2, [("細かい", 18, True), ("20 活動 ×", 14, False),
                                                  ("96 スロット", 14, False), ("群ごと", 14, False)],
            fill=WHITE, border=False)
    add_box(s, 0.45, y0 + row_h + 0.1, 2.2, row_h - 0.2, [("粗い", 18, True), ("分布・時間配分", 14, False),
                                                          ("移動の法則", 14, False)], fill=WHITE, border=False)
    for c, name in enumerate(["人手の規則", "個票", "LLM の知識"]):
        add_label(s, name, col_x[c], y0 + 2 * row_h + 0.05, col_w[c], 0.4, size=18, bold=True,
                  align=PP_ALIGN.CENTER)
    add_label(s, "↑ 合わせる集計量", 0.45, y0 + 2 * row_h + 0.05, 2.25, 0.4, size=16)
    add_label(s, "集計表が決めない部分を何で埋めるか →", x0, y0 + 2 * row_h + 0.45, sum(col_w), 0.4, size=16,
              align=PP_ALIGN.CENTER)

    def cell_x(c: int, w: float) -> float:
        return col_x[c] + (col_w[c] - w) / 2

    def cell_y(r: int, h: float) -> float:
        return y0 + r * row_h + (row_h - h) / 2

    add_box(s, cell_x(0, 2.2), cell_y(0, 0.6), 2.2, 0.6, [("SA [1]", 16, True)], fill=FILL_DATA)
    add_box(s, cell_x(1, 2.6), cell_y(0, 0.8), 2.6, 0.8, [("2 段階学習", 16, True), ("これまでの報告", 14, False)],
            fill=FILL_DATA)
    add_box(s, cell_x(1, 2.6), cell_y(1, 0.8), 2.6, 0.8, [("MobEvolve [2]", 16, True), ("24 スロット・5 活動", 14, False)],
            fill=FILL_DATA)
    add_box(s, cell_x(2, 2.9), cell_y(0, 0.95), 2.9, 0.95, [("本研究", 20, True), ("20 活動 × 96 スロット", 14, False)],
            fill=NAVY, text_color=WHITE, border=False)
    llm_studies = [("LLMSynthor", "[3]"), ("CityReal", "[4]"), ("COMPASS", "[5]"), ("HouseholdRAG", "[6]")]
    box_w, box_h = 1.8, 0.62
    for k, (name, ref) in enumerate(llm_studies):
        r, c = divmod(k, 2)
        add_box(s, col_x[2] + 0.1 + c * (box_w + 0.1), y0 + row_h + 0.13 + r * (box_h + 0.1), box_w, box_h,
                [(name, 14, False), (ref, 12, False)], fill=FILL_LLM)

    add_text(s, ["LLM の知識で埋めて，96 スロットの時刻別行動者率に群ごとに合わせる研究は，調べた範囲に無い"],
             left=0.5, top=5.35, width=12.3, height=0.6, size=20)
    add_note(s, REFS_RELATED, top=6.15)
    set_notes(s, "\n".join([
        "整理の軸は QA60 2-5（表が決めない部分の出所・合わせる集計量）．調べた範囲は LLM_MAP の 126 本"
        "（/Users/balane/Desktop/MurataLab/Write/Conferences/2027-6-29_PAKDD/docs/LLM_MAP.md，2026-10-15 時点）．",
        "IPF などの「人手の規則 × 粗い集計量」の区画は，この図では扱っていない．",
    ] + REFS_RELATED_FULL))
    return s


def slide_related_table(prs: Presentation) -> Slide:
    """関連研究: 各研究との比較（表）。最後の行が本研究。"""
    s = new_slide(prs, "関連研究: 各研究との比較")
    add_table(s, [
        ["研究", "表が決めない部分を\n何で埋めるか", "合わせる集計量", "合わせ方", "使うデータ"],
        ["SA [1]", "人手の規則・目的関数", "時刻別行動者率・行動者率", "構成上満たす＋焼きなまし", "集計表"],
        ["2 段階学習", "米国の個票", "時刻別行動者率", "第二段階の学習", "集計表・米国の個票"],
        ["MobEvolve [2]", "個票＋LLM が書く規則", "時刻別の活動分布\n（24 スロット・5 活動）", "規則の自己改良", "個票"],
        ["LLMSynthor [3]", "LLM の知識", "周辺分布・分割表", "差を LLM に返して記録を足す", "集計値"],
        ["CityReal [4]", "LLM の知識", "4 分類の時間配分ほか", "指示文の探索（MCTS）", "集計値・非公開調査"],
        ["COMPASS [5]", "LLM の知識", "移動のスケーリング則", "人物像・制約を書き足す", "軌跡・分布の値"],
        ["HouseholdRAG [6]", "LLM の知識", "活動連鎖の長さ", "差を返す＋検索（RAG）", "集計値"],
        ["**本研究**", "**LLM の知識**", "**時刻別行動者率・行動者率**", "**メモリ＋候補の選び直し**", "**集計表**"],
    ], left=0.45, top=1.15, col_widths=[1.95, 2.35, 2.95, 3.0, 2.15], size=15, row_h=0.42, center=False)
    add_text(s, [
        "最も近いのは LLMSynthor：集計との差を LLM に返し，記録を足していく",
        "本研究は LLM に 1 人分の 1 日を書かせ，集計表に合わせる最後の段はコードが選ぶ",
    ], left=0.5, top=5.45, width=12.3, height=0.8, size=18, space_after=2)
    add_note(s, REFS_RELATED, top=6.25)
    set_notes(s, "\n".join([
        "表の中身は QA60 2-4・2-5 と，各論文のメモ（Write/Conferences/2027-6-29_PAKDD/survey/ochiai/ の "
        "R1-018・R1-030・R1-039・R1-020・273・321）から．",
        "CityReal：集計表（社会生活基本調査の 4 分類の時間配分）と非公開の移動の統計に合わせ，人物像は非公開の調査から作る．",
        "COMPASS：回転半径・滞在時間・訪問頻度の分布（またはそのパラメータ）に合わせる．",
    ] + REFS_RELATED_FULL))
    return s


def prompt_excerpt(message: str, persona: str) -> list[tuple[str, str, int]]:
    """user のメッセージから、スライドに載せる行を選ぶ（(印, 文, 段)）。

    選ぶ行はメッセージにそのまま含まれていることを確かめる。省いたところは (...) と書く。

    Raises:
        RuntimeError: 選ぶ行がメッセージに無いとき。
    """
    lines = message.split("\n")

    def find(prefix: str) -> str:
        hit = [line for line in lines if line.startswith(prefix)]
        if len(hit) != 1:
            raise RuntimeError(f"「{prefix}」で始まる行が {len(hit)} 行ある")
        return hit[0]

    person = find("Person: ")
    memory_head = find("MEMORY. ")
    hours_head = find("Hours with the largest differences")
    first_sentence = persona.split(". ")[0] + "."
    if not find("About this individual").endswith(persona):
        raise RuntimeError("人物像の行が jsonl の persona と違う")
    return [
        ("①", person.split(" (")[0] + " (...).", 0),
        ("②", f"About this individual (...): {first_sentence} (...)", 0),
        ("③", memory_head.split(" Compared")[0] + " (...)", 0),
        ("", find("Too MANY people so far are doing:"), 1),
        ("", find("- Housework: "), 2),
        ("", find("- Personal care: "), 2),
        ("", "(...)", 2),
        ("④", hours_head.split(" (")[0] + " (...):", 0),
        ("", lines[lines.index(hours_head) + 1], 2),
        ("", "(...)", 2),
        ("⑤", find("This person (so that"), 0),
        ("", find("- does not do Housework"), 2),
        ("", find("- does not do Personal care"), 2),
        ("", "(...)", 2),
        ("", find("- During "), 2),
    ]


def add_excerpt(slide: Slide, items: list[tuple[str, str, int]], left: float, top: float, width: float,
                height: float, size: float = 14) -> None:
    """プロンプトの抜粋を、ぶら下げの字下げを付けて置く（白地に薄い枠）。

    Args:
        slide: 置くスライド。
        items: (印, 文, 段)。印（①〜⑤）は太字。段 0 は印の後ろ、段 1・2 はさらに字下げする。
        left, top, width, height: 枠の位置と大きさ（inch）。
        size: 文字の大きさ（pt）。
    """
    frame = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    frame.fill.solid()
    frame.fill.fore_color.rgb = WHITE
    frame.line.color.rgb = GRID
    frame.line.width = Pt(1.0)
    frame.shadow.inherit = False
    box = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.08), Inches(width - 0.2), Inches(height - 0.16))
    tf = box.text_frame
    tf.word_wrap = True
    indent = {0: 0.0, 1: 0.35, 2: 0.55}
    for k, (mark, text, level) in enumerate(items):
        para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p_pr = para._p.get_or_add_pPr()
        start = indent[level]
        hang = 0.35 if level == 0 else 0.15         # 折り返した行を、文の頭にそろえる
        p_pr.set("marL", str(int(Inches(start + hang))))
        p_pr.set("indent", str(-int(Inches(hang))))
        para.space_after = Pt(1)
        if mark:
            run = para.add_run()
            run.text = mark + " "
            set_font(run.font, size, bold=True)
        run = para.add_run()
        run.text = text
        set_font(run.font, size)


def slide_prompt(prs: Presentation, data: dict[str, Any]) -> Slide:
    """手法: プロンプトの例（例の人に渡した user のメッセージの抜粋と、各部分の説明）。"""
    s = new_slide(prs, "手法: プロンプトの例")
    ex = data["example"]
    add_excerpt(s, prompt_excerpt(ex["user_message"], ex["persona"]), left=0.45, top=1.2, width=8.55, height=4.5)
    n_before = ex["i"]
    add_text(s, [
        "**①** 群（性・年齢・就業状態）",
        f"**②** 人物像（LLM が群ごとに書いた {data['settings']['personas']} 人の 1 人）",
        f"**③** メモリ：行動者率の差（確定した {n_before} 人と集計表）",
        "**④** メモリ：1 時間ごとの差（多すぎる活動と足りない活動の組）",
        "**⑤** 1 人ぶんの条件（残りの人数で集計表に届くように，確率で引く）",
    ], left=9.15, top=1.2, width=3.8, height=4.2, size=18, bullet=False, space_after=10)
    add_text(s, ["英語で渡す（system には調査の書式・20 活動の定義・出力の形を書く）"],
             left=9.15, top=5.35, width=3.8, height=1.0, size=16, bullet=False)
    add_note(s, f"群 5，種 {ex['seed']} の {ex['i'] + 1} 人目に渡した user のメッセージ（実際の文）．(...) は省略")
    set_notes(s, source_note(data, ["example"], [
        "user のメッセージは，jsonl の memory と persona を src/llm_memory_trial.py の build_messages に渡して組み直した．",
        "この人は条件にすべて従い，R1〜R4 の違反が無く，同じ 1 日が選んだ 100 人に入っている（make_deck_data.py で確認）．",
    ]))
    return s


def slide_day(prs: Presentation, data: dict[str, Any]) -> Slide:
    """手法: LLM が書いた 1 日の例（プロンプトの例と同じ人）。"""
    s = new_slide(prs, "手法: LLM が書いた 1 日の例")
    ex = data["example"]
    if ex["persona"] != PERSONA_EN:
        raise RuntimeError("例の人の人物像が PERSONA_EN と違う．和訳 PERSONA_JA も直す")
    add_text(s, [f"人物像：{PERSONA_JA}"], left=0.5, top=1.15, width=12.3, height=0.5, size=18, bullet=False)
    add_day_chart(s, ex["slots"], left=0.45, top=1.85, label_w=3.2, plot_w=9.1, row_h=0.44, bar_h=0.3, size=16)
    add_text(s, [
        "**睡眠は夜の 1 回，通勤は朝夕の 2 回，仕事は昼食をはさむだけ**（R1〜R4 の違反なし）",
        "条件「今日は身の回りの用事をしない」に従い，入浴などが 1 日を通して無い（→ うまくいかなかった点）",
    ], left=0.5, top=5.05, width=12.3, height=1.3, size=20)
    add_note(s, f"群 5，種 {ex['seed']} の {ex['i'] + 1} 人目（前のスライドと同じ人）．選んだ 100 人に同じ 1 日が入っている")
    seg_text = "，".join(f"{x['start']}〜{x['end']} {x['activity']}" for x in ex["segments"])
    set_notes(s, source_note(data, ["example"], [
        f"人物像（LLM が書いた英文）：{ex['persona']}",
        f"区間：{seg_text}",
    ]))
    return s


def slide_selection(prs: Presentation, data: dict[str, Any]) -> Slide:
    """手法: 選び直し（目的の式・解き方・MIP での確認・何回分で床に届くか）。"""
    s = new_slide(prs, "手法: 選び直し")
    st = data["settings"]
    mip = data["mip"]
    g = data["groups"]
    w = st["day_weight"]
    w_text = "" if w == 1.0 else f"{w:g} × "
    add_box(s, 0.45, 1.2, 12.4, 1.05, [
        (f"候補 {st['N'] * st['n_runs']} 人分から {st['n_pick']} 人の組 S を選び，次の目的を最小にする", 16, False),
        (f"max(0, 時刻別行動者率の MAE(S) − 床) ＋ {w_text}max(0, 行動者率の MAE(S) − 床)", 20, True),
    ], fill=FILL_CODE)
    if any(mip["objective"][str(x)]["mip"] > 1e-9 or mip["objective"][str(x)]["greedy_swap"] > 1e-9 for x in g):
        raise RuntimeError("600 人分の目的が 0 でない群がある．本文を直す")
    unreach0 = mip["reach"]["0"]["5"]
    add_text(s, [
        "床：集計表どおりの分布から 100 人を引いても残る誤差．床より下までは合わせない",
        f"解き方：目的が最も下がる人を 1 人ずつ足し（貪欲法），その後に入れ替える（{st['swap_passes']} 周）",
        "MIP（HiGHS）で厳密に解いても目的は両群とも 0 で，貪欲法と同じ → 選び方は詰まりではない",
        f"候補が少ないと届かない：群 0 は 5 回分の {unreach0['n']} 組のうち {unreach0['unreachable']} 組が，"
        "どう選んでも届かない",
    ], left=0.5, top=2.4, width=12.3, height=2.0, size=20)

    def cell(r: dict[str, int]) -> str:
        text = f"{r['reached']} / {r['n']} 組"
        return text + (f"（{r['undetermined']} 組は未確定）" if r["undetermined"] else "")

    rows = [["候補（回数）", "群 5：床に届いた組", "群 0：床に届いた組"]]
    for n_src in ("4", "5", "6"):
        rows.append([f"{n_src} 回（{int(n_src) * st['N']} 人分）"] + [cell(mip["reach"][str(x)][n_src]) for x in g])
    add_table(s, rows, left=0.45, top=4.5, col_widths=[3.0, 4.3, 4.3], size=18, row_h=0.42)
    add_note(s, [f"届いた組 = 2 表とも床以下になる 100 人が見つかった組．未確定 = {mip['time_limit']:.0f} 秒で打ち切り",
                 f"4・5 回は，6 回のうち使う回を変えた {mip['repeats']} 組．値は実験の出力"], top=6.55)
    set_notes(s, source_note(data, ["mip"], [
        "届かない組のうち，MIP の下界が 0 より大きい組は「どう選んでも届かない」と数えた．",
        "式は QA60 4-8f．w は行動者率の項の重み（今回は 1）．",
    ]))
    return s


def slide_setup(prs: Presentation, data: dict[str, Any]) -> Slide:
    """実験設定：対象の群・LLM・推論・生成・選び直し・比較手法・計算環境を 1 枚の表に。"""
    s = new_slide(prs, "実験設定")
    st = data["settings"]
    tm = data["timing"]
    g = data["groups"]
    sec = " / ".join(f"{tm[str(x)]['mean_sec']:.1f}" for x in g)
    hours = " / ".join(f"{tm[str(x)]['total_hours']:.1f}" for x in g)
    add_table(s, [
        ["項目", "設定"],
        ["対象の群", "群 5（有業の男性 35〜44 歳），群 0（無業の男性 15〜24 歳）"],
        ["LLM", f"Gemma 4 12B（指示調整版，Google 公式の 4 bit 量子化，約 {data['quoted']['gguf_gb']:.1f} GB）．"
                "重みは固定"],
        ["推論", f"llama.cpp．温度 {st['temperature']:.1f}，top_p {st['top_p']:g}，top_k {st['sampling_top_k']}，"
                f"出力は 1 人 {st['max_tokens']:,} トークンまで"],
        ["生成", f"{st['N']} 人 × {st['n_runs']} 回（種 {st['seeds'][0]}〜{st['seeds'][-1]}）．"
                f"人物像は 1 回 {st['personas']} 人．最初の {st['warmup']} 人はメモリなし．条件は {st['person_lines']} 行まで"],
        ["選び直し", f"候補 {st['N'] * st['n_runs']} 人分から {st['n_pick']} 人．2 表の重みは 1 : {st['day_weight']:g}\n"
                    f"貪欲法 → 入れ替え {st['swap_passes']} 周．厳密解は MIP（HiGHS）"],
        ["比較手法", "SA [1]：K = 10⁵，群 100 人，種 42\n"
                    "2 段階学習：LSTM の Pre-trained・Fine-tuned（種 42，各群の先頭 100 人）\n"
                    "LLM だけ：メモリ・人物像なし（種 42，100 人）"],
        ["計算環境", f"生成：Apple M5 Pro（メモリ 24 GB）．1 人 {sec} 秒\n"
                    f"群あたり {st['N'] * st['n_runs']} 人分で {hours} 時間．選び直し・採点は M4（Python 3.14）"],
    ], left=0.45, top=1.2, col_widths=[2.0, 10.4], size=16, row_h=0.42, center=False)
    add_note(s, [REF_SA, "設定は各出力の args.json，時間は生成の記録（jsonl）から．値は群 5 / 群 0 の順"], top=6.55)
    set_notes(s, source_note(data, ["settings"], [
        "LLM のファイル：gemma-4-12b-it-qat-q4_0.gguf（llama-server を -c 8192 -np 1 --reasoning off で起動）．",
        "メモリに挙げる個数 top_k = 6，差の下限 min_gap = 0.03，形式が違うときの書き直しは 3 回まで．",
    ]))
    return s


def slide_vs_dgm(prs: Presentation, data: dict[str, Any]) -> Slide:
    """結果: 2 段階学習との比較（12 分類）。"""
    s = new_slide(prs, "結果: 2 段階学習との比較")
    g = data["groups"]
    f = data["fit12"]
    add_table(s, [
        ["手法", "個票", "時刻別行動者率の MAE", "行動者率の MAE\n（7 活動）"],
        ["床（100 人，式で計算）", "—", pair(f["floor"], "rate", g), "—"],
        ["**提案手法**", "**使わない**", f"**{pair(f['proposed'], 'rate', g)}**", f"**{pair(f['proposed'], 'part', g)}**"],
        ["SA [1]", "使わない", pair(f["sa"], "rate", g), pair(f["sa"], "part", g)],
        ["2 段階学習 Pre-trained（LSTM）", "米国", pair(f["pre"], "rate", g), pair(f["pre"], "part", g)],
        ["2 段階学習 Fine-tuned（LSTM）", "米国", pair(f["fine"], "rate", g), pair(f["fine"], "part", g)],
    ], left=0.45, top=1.2, col_widths=[4.6, 1.6, 3.1, 3.1], size=18, row_h=0.5)
    add_text(s, [
        "**時刻別行動者率は Fine-tuned と同程度，行動者率は Fine-tuned より小さい**",
        "提案手法は，個票も学習も使わずにこの水準に届いた",
        "Fine-tuned は時刻別行動者率だけで更新しており，行動者率は学習に使っていない",
    ], left=0.5, top=4.6, width=12.3, height=1.5, size=20)
    add_note(s, ["値は pt（群 5 / 群 0，各 100 人，12 分類）．行動者率は 1 対 1 で対応する 7 活動だけ",
                 "2 段階学習は種 42 の各群の先頭 100 人．床は式で計算，ほかは実験の出力",
                 REF_SA], top=6.25)
    set_notes(s, source_note(data, ["fit"], [
        "2 段階学習の生成物：outputs/dgm_pools/lstm_stage{1,2}_seed42_n100_pool.npz（各群 2,000 人の先頭 100 人）．",
    ]))
    return s


def slide_failure(prs: Presentation, data: dict[str, Any]) -> Slide:
    """結果: うまくいかなかった点（夕方の身の回りの用事と、1 人ぶんの条件の逆向き）。"""
    s = new_slide(prs, "結果: うまくいかなかった点")
    pc = data["personal_care"]
    g = data["groups"]
    for x in g:
        if not pc[str(x)]["pool_participation"] > pc[str(x)]["survey_participation"]:
            raise RuntimeError("候補の行動者率が集計表を上回っていない群がある．本文を直す")

    def cells(set_name: str) -> list[str]:
        return [" / ".join(f"{pc[str(x)][set_name][k]:.1f}" for x in g) for k in range(len(pc["hours"]))]

    add_label(s, "夕方の身の回りの用事（入浴など）の時刻別行動者率（%，群 5 / 群 0）", 0.45, 1.15, 12.4, 0.4,
              size=18, bold=True)
    add_table(s, [
        [""] + [f"{h} 時台" for h in pc["hours"]],
        ["集計表"] + cells("survey"),
        [f"候補 {pc['5']['n_diaries']} 人分"] + cells("pool"),
        ["選んだ 100 人"] + cells("selected"),
    ], left=0.45, top=1.6, col_widths=[3.4, 3.0, 3.0, 3.0], size=18, row_h=0.45)
    mt = " / ".join(str(pc[str(x)]["memory_too_few_evening"]) for x in g)
    dn = " / ".join(str(pc[str(x)]["condition_does_not"]) for x in g)
    add_text(s, [
        "**候補にほとんど無いので，選び直しても埋まらない**",
        f"原因の一部：メモリは {mt} 人分で「夕方に身の回りの用事が足りない」と書いた",
        f"ところが 1 人ぶんの条件は {dn} 人分に「今日はしない」を付け，逆向きに押した",
        ("行動者率が集計表を上回っていたため．例の会社員もこの条件を受けた", 1),
        "直し方の案（未実施）：1 人ぶんの条件を，時間帯の不足と矛盾しないように引く",
    ], left=0.5, top=3.65, width=12.3, height=2.7, size=20)
    st = data["settings"]
    add_note(s, f"値は実験の出力．候補は {st['n_runs']} 回 × {st['N']} 人．{mt} などの人数は，候補のうち，その文を受け取った人の数")
    set_notes(s, source_note(data, ["personal_care"], [
        "身の回りの用事の行動者率（%）：集計表 " + " / ".join(f"{pc[str(x)]['survey_participation']:.1f}" for x in g)
        + "，候補 " + " / ".join(f"{pc[str(x)]['pool_participation']:.1f}" for x in g)
        + "，選んだ 100 人 " + " / ".join(f"{pc[str(x)]['selected_participation']:.1f}" for x in g) + "．",
        "LLM が夕方の入浴をもともと書きにくいかどうかは，確かめていない（QA60 6-9）．",
    ]))
    return s


# ---------------------------------------------------------------- 実行

def main() -> None:
    """原本を読み、下書きを埋め、追加のスライドを入れて写しに保存する。"""
    ap = argparse.ArgumentParser(description="2026-11-25 の進捗報告を all-meeting.pptx の写しに書き込む")
    ap.add_argument("--overwrite", action="store_true", help="写しが既にあっても作り直す")
    args = ap.parse_args()
    if OUT_DECK.exists() and not args.overwrite:
        raise SystemExit(f"{OUT_DECK} が既にある．作り直すときは --overwrite を付ける")

    data: dict[str, Any] = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    prs = pptx.Presentation(str(SRC_DECK))
    drafts = find_drafts(prs)
    n_before = len(prs.slides)

    fill_progress(drafts["進捗"])
    fill_idea(drafts["アイデア"], data)
    fill_method(drafts["手法"], data)
    fill_dataset(drafts["データセット"])
    fill_metrics(drafts["評価指標"], data)
    fill_fit(drafts["結果"], data)
    fill_summary(drafts["まとめ"], data)

    related = [slide_related_map(prs), slide_related_table(prs)]
    method = [slide_prompt(prs, data), slide_day(prs, data), slide_selection(prs, data)]
    setup = [slide_setup(prs, data)]
    results = [slide_vs_dgm(prs, data), slide_failure(prs, data)]
    for added in related + method + setup + results:
        copy_slide_number(drafts["まとめ"], added)
    move_after(prs, related, drafts["アイデア"])
    move_after(prs, method, drafts["手法"])
    move_after(prs, setup, drafts["データセット"])
    move_after(prs, results, drafts["結果"])

    k0 = list(prs.slides).index(drafts["表紙"])
    for k, sl in enumerate(prs.slides):
        if k >= k0:
            set_slide_number_text(sl, k + 1)
    prs.save(str(OUT_DECK))
    print(f"書いた: {OUT_DECK}（{n_before} 枚 → {len(prs.slides)} 枚）")
    for k, sl in enumerate(prs.slides):
        if k >= k0:
            print(f"  {k + 1:3d}  {slide_title(sl)}")


if __name__ == "__main__":
    main()
