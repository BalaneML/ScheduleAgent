"""
llm_memory_trial.py・schedule_metrics.py・score_pools.py と写し 3 つの単体テスト

    a. 区間 → スロット: 04:00 起点で 96 スロットに並ぶ。日付をまたぐ時刻（00:30 など）も正しい位置に入る
    b. 形式が正しくない応答: 時刻が進まない・04:00 で終わらない・活動名が違う、を理由つきで退ける
    c. 直して採用: repair=True なら、時刻が進まない区間を捨て、最後を 04:00 まで延ばして 96 スロットを返す
    d. 往復: スロット → 区間 → スロット で元に戻る
    e. メモリ（memory）: 生成済みの集計が集計表より多い箇所・少ない箇所が、正しい活動と時刻で挙がる
    f. 空回し: 偽の応答で 1 群を最後まで回し、形と指標を確かめる（前処理済みの社会生活基本調査の表を読む）
    g. 写し元と一致: stula_targets の読み込みと 12 分類への対応表が DomainTransfer_trial の sa_targets と同じ値を返す
    h. メモリ（memory_day）: 日次行動者率の差と、時間帯の「多すぎる・足りない」の組が正しく挙がる
    i. この人の条件（memory_person）: 引き方が規則どおりで、同じ種なら同じ条件・同じ生成物になる
    j. 写し元と一致: 起床・就寝の規則、平均時刻の読み込み、R1〜R4 の数え方が写し元と同じ値を返す
    k. 採点: score_pools の 20 分類の行が evaluate と同じ値になり、条件に従った割合を正しく数える
    l. 書き直し: 選ぶ人が総当たりと一致し、選ぶ範囲が広く → 狭く変わり、採った後の誤差が増えず、記録と推移の行数が合う
    m. 時刻別行動者率初回から見せ: 群の時刻別行動者率の要点が 24 時間ぶん並び、warmup の間も含めて 1 人目から毎回プロンプトに載る
    n. 選び直し（pool_coverage）: npz と書き直しの jsonl から候補を元の 1 日のまま集め、重みの誤差が fit_error と一致し、
       貪欲法＋入れ替えが目標を作った 100 人を見つけ、入れ替え・最適な重みで目的が増えない。floor の目的は床を超えた分
       だけを数え、両表とも床以下になったら入れ替えをやめ、目的が 0 の候補が複数あれば乱数で選ぶ
    o. モデルの比較（compare_models）: 条件ごとに最初のフォルダの生成物を読み、偏りの相関は同じ生成物で 1 になり、
       半分ずつの候補は条件ごと・モデルごとに同じ本数を重複なしで抜き、所要時間とやり直しの回数を jsonl から数える
    p. 人物像（--personas）: 一覧を指定の人数ぶん読み、どの人物像もほぼ同じ回数だけ、条件によらず同じ順で 1 人に 1 つ
       添え、プロンプトと jsonl に載る。人物像を添えないときのプロンプトは変わらない
    q. 選び直しの絞り込みと出どころの数の曲線（pool_coverage）: --llm-conditions で指定の条件だけを読み、k 個の出どころの
       組は重複せず、組が少なければすべて測る。出どころ 1 個（100 本から 100 人）なら、その出どころの誤差そのものになる。
       prefix（--source-prefix）なら、前から k 個の 1 通りだけを測る
    r. MIP の選び直し（mip_select）: 行列に選んだ 100 人の値を入れると制約をすべて満たし、目的の係数との積が objective_value と
       一致する。highspy があれば、MIP が目標を作った 100 人を見つけ（目的 0）、今の手順より悪くならず、LP の重みは MIP 以下
    s. 振り返り（reflexion_trial）: 空回しで 3 回書く。1 回目の人物像のプロンプトは種 42 の回と一字一句同じで、2 回目からは
       前の回までの notes がすべて載る。振り返りのプロンプトに R1〜R4・起床・就寝・系列の語が入らない。直前の回の本数の和が N で、
       2 回目の前は全員が選ばれる。出力は pool_coverage がそのまま読み、選んだ行は出どころの npz の行と一致する。
       --first-round の設定が違えば止まる。--resume では終わった回を読むだけにし、4 回目に 1〜3 回目の後の notes が載る
    t. 振り返りのプロンプトの版: base は今までと同じ文、pool_gap_first は 1 文足すだけ。版は args.json に残り、--replay で読み直す
    u. 骨組みを先に書かせる版（outline_first）: segments は今と同じ、outline_first は出力の形式の行だけが違い、jsonl に骨組みが残る
    v. 群の文（generate_group の group_note）: 空なら今と一字一句同じプロンプト。空でなければ memory_day_text の代わりに
       1 人目から全員に載り、1 人ぶんの条件は今と同じに引く。memory_person 以外では止まる
    w. OPRO（opro_trial）: 空回しで 3 回書く。履歴の点数は npz から計算した値で、点数の悪い順に並ぶ。1 回目は参考として
       コードのメモリを添える。差の表の行数とマスの値、見せない語、群の文が日記に載ること、--first-round・--resume
    x. XML タグのプロンプト（--prompt-style xml）: plain は引数を渡さないときと一字一句同じ。xml はタグだけの行と空行を
       除くと plain と同じ文になり（日記の system・user、人物像の一覧）、1 日と条件も plain と同じになる
    y. 道具 table_gap（table_gap_text）: 手で数えた距離と、多すぎ・足りないマス、日次の活動が挙がる。差が無ければそう書く。
       ルール・起床・就寝・切替の語を含まない
    z. ReAct（--react-checks）: 空回しで、warmup までは 1 回で書き、その後は 1 回目に check だけを選ばせ、2 回確かめたら
       submit だけを選ばせる。
       種は重ならず、確定した 1 日は最後の応答の segments。jsonl に下書き・thought・observation が残る。併用できない設定で止まる
    aa. 群の並列（--parallel-groups）: 空回しで、群を順に回した回と 3 本同時に回した回の npz・jsonl（秒数を除く）・
        summary.csv（秒数と保存名を除く）が一致し、表の並びは --groups の順 × --conditions の順になる
    ab. 人物像の写し（--personas-from）: 写し元の一覧がそのまま 1 人ずつ添えられ（LLM に書かせない）、personas.json に
        写し元のパスが残る。人数が合わない・写し元が無い・--personas が無い、で止まる
    ac. 種のランナー（run_seeds）: 同時に回す数の決め方。空回しの 2 種を同時に回し、done.txt・run.log・コードの記録ができる。
        もう一度回すと飛ばし、done.txt の無いフォルダは消して回し直す。--seed・--parallel-groups を書くと止まる
    ad. 手法の表（build_leaderboard）: 非劣の判定が手で求めた答えと一致し（同じ値の行は引き分け）、max・abs_min の向きを
        そろえる。小さな採点 CSV・選び直しの出力・jsonl から、評価する集団・候補の本数・1 回ずつの平均と標準偏差・
        1 本の秒数・床の倍率・負かした手法を正しく書き、横長の表は methods.csv の順に並ぶ。同じ行が 2 つのファイルにあれば
        古いファイルを出どころにし、値が違えば止まる。methods.csv・metrics.csv の書き間違いで止まる
    ae. ToT（--tot-branches）: 空回しで、ReAct の 1 回目だけ枝を書かせる。枝 0 の種と下書きは XR（枝なし）の 1 回目と同じで、
        draft_distance が最小の枝で会話を続け、2 回目からは 1 本だけ書く。種は重ならず、枝は jsonl に残る。
        tot_branches = 1 は引数を渡さないときと同じ生成物。合わない設定で止まる
    af. 種ごとの写し元（run_seeds の {seed}・--personas-from の複数のフォルダ）: {seed} は種の番号に置き換わり、
        種ごとの写し元の人物像が使われる。群ごとに、人物像があるフォルダが選ばれる

g と j は DomainTransfer_trial が無い端末では飛ばす。r の後半は highspy が無い端末では飛ばす。場所は環境変数 DOMAIN_TRANSFER_ROOT で指定できる。

    .venv/bin/python src/test_llm_memory_trial.py
"""
import importlib.util
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_leaderboard as bl  # noqa: E402
import compare_models as cm  # noqa: E402
import llm_memory_trial as trial  # noqa: E402
import mip_select as ms  # noqa: E402
import opro_trial as opro  # noqa: E402
import pool_coverage as pc  # noqa: E402
import reflexion_trial as rt  # noqa: E402
import rewrite_trial as rw  # noqa: E402
import run_seeds as rs  # noqa: E402
import schedule_metrics as sm  # noqa: E402
import schedule_rules as sr  # noqa: E402
import score_pools as sp  # noqa: E402
import stula_derived_times as sdt  # noqa: E402

tg = trial.tg
SLEEP, MEALS, WORK, HOUSEWORK, SPORTS = 0, 2, 4, 6, 15
SOURCE_ROOT = Path(os.environ.get("DOMAIN_TRANSFER_ROOT", HERE.parents[1] / "DomainTransfer_trial"))


def _has_mean_times() -> bool:
    """平均時刻の表（採点だけに使う）が置いてあるか。LLM を回すだけの端末には無くてよい"""
    return all((tg.stula_dir() / f"{name}.csv").is_file() for name in sdt.MEANTIME_TABLES.values())


def _seg(name_code: int, end: str) -> dict[str, str]:
    """テスト用の区間を作る"""
    return {"activity": trial.ACTIVITY_NAMES[name_code], "end": end}


def _load_source(name: str, path: Path) -> Any:
    """写し元のモジュールを、ファイルの場所から読む"""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_segments_to_slots() -> None:
    """a. 04:00 起点で並び、日付をまたぐ時刻も正しい位置に入る"""
    segments = [_seg(SLEEP, "07:00"), _seg(MEALS, "07:30"), _seg(WORK, "18:00"), _seg(MEALS, "00:30"),
                _seg(SLEEP, "04:00")]
    row, problem = trial.segments_to_slots(segments)
    assert row is not None and problem == ""
    assert row.shape == (96,) and row.min() >= 0
    assert (row[:12] == SLEEP).all(), "04:00〜07:00 は 12 スロット"
    assert (row[12:14] == MEALS).all() and (row[14:56] == WORK).all()
    assert (row[56:82] == MEALS).all(), "18:00〜00:30 は 26 スロット"
    assert (row[82:] == SLEEP).all(), "00:30〜04:00 は 14 スロット"
    print("a. 区間 → スロット: OK")


def test_invalid_segments() -> None:
    """b. 形式が正しくない応答を、理由つきで退ける"""
    cases = {
        "時刻が進まない": [_seg(SLEEP, "07:00"), _seg(WORK, "06:00"), _seg(SLEEP, "04:00")],
        "04:00 で終わらない": [_seg(SLEEP, "07:00"), _seg(WORK, "18:00")],
        "活動名が違う": [{"activity": "Working", "end": "04:00"}],
        "空": [],
    }
    for label, segments in cases.items():
        row, problem = trial.segments_to_slots(segments)
        assert row is None and problem != "", label
        print(f"b. {label}: 退けた（{problem}）")


def test_repair() -> None:
    """c. repair=True なら必ず 96 スロットを返す"""
    row, problem = trial.segments_to_slots([_seg(SLEEP, "07:00"), _seg(WORK, "06:00"), _seg(MEALS, "12:00")],
                                           repair=True)
    assert row is not None and problem != ""
    assert (row[:12] == SLEEP).all() and (row[12:] == MEALS).all(), "進まない区間は捨て、最後を 04:00 まで延ばす"
    print(f"c. 直して採用: OK（{problem}）")


def test_round_trip() -> None:
    """d. スロット → 区間 → スロット で元に戻る"""
    rng = np.random.default_rng(0)
    for _ in range(50):
        row = np.repeat(rng.integers(0, tg.NUM_ACT20, size=24), 4).astype(np.int8)
        back, problem = trial.segments_to_slots(trial.slots_to_segments(row))
        assert back is not None and problem == "" and (back == row).all()
    print("d. 往復: OK")


def test_memory_text() -> None:
    """e. 多い箇所と少ない箇所が、正しい活動と時刻で挙がる"""
    target = np.zeros((tg.NUM_ACT20, tg.NUM_SLOTS))
    target[SLEEP] = 1.0
    target[SLEEP, 32:36], target[WORK, 32:36] = 0.5, 0.5        # 12:00〜13:00 は睡眠と仕事が半々
    X_done = np.full((4, tg.NUM_SLOTS), SLEEP, dtype=np.int8)   # 生成済みは全員ずっと睡眠
    text = trial.memory_text(X_done, target, top_k=3, min_gap=0.03)
    few, many = text.split("Too MANY")
    assert "Work, 12:00-13:00: survey 50%, diaries so far 0%" in few
    assert "Sleep, 12:00-13:00: survey 50%, diaries so far 100%" in many
    assert text.count("\n- ") == 2, "差が min_gap に満たない箇所は挙げない"
    assert trial.memory_text(X_done, trial.slot_rates(X_done), top_k=3, min_gap=0.03) == "", "差が無ければ空"
    print("e. メモリ: OK")
    print(text)


def test_dry_run() -> None:
    """f. 偽の応答で 1 群を回し、形と指標を確かめる"""
    d, n_people = 5, 12
    target, part = tg.load_rates20()[d], tg.load_participation20()[d]
    with tempfile.TemporaryDirectory() as tmp:
        for condition in trial.CONDITIONS:
            log_path = Path(tmp) / f"{condition}.jsonl"
            X, conditions = trial.generate_group(d, condition, n_people, target, part, trial.FakeChat(target), seed=1,
                                                 top_k=4, min_gap=0.03, warmup=3, max_tries=3, log_path=log_path)
            assert X.shape == (n_people, 96) and X.min() >= 0 and X.max() < tg.NUM_ACT20
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            assert len(records) == n_people and len(conditions) == n_people
            assert all(r["memory"] == "" for r in records[:3]), "warmup の間はメモリを渡さない"
            if condition == "none":
                assert all(r["memory"] == "" for r in records)
            if condition != "memory_person":
                assert all(c == [] for c in conditions)
            else:
                assert any(c for c in conditions), "memory_person では条件が付く"
                assert all(r["conditions"] == c for r, c in zip(records, conditions))
            scores = trial.evaluate(X, target, part)
            assert all(np.isfinite(v) for v in scores.values())
            assert 0.0 <= scores["single_slot_share"] <= 1.0 and 0.0 <= scores["overfill_share"] <= 1.0
            curve = trial.error_curve(X, target, step=5)
            assert [row["n"] for row in curve] == [5.0, 10.0, 12.0]
            print(f"f. 空回し {condition}: OK  {({k: round(v, 3) for k, v in scores.items()})}")
    assert "aged 35-44" in trial.group_text(5) and "usually works" in trial.group_text(5)
    assert "aged 15-24" in trial.group_text(0) and "does not work" in trial.group_text(0)
    assert "woman" in trial.group_text(27) and "75 or older" in trial.group_text(27)


def test_matches_source() -> None:
    """g. 写し元の sa_targets と同じ値を返す"""
    src = SOURCE_ROOT / "src" / "models" / "SA_Aggregate" / "sa_targets.py"
    if not src.is_file():
        print(f"g. 写し元と一致: 飛ばした（{src} が無い）")
        return
    sa = _load_source("sa_targets", src)
    assert np.array_equal(tg.load_rates20(), sa.load_rates20()), "時刻別行動者率が写し元と違う"
    assert np.array_equal(tg.load_participation20(), sa.load_participation20()), "日次行動者率が写し元と違う"
    target = tg.load_rates20()[5]
    assert np.array_equal(tg.round_slot_counts(target, 100), sa.round_slot_counts(target, 100))
    assert np.array_equal(tg.STULA20_TO_COMMON, sa.STULA20_TO_COMMON), "12 分類への対応表が写し元と違う"
    print("g. 写し元と一致: OK")


def _day_with(housework_slots: slice) -> np.ndarray:
    """ずっと睡眠で、指定したスロットだけ家事をする 1 日"""
    row = np.full(tg.NUM_SLOTS, SLEEP, dtype=np.int8)
    row[housework_slots] = HOUSEWORK
    return row


def test_memory_day_text() -> None:
    """h. 日次行動者率の差と、時間帯の「多すぎる・足りない」の組が正しく挙がる"""
    target = np.zeros((tg.NUM_ACT20, tg.NUM_SLOTS))
    target[SLEEP] = 1.0
    target[SLEEP, 32:36], target[WORK, 32:36] = 0.5, 0.5        # 12:00〜13:00 は睡眠と仕事が半々
    part = np.zeros(tg.NUM_ACT20)
    part[SLEEP], part[WORK] = 1.0, 0.5
    X_done = np.full((4, tg.NUM_SLOTS), SLEEP, dtype=np.int8)
    text = trial.memory_day_text(X_done, target, part, top_k=3, min_gap=0.03)
    assert "Too MANY" not in text
    assert "- Work: survey 50%, diaries so far 0%" in text
    assert ("- 12:00-13:00: too many doing Sleep (survey 50%, diaries so far 100%), "
            "too few doing Work (survey 50%, diaries so far 0%)") in text
    pairs = trial.hour_swap_pairs(X_done, target, top_k=3, min_gap=0.03)
    assert pairs == [trial.SwapPair(8, SLEEP, WORK, 0.5)], "04:00 起点で 8 番目の時間が 12:00〜13:00"
    assert trial.memory_day_text(X_done, trial.slot_rates(X_done), sm.participation(X_done), 3, 0.03) == ""
    print("h. メモリ（memory_day）: OK")
    print(text)


def test_person_conditions() -> None:
    """i. 条件の引き方が規則どおりで、同じ種なら同じ条件・同じ生成物になる"""
    n_people = 10
    X_done = np.stack([_day_with(slice(60, 64))] * 5)            # 5 人とも 19:00〜20:00 に家事
    target = trial.slot_rates(X_done)
    target[HOUSEWORK, 60:64], target[SLEEP, 60:64] = 0.0, 1.0   # 公表では 19 時台は全員が睡眠
    part = sm.participation(X_done)
    part[HOUSEWORK], part[SPORTS] = 0.2, 0.5                    # 家事は多すぎ、スポーツは足りない
    told = np.zeros((n_people, tg.NUM_ACT20), dtype=np.int8)
    # q（家事）= clip((0.2·10 − 5)/5) = 0、b = 1 → 確率 1 で「しない」。q（スポーツ）= 1、b = 0 → 確率 1 で「する」
    conds = trial.person_conditions(X_done, target, part, n_people, told, np.zeros(tg.NUM_ACT20), 5, 0.03)
    assert [(c["kind"], c["activity"]) for c in conds] == [("not", HOUSEWORK), ("do", SPORTS), ("swap", SLEEP)]
    assert conds[2]["instead_of"] == HOUSEWORK and conds[2]["hour"] == 19
    text = trial.person_text(conds)
    assert "- does not do Housework at any time today." in text and "- does Sports at some time today." in text
    assert "- During 19:00-20:00 this person is doing Sleep, not Housework." in text
    one = trial.person_conditions(X_done, target, part, n_people, told, np.zeros(tg.NUM_ACT20), 1, 0.03)
    assert [c["kind"] for c in one] == ["not", "swap"], "日次の条件は person_lines 個まで"
    none_drawn = trial.person_conditions(X_done, target, part, n_people, told, np.ones(tg.NUM_ACT20), 5, 0.03)
    assert [c["kind"] for c in none_drawn] == ["swap"], "乱数が確率以上なら日次の条件は付かない"
    # 家事を「しない」と決めた人には、家事を足りない側にした時刻の組を付けず、次に大きい組を使う
    target2 = trial.slot_rates(X_done)
    target2[HOUSEWORK, 0:4], target2[SLEEP, 0:4] = 1.0, 0.0     # 04 時台：睡眠が多すぎ、家事が足りない（差 1.0）
    target2[MEALS, 8:12], target2[SLEEP, 8:12] = 0.5, 0.5       # 06 時台：睡眠が多すぎ、食事が足りない（差 0.5）
    conds2 = trial.person_conditions(X_done, target2, part, n_people, told, np.zeros(tg.NUM_ACT20), 5, 0.03)
    assert ("not", HOUSEWORK) in [(c["kind"], c["activity"]) for c in conds2]
    swap2 = [c for c in conds2 if c["kind"] == "swap"]
    assert len(swap2) == 1 and swap2[0]["activity"] == MEALS and swap2[0]["hour"] == 6
    # 同じ種なら同じ条件・同じ生成物
    d = 5
    rates, part5 = tg.load_rates20()[d], tg.load_participation20()[d]
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(2):
            runs.append(trial.generate_group(d, "memory_person", 15, rates, part5, trial.FakeChat(rates), seed=3,
                                             top_k=4, min_gap=0.03, warmup=3, max_tries=3,
                                             log_path=Path(tmp) / f"rep{rep}.jsonl"))
    assert np.array_equal(runs[0][0], runs[1][0]) and runs[0][1] == runs[1][1]
    print("i. この人の条件: OK")
    print(text)


def test_sources_derived_and_rules() -> None:
    """j. 起床・就寝の規則、平均時刻の読み込み、R1〜R4 の数え方が写し元と同じ値を返す"""
    paths = {
        "src_stula_derived_times": SOURCE_ROOT / "src" / "eval" / "stula_derived_times.py",
        "src_stage2_published": SOURCE_ROOT / "src" / "models" / "DDPM_Aggregate_Simple" / "stage2_published.py",
        "src_sa_core": SOURCE_ROOT / "src" / "models" / "SA_Aggregate" / "sa_core.py",
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if not _has_mean_times():
        missing.insert(0, "平均時刻の表（meantime_*.csv）")
    if missing:
        print(f"j. 写し元と一致: 飛ばした（{missing[0]} が無い）")
        return
    src_dt = _load_source("src_stula_derived_times", paths["src_stula_derived_times"])
    src_pub = _load_source("src_stage2_published", paths["src_stage2_published"])
    # sa_core は numba の njit を使う。numba が無ければ、素の Python で動く置き換えを入れて読む
    stubbed = importlib.util.find_spec("numba") is None
    if stubbed:
        stub = types.ModuleType("numba")
        setattr(stub, "njit", lambda *a, **k: (lambda f: f))
        sys.modules["numba"] = stub
    try:
        src_sa = _load_source("src_sa_core", paths["src_sa_core"])
    finally:
        if stubbed:
            del sys.modules["numba"]

    rng = np.random.default_rng(0)
    blocks = [0, 2, 3, 4, 5, 9, 10, 11, 12, 17, 18]
    samples = [rng.integers(0, 20, size=(200, 96)),                                   # 細切れ（20 分類）
               np.repeat(rng.choice(blocks, size=(200, 24)), 4, axis=1),               # 1 時間単位（20 分類）
               rng.integers(0, 12, size=(200, 96))]                                    # 12 分類
    for X in samples:
        X = X.astype(np.int64)
        a, b = sdt.derived_time_summary(X), src_dt.derived_time_summary(X)
        assert a.keys() == b.keys()
        assert all((np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k] for k in a), "起床・就寝の要約が写し元と違う"
        assert np.array_equal(sdt.wake_time(X), src_dt.wake_time(X), equal_nan=True)
        assert np.array_equal(sdt.bed_time(X), src_dt.bed_time(X), equal_nan=True)
    mine, theirs = sdt.load_mean_times(), src_pub.load_mean_times()
    for key in ("wake_hour", "bed_hour", "wake_actor_rate", "bed_actor_rate", "pop"):
        assert np.array_equal(mine[key], theirs[key], equal_nan=True), f"平均時刻の {key} が写し元と違う"
    for X in samples[:2]:
        X8 = X.astype(np.int8)
        ref_groups = np.array([[src_sa.count_groups(X8[i], src_sa.RULE_MEMBER[r], int(src_sa.RULE_MAIN[r]))
                                for r in range(len(src_sa.RULE_MAIN))] for i in range(len(X8))])
        ref_viol = np.array([src_sa.person_violation(X8[i], src_sa.RULE_MEMBER, src_sa.RULE_MAIN, src_sa.RULE_CAP)
                             for i in range(len(X8))])
        assert np.array_equal(sr.rule_groups(X8), ref_groups), "グループ数が写し元と違う"
        assert np.array_equal(sr.violations(X8), ref_viol), "違反数が写し元と違う"
        assert all(sr.person_violation(X8[i]) == ref_viol[i] for i in range(len(X8)))
    print(f"j. 写し元と一致: OK（numba の置き換え {'あり' if stubbed else 'なし'}）")


def test_scoring() -> None:
    """k. score_pools の 20 分類の行が evaluate と同じ値になり、条件に従った割合を正しく数える"""
    if not _has_mean_times():
        print("k. 採点: 飛ばした（平均時刻の表 meantime_*.csv が無い）")
        return
    d = 5
    rates, part = tg.load_rates20(), tg.load_participation20()
    with tempfile.TemporaryDirectory() as tmp:
        X, _ = trial.generate_group(d, "none", 20, rates[d], part[d], trial.FakeChat(rates[d]), seed=2, top_k=4,
                                    min_gap=0.03, warmup=3, max_tries=3, log_path=Path(tmp) / "none.jsonl")
    table = sp.score([sp.Pool("llm", "dry:none", d, X, tg.NUM_ACT20)])
    assert list(table["resolution"]) == ["act20", "common12"]
    row20 = table.iloc[0]
    for key, value in trial.evaluate(X, rates[d], part[d]).items():
        assert np.isclose(row20[key], value), key
    assert row20["floor_mae_pt"] > 0 and 0.0 <= row20["violation_share"] <= 1.0
    assert 0.0 <= row20["pairwise_distance"] <= 1.0
    row12 = table.iloc[1]
    assert np.isclose(row12["rate_mae_pt"], sm.evaluate_common(sm.to_common(X), sm.rates_to_common(rates[d]),
                                                               part[d])["rate_mae_pt"])
    assert set(sm.EXACT_COMMON) == {1, 2, 3, 4, 6, 9, 10}, "1 対 1 で対応する 12 分類は 7 つ"

    # 条件に従った割合：0 は家事をしない（従った）、1 はスポーツをする（従わない）、2 は 12 時台に仕事（従った）
    X3 = np.full((3, tg.NUM_SLOTS), SLEEP, dtype=np.int8)
    X3[1, 60:64] = HOUSEWORK
    X3[2, sm.hour_slots(12)] = WORK
    conditions: list[list[dict[str, Any]]] = [
        [{"kind": "not", "activity": HOUSEWORK}],
        [{"kind": "do", "activity": SPORTS}],
        [{"kind": "swap", "activity": WORK, "instead_of": MEALS, "hour": 12}],
    ]
    rates3 = sm.follow_rates(X3, conditions)
    assert rates3["follow_not"] == 1.0 and rates3["follow_do"] == 0.0 and rates3["follow_swap"] == 1.0
    assert rates3["base_not"] == 0.5, "家事に条件の無い 2 人のうち、家事をしない人は 1 人"
    assert rates3["base_do"] == 0.0 and rates3["n_not"] == 1.0
    print("k. 採点: OK")


def test_rewrite() -> None:
    """l. 選ぶ人が総当たりと一致し、誤差は増えず、記録の行数が合う"""
    d = 5
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    with tempfile.TemporaryDirectory() as tmp:
        X0, _ = trial.generate_group(d, "none", 30, rates, part, trial.FakeChat(rates), seed=4, top_k=4, min_gap=0.03,
                                     warmup=3, max_tries=3, log_path=Path(tmp) / "start.jsonl")
        # 総当たり：1 人ずつ抜いて和を計算する
        brute = [sum(rw.fit_error(np.delete(X0, j, axis=0), rates, part)) for j in range(len(X0))]
        scores = rw.removal_scores(X0, rates, part)
        assert np.allclose(scores, brute)
        rng = np.random.default_rng(0)
        assert rw.pick_person(scores, set(), 1, rng) == int(np.argmin(brute))
        assert rw.pick_person(scores, {int(np.argmin(brute))}, 1, rng) == int(np.argsort(brute, kind="stable")[1])
        # m = N なら recent 以外の全員から一様に選ぶ（偏らない）
        picks = {rw.pick_person(scores, {0, 1}, len(X0), rng) for _ in range(400)}
        assert picks == set(range(2, len(X0))), "m = N で 400 回選べば recent 以外の全員が出る"
        top3 = set(int(j) for j in np.argsort(scores, kind="stable")[:3])
        assert {rw.pick_person(scores, set(), 3, rng) for _ in range(100)} == top3
        # 選ぶ範囲は m_start から m_end へ単調に狭まる
        widths = [rw.select_width(t, 100, 100, 1) for t in range(100)]
        assert widths[0] == 100 and widths[-1] == 1 and all(b <= a for a, b in zip(widths, widths[1:]))
        assert [widths[t] for t in (25, 50, 75)] == [31, 10, 3]
        X0 = np.repeat(X0[:1], len(X0), axis=0)                 # 全員同じ 1 日（誤差が大きく、床に届かない）
        runs = {}
        for select in ("best", "shrink"):
            log_path = Path(tmp) / f"rewrite_{select}.jsonl"
            X, curve = rw.rewrite_group(d, X0, rates, part, trial.FakeChat(rates), seed=5, top_k=4, min_gap=0.03,
                                        person_lines=5, max_rewrites=12, cooldown=3, max_tries=3, log_path=log_path,
                                        select=select)
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            runs[select] = (X, curve, records)
    for select, (X, curve, records) in runs.items():
        total = [row["rate_mae_pt"] + row["part_mae_pt"] for row in curve]
        assert all(b <= a + 1e-12 for a, b in zip(total, total[1:])), f"{select}: 採るのは和が下がるときだけ"
        assert len(records) == 12, "床に届かなければ max_rewrites 回まで試す"
        assert len(records) == len(curve) - 1 and curve[-1]["accepted"] == sum(r["accepted"] for r in records)
        assert X.shape == X0.shape and int((X != X0).any(axis=1).sum()) <= int(curve[-1]["accepted"])
        assert curve[-1]["distinct_tried"] == len({r["person"] for r in records})
    assert all(r["width"] == 1 for r in runs["best"][2])
    shrink_widths = [r["width"] for r in runs["shrink"][2]]
    assert shrink_widths[0] == 30 and shrink_widths[-1] == 1, "shrink は群の人数から 1 へ狭める"
    X, curve, records = runs["shrink"]
    total = [row["rate_mae_pt"] + row["part_mae_pt"] for row in curve]
    assert "This is the person's current diary:" in rw.rewrite_messages(d, X0[0], "")[1]["content"]
    assert rw.diary_text(X0[0]).startswith("- 04:00-")
    print(f"l. 書き直し: OK（{len(records)} 回試し、{int(curve[-1]['accepted'])} 回採った、和 {total[0]:.2f} → {total[-1]:.2f}）")


class RecordingChat:
    """テスト用。受け取ったメッセージを記録し、偽の応答（FakeChat）を返す"""

    def __init__(self, target: np.ndarray) -> None:
        self.fake = trial.FakeChat(target)
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], seed: int, schema: dict[str, Any] | None = None,
             max_tokens: int | None = None) -> tuple[str, dict[str, Any]]:
        """メッセージを記録してから、偽の応答を返す"""
        self.messages.append(messages)
        return self.fake.chat(messages, seed, schema, max_tokens)


def test_rates_first() -> None:
    """m. 時刻別行動者率初回から見せが 24 時間ぶん並び、1 人目から毎回プロンプトに載る"""
    d = 5
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    rates_first = trial.rates_first_text(rates, 0.05)
    hour_lines = [ln for ln in rates_first.splitlines() if ln.startswith("- ")]
    assert len(hour_lines) == 24 and hour_lines[0].startswith("- 04:00-05:00: Sleep")
    hourly = trial.hourly_mean(rates)
    for h, line in enumerate(hour_lines):
        listed = [k for k in range(tg.NUM_ACT20) if f"{trial.ACTIVITY_NAMES[k]} {hourly[k, h]:.0%}" in line]
        assert set(listed) == {k for k in range(tg.NUM_ACT20) if hourly[k, h] >= 0.05}, f"{h} 番目の時間"
    assert "- 12:00-13:00: Work 45%, Meals 32%" in rates_first, "割合の大きい順に並ぶ"
    msgs = trial.build_messages(d, "MEMORY. x", rates_first)[1]["content"]
    assert msgs.index("SURVEY.") < msgs.index("MEMORY."), "時刻別行動者率初回から見せはメモリより前"
    assert "SURVEY." not in trial.build_messages(d, "", "")[1]["content"]
    with tempfile.TemporaryDirectory() as tmp:
        for condition in ("none", "memory_person"):
            client = RecordingChat(rates)
            log_path = Path(tmp) / f"{condition}.jsonl"
            trial.generate_group(d, condition, 8, rates, part, client, seed=1, top_k=4, min_gap=0.03, warmup=3,
                                 max_tries=3, log_path=log_path, rates_first=rates_first)
            assert len(client.messages) == 8
            assert all(rates_first in m[1]["content"] for m in client.messages), "warmup の間も含めて毎回載る"
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            assert all(r["rates_first_shown"] for r in records) and records[0]["memory"] == ""
    print(f"m. 時刻別行動者率初回から見せ: OK（{len(rates_first)} 字）")


def _fake_rows(target: np.ndarray, n: int, seed: int) -> np.ndarray:
    """テスト用。FakeChat の応答 n 人ぶんを 96 スロットにする（generate_group と違い、1 人ごとの表示を出さない）"""
    fake = trial.FakeChat(target)
    rows: list[np.ndarray] = []
    for i in range(n):
        content, _ = fake.chat([], seed * 1000 + i)
        row, _ = trial.segments_to_slots(json.loads(content)["segments"])
        assert row is not None
        rows.append(row)
    return np.stack(rows)


def test_pool_coverage() -> None:
    """n. 候補を元の 1 日のまま集め、重みの誤差が fit_error と一致し、選び直しが目標を作った 100 人を見つける"""
    rates20 = tg.load_rates20()
    planted = _fake_rows(rates20[5], 100, seed=1)         # 目標を作る 100 人
    other = _fake_rows(rates20[0], 300, seed=2)           # 別の群の分布から引いた 300 人
    target, part = sm.slot_rates(planted), sm.participation(planted)
    with tempfile.TemporaryDirectory() as tmp:
        llm_dir, rw_dir = Path(tmp) / "llm_x", Path(tmp) / "rewrite_x"
        llm_dir.mkdir()
        rw_dir.mkdir()
        np.savez_compressed(llm_dir / "group05_none.npz", X=planted)
        with open(rw_dir / "group05_rewrite.jsonl", "w", encoding="utf-8") as f:
            for t, row in enumerate(other):
                f.write(json.dumps({"t": t, "content": json.dumps({"segments": trial.slots_to_segments(row)})}) + "\n")
        cand = pc.collect_candidates([llm_dir], [rw_dir], 5)
    assert cand.X.shape == (400, tg.NUM_SLOTS) and np.array_equal(cand.X[:100], planted)
    assert np.array_equal(cand.X[100:], other), "書き直しの jsonl の提案が元の 1 日に戻る"
    assert cand.source[0] == "llm_x:none" and cand.source[-1] == "rewrite_x:proposal"
    R, present = pc.person_rates(cand.X)
    w_some = np.zeros(len(R))
    w_some[100:200] = 1.0 / 100
    assert np.allclose(pc.weighted_error(w_some, R, present, target, part),
                       rw.fit_error(cand.X[100:200], target, part)), "n 人に 1/n ずつなら fit_error と同じ値"

    goal_sum = pc.make_goal(target, part, "sum", 1.0, 100)

    def total(w: np.ndarray, goal: pc.Goal = goal_sum) -> float:
        """重み w の目的の値"""
        return float(pc.objective_value(w @ R, w @ present, goal))

    rng = np.random.default_rng(0)
    idx_greedy, idx, w = pc.select_people(R, present, goal_sum, 100, swap_passes=3, eg_iters=300, rng=rng)
    w_greedy, w_pick = np.zeros(len(R)), np.zeros(len(R))
    w_greedy[idx_greedy] = 1.0 / 100
    w_pick[idx] = 1.0 / 100
    assert len(set(idx.tolist())) == 100, "重複なしで選ぶ"
    assert total(w_pick) <= total(w_greedy) + 1e-9, "入れ替えで目的は増えない"
    assert total(w) <= total(w_pick) + 1e-9, "最適な重みは、選んだ 100 人に等しく付けた重みより悪くならない"
    rate_mae, _ = rw.fit_error(cand.X[idx], target, part)
    assert rate_mae < 0.2, f"目標を作った 100 人を見つける（時刻別 {rate_mae:.3f} pt）"
    # floor：床を超えた分だけ数える。両表とも床以下なら 0 で、入れ替えはそこで止まる（床より下へ合わせにいかない）
    goal_floor = pc.make_goal(target, part, "floor", 1.0, 100)
    assert np.isclose(goal_floor.floor_rate, sm.floor_mae_pt(target, 100))
    rate_g, day_g = rw.fit_error(cand.X[idx_greedy], target, part)
    expected = max(rate_g - goal_floor.floor_rate, 0.0) + max(day_g - goal_floor.floor_day, 0.0)
    assert np.isclose(total(w_greedy, goal_floor), expected), "floor の値は、床を超えた分の和"
    _, idx_f, _ = pc.select_people(R, present, goal_floor, 100, swap_passes=3, eg_iters=300, rng=rng)
    rate_f, day_f = rw.fit_error(cand.X[idx_f], target, part)
    assert rate_f <= goal_floor.floor_rate and day_f <= goal_floor.floor_day, "目標が候補にあれば両表とも床に届く"
    start = np.arange(100, dtype=np.intp)                    # 目標を作った 100 人（MAE 0 なので目的も 0）
    w_start = np.zeros(len(R))
    w_start[start] = 1.0 / 100
    assert total(w_start, goal_floor) == 0.0
    assert np.array_equal(pc.swap_refine(R, present, goal_floor, start, 3), start), "目的が 0 なら入れ替えない"
    shifted = np.concatenate([np.arange(1, 100), [100]]).astype(np.intp)       # 1 人だけ別の群の人に替えた 100 人
    w_shift = np.zeros(len(R))
    w_shift[shifted] = 1.0 / 100
    refined = pc.swap_refine(R, present, goal_sum, shifted, 3)
    w_ref = np.zeros(len(R))
    w_ref[refined] = 1.0 / 100
    assert total(w_ref) <= total(w_shift), "sum では床より下でも入れ替えを続け、目的は増えない"
    # 目的が 0 の候補が複数あれば乱数で選び、並び順の先頭に偏らない
    loss = np.array([np.inf, 0.0, 0.0, 0.0, 1.0])
    assert {pc.pick_min(loss, rng) for _ in range(200)} == {1, 2, 3}
    assert pc.pick_min(np.array([2.0, 1.0, 3.0]), rng) == 1, "0 が無ければ最小の番号"
    print(f"n. 選び直し: OK（sum で時刻別 {rate_mae:.3f} pt、目標を作った 100 人から {int((idx < 100).sum())} 人を選んだ。"
          f"floor で時刻別 {rate_f:.3f}・日次 {day_f:.3f}、床 {goal_floor.floor_rate:.3f}・{goal_floor.floor_day:.3f}）")


def test_compare_models() -> None:
    """o. 生成物の読み込み、偏りの相関、半分ずつの候補の作り方、所要時間の数え方"""
    rates20 = tg.load_rates20()
    target = rates20[5]
    rows = {"a": _fake_rows(rates20[5], 100, seed=3), "b": _fake_rows(rates20[0], 100, seed=4)}
    for offset, X in zip((0, 100), rows.values()):            # 先頭 2 スロットに通し番号を入れ、200 行をすべて異なる 1 日にする
        serial = np.arange(offset, offset + len(X))
        X[:, 0], X[:, 1] = serial // tg.NUM_ACT20, serial % tg.NUM_ACT20
    with tempfile.TemporaryDirectory() as tmp:
        dirs = {}
        for name, X in rows.items():
            dirs[name] = Path(tmp) / name
            dirs[name].mkdir()
            np.savez_compressed(dirs[name] / "group05_none.npz", X=X)
            with open(dirs[name] / "group05_none.jsonl", "w", encoding="utf-8") as f:
                for i in range(len(X)):
                    f.write(json.dumps({"i": i, "seconds": 10.0 + i % 2, "tries": 1 + i % 4 // 3,
                                        "repaired": i == 0}) + "\n")
        X_first, log_first = cm.find_condition([dirs["a"], dirs["b"]], 5, "none")
        assert np.array_equal(X_first, rows["a"]) and log_first.parent == dirs["a"], "先のフォルダを使う"
        cost = cm.cost_row(log_first)
    assert cost == {"n": 100.0, "seconds_mean": 10.5, "tries_mean": 1.25, "repaired_share": 0.01}
    assert np.isclose(cm.bias_correlation(rows["a"], rows["a"], target), 1.0), "同じ生成物なら相関は 1"
    pools_a = {"none": rows["a"], "memory_person": rows["a"][::-1].copy()}
    pools_b = {"none": rows["b"], "memory_person": rows["b"][::-1].copy()}
    X_mix = cm.mix_pools(pools_a, pools_b, 50, np.random.default_rng(0))
    assert X_mix.shape == (200, tg.NUM_SLOTS)
    for block, source in zip(range(4), (rows["a"], rows["b"], rows["a"], rows["b"])):
        part = X_mix[block * 50:(block + 1) * 50]
        pool = {r.tobytes() for r in source}
        assert all(r.tobytes() in pool for r in part), "条件ごとに A・B の順で 50 本ずつ"
        assert len({r.tobytes() for r in part}) == 50, "重複なしで抜く"
    print(f"o. モデルの比較: OK（所要時間 {cost['seconds_mean']} 秒、やり直し {cost['tries_mean']} 回）")


def test_personas() -> None:
    """p. 人物像の一覧の読み込み、割り当ての回数と順、プロンプトと jsonl への載り方"""
    d = 5
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    schema = trial.persona_schema(4)
    assert schema["properties"]["personas"]["minItems"] == 4 == schema["properties"]["personas"]["maxItems"]
    client = RecordingChat(rates)
    personas, content = trial.persona_menu(client, d, 4, seed=1, max_tries=3)
    assert len(personas) == 4 and json.loads(content)["personas"][0]["description"] == personas[0]
    menu_prompt = client.messages[0][1]["content"]
    assert menu_prompt.startswith("List 4 different kinds of people who are a man aged 35-44")
    assert client.messages[0][0]["content"] == trial.PERSONA_SYSTEM_PROMPT
    # 割り当て：10 人に 4 つなら、1 周（4 人）ずつ並べ替えてつなぐので、各人物像は 2〜3 回
    order = trial.persona_order(10, 4, seed=1, d=d)
    counts = np.bincount(order, minlength=4)
    assert counts.min() >= 2 and counts.max() <= 3 and sorted(order[:4].tolist()) == [0, 1, 2, 3]
    assert np.array_equal(order, trial.persona_order(10, 4, seed=1, d=d)), "同じ種なら同じ順"
    # 添えないときのプロンプトは前と同じ（「About this individual」の行が無い）
    plain = trial.build_messages(d, "MEMORY. x")[1]["content"]
    assert "About this individual" not in plain
    with tempfile.TemporaryDirectory() as tmp:
        logs = {}
        for condition in ("none", "memory_person"):
            rec = RecordingChat(rates)
            log_path = Path(tmp) / f"{condition}.jsonl"
            trial.generate_group(d, condition, 10, rates, part, rec, seed=1, top_k=4, min_gap=0.03, warmup=3,
                                 max_tries=3, log_path=log_path, personas=personas)
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            for r, m in zip(records, rec.messages):
                assert r["persona"] == personas[r["persona_index"]]
                assert f"About this individual (a usual weekday for them; today may differ): {r['persona']}" \
                    in m[1]["content"], "人物像はプロンプトに載る"
            logs[condition] = [r["persona_index"] for r in records]
    assert logs["none"] == logs["memory_person"] == order.tolist(), "条件によらず同じ順で添える"
    print(f"p. 人物像: OK（4 人を 10 人に {counts.tolist()} 回ずつ）")


def test_source_curve() -> None:
    """q. --llm-conditions の絞り込みと、出どころを丸ごと k 個使う曲線"""
    rates20, part20 = tg.load_rates20(), tg.load_participation20()
    target, part = rates20[5], part20[5]
    runs = {f"run_{s}": _fake_rows(rates20[5], 100, seed=s) for s in (11, 12, 13)}
    extra_none = _fake_rows(rates20[0], 100, seed=14)
    with tempfile.TemporaryDirectory() as tmp:
        dirs = []
        for name, X in runs.items():
            dirs.append(Path(tmp) / name)
            dirs[-1].mkdir()
            np.savez_compressed(dirs[-1] / "group05_memory_person.npz", X=X)
        np.savez_compressed(dirs[0] / "group05_none.npz", X=extra_none)     # 1 つ目の回だけ none もある
        cand_all = pc.collect_candidates(dirs, [], 5)
        cand = pc.collect_candidates(dirs, [], 5, conditions=["memory_person"])
    assert len(cand_all.X) == 400 and "run_11:none" in cand_all.source, "絞らなければすべての条件を読む"
    assert len(cand.X) == 300 and list(dict.fromkeys(cand.source)) == [f"{n}:memory_person" for n in runs]
    assert np.array_equal(cand.X[100:200], runs["run_12"])
    # 組の選び方：少なければすべて、多ければ重複なしで repeats 通り
    rng = np.random.default_rng(0)
    assert pc.source_combos(3, 2, 5, rng) == [(0, 1), (0, 2), (1, 2)]
    many = pc.source_combos(8, 3, 6, rng)
    assert len(many) == len(set(many)) == 6 and all(c == tuple(sorted(c)) and len(set(c)) == 3 for c in many)
    R, present = pc.person_rates(cand.X)
    goal = pc.make_goal(target, part, "floor", 1.0, 100)
    rows = pc.source_curve(cand.source, R, present, goal, 100, [1, 2, 3], 5, swap_passes=2, eg_iters=50, rng=rng)
    selected = [r for r in rows if r["method"] == "selected"]
    assert [r["n_sources"] for r in selected] == [1, 1, 1, 2, 2, 2], "全部の出どころ（k = 3）は測らない"
    assert [r["n_candidates"] for r in selected] == [100, 100, 100, 200, 200, 200]
    for r in selected[:3]:
        X_run = runs[r["sources"].split(":")[0]]
        assert np.isclose(r["rate_mae_pt"], rw.fit_error(X_run, target, part)[0], atol=1e-4), \
            "100 本から 100 人なら、その回の誤差そのもの"
    # prefix：前から k 個の 1 通りだけ（回が前の回に依存して組を入れ替えられないとき）
    rows_p = pc.source_curve(cand.source, R, present, goal, 100, [1, 2, 3], 5, swap_passes=2, eg_iters=50, rng=rng,
                             prefix=True)
    selected_p = [r for r in rows_p if r["method"] == "selected"]
    assert [r["sources"] for r in selected_p] == ["run_11:memory_person", "run_11:memory_person|run_12:memory_person"]
    assert np.isclose(selected_p[0]["rate_mae_pt"], rw.fit_error(runs["run_11"], target, part)[0], atol=1e-4)
    print(f"q. 出どころの数の曲線: OK（1 回 {np.mean([r['rate_mae_pt'] for r in selected[:3]]):.3f} pt → "
          f"2 回 {np.mean([r['rate_mae_pt'] for r in selected[3:]]):.3f} pt）")


def test_mip_select() -> None:
    """r. MIP の行列が目的と制約を正しく表し、MIP が目標を作った 100 人を見つける"""
    rates20 = tg.load_rates20()
    planted = _fake_rows(rates20[5], 100, seed=1)         # 目標を作る 100 人
    other = _fake_rows(rates20[0], 300, seed=2)
    X = np.concatenate([planted, other])
    target, part = sm.slot_rates(planted), sm.participation(planted)
    R, present = pc.person_rates(X)
    rng = np.random.default_rng(0)
    for objective in pc.OBJECTIVES:
        goal = pc.make_goal(target, part, objective, 0.5, 100)
        model = ms.build_model(R, present, goal, 100, integer=True)
        col_of = np.repeat(np.arange(len(model.cost)), np.diff(model.starts))
        for idx in (np.arange(100), np.sort(rng.choice(len(X), 100, replace=False))):
            v = ms.column_values(R, present, goal, 100, ms.indicator(len(X), idx))
            act = np.zeros(len(model.row_lower))
            np.add.at(act, model.index, model.value * v[col_of])
            assert np.all(act >= model.row_lower - 1e-9) and np.all(act <= model.row_upper + 1e-9), "制約を満たす"
            w = ms.indicator(len(X), idx) / 100
            assert np.isclose(model.cost @ v, float(pc.objective_value(w @ R, w @ present, goal))), \
                f"{objective}: 目的の係数との積が objective_value と同じ"
    if importlib.util.find_spec("highspy") is None:
        print("r. MIP の選び直し: 行列の検算だけ OK（highspy が無いので解くところは飛ばした）")
        return
    goal = pc.make_goal(target, part, "sum", 1.0, 100)
    idx_heur = ms.heuristic_pick(R, present, goal, 100, 3, rng)
    w_heur = ms.indicator(len(X), idx_heur) / 100
    idx_mip, sol = ms.mip_pick(R, present, goal, 100, time_limit=60, start_idx=idx_heur)
    assert len(idx_mip) == 100 and sol.objective < 1e-6, f"目標を作った 100 人を見つける（目的 {sol.objective:.4f}）"
    assert sol.objective <= float(pc.objective_value(w_heur @ R, w_heur @ present, goal)) + 1e-9
    _, sol_lp = ms.lp_weights(R, present, goal, 100, time_limit=60)
    assert sol_lp.objective <= sol.objective + 1e-9, "LP の重みは MIP 以下"
    print(f"r. MIP の選び直し: OK（目的 {sol.objective:.5f}、目標を作った 100 人から {int((idx_mip < 100).sum())} 人、"
          f"{sol.status}・{sol.seconds:.1f} 秒）")


# 種 42 の人物像の回（llm_gemma4-12b_N100_seed42_persona）の group05_personas.json に残っている、人物像の一覧のプロンプト
PERSONA_MENU_SEED42_GROUP05 = "\n".join([
    "List 20 different kinds of people who are a man aged 35-44 living in Japan who usually works (work for pay or "
    "profit, including part-time work and helping in a family business).",
    "Choose them so that their usual weekdays differ from each other, for example in working or school hours,",
    "commuting, housework, and evening activities. Include both common and less common kinds of people in this group.",
    "For each, write one or two sentences about who the person is and what a usual weekday looks like.",
    "",
    'Output format: a JSON object with a list named "personas". Each item has "description".',
])
# 振り返りに見せてはいけない語：R1〜R4（ルール）、起床・就寝（評価だけに使う）、切替（系列の指標）
FORBIDDEN_IN_REFLECTION = re.compile(r"\bR[1-4]\b|rule|violation|wake|bedtime|go to bed|switch", re.IGNORECASE)


def test_reflexion() -> None:
    """s. 振り返りの回：1 回目のプロンプトは今と同じ、2 回目から前の回までの notes が載る、見せない語、--resume"""
    d, n_people, n_personas = 5, 8, 4
    assert trial.persona_menu_messages(d, 20)[1]["content"] == PERSONA_MENU_SEED42_GROUP05, "hint が空なら種 42 の回と同じ文"
    parser = rt.build_parser()
    common = ["--dry-run", "--groups", str(d), "--N", str(n_people), "--personas", str(n_personas), "--tag", "t"]
    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp)
        dirs = rt.run(parser.parse_args(common + ["--seeds", "1", "2", "3"]), out_root)
        assert [p.name for p in dirs] == [f"llm_dry_N{n_people}_seed{s}_t" for s in (1, 2, 3)]
        menus = [json.loads((p / "group05_personas.json").read_text(encoding="utf-8")) for p in dirs]
        assert menus[0]["messages"] == trial.persona_menu_messages(d, n_personas) and menus[0]["hint"] == ""
        assert not (dirs[0] / "group05_reflection.json").exists(), "1 回目は振り返らない"
        refl = [json.loads((p / "group05_reflection.json").read_text(encoding="utf-8")) for p in dirs[1:]]
        assert [r["after_round"] for r in refl] == [1, 2] and refl[0]["notes"] != refl[1]["notes"]
        # 2 回目からは、前の回までの notes がすべて、出力の形式の行より前に載る
        for r, menu in enumerate(menus[1:], start=2):
            prompt = menu["messages"][1]["content"]
            for earlier in refl[:r - 1]:
                assert all(f"- After round {earlier['after_round']}: {note}" in prompt for note in earlier["notes"])
            assert prompt.endswith(PERSONA_MENU_SEED42_GROUP05.splitlines()[-1]) and menu["hint"] in prompt
        # 振り返りの入力：較正に使う 2 表の差と人物像だけ。直前の回の本数の和は N
        for record in refl:
            assert record["messages"][0]["content"] == trial.PERSONA_SYSTEM_PROMPT
            assert not FORBIDDEN_IN_REFLECTION.search(record["messages"][1]["content"]), "R1〜R4・起床・就寝・系列を見せない"
            assert len(record["input"]["residual"]) == 15 and all("pool_pct" in c for c in record["input"]["residual"])
            assert len(record["input"]["participation"]) == 5
            assert sum(u["n_diaries"] for u in record["input"]["usage"]) == n_people
        assert refl[0]["input"]["n_written"] == n_people and refl[1]["input"]["n_written"] == 2 * n_people
        assert all(u["n_selected"] == u["n_diaries"] for u in refl[0]["input"]["usage"]), "候補 N 本から N 人なら全員"
        # 出力は pool_coverage がそのまま読み、選んだ行は出どころの回の npz の行と一致する
        cand = pc.collect_candidates(dirs, [], d, ["memory_person"])
        assert len(cand.X) == 3 * n_people
        selection = pd.read_csv(dirs[2] / "selection_before.csv")
        assert len(selection) == n_people
        assert bool(selection["source"].isin([rt.source_name(p) for p in dirs[:2]]).all())
        for row in selection.to_dict("records"):
            log = out_root / str(row["source"]).split(":")[0] / "group05_memory_person.jsonl"
            written = json.loads(log.read_text(encoding="utf-8").splitlines()[int(row["row"])])
            assert written["persona_index"] == row["persona_index"] and written["persona"] == row["persona"]
        pool = rt.load_pool(dirs[:2], d)
        for k in range(len(pool.X)):
            X_run = np.load(out_root / pool.source[k].split(":")[0] / "group05_memory_person.npz")["X"]
            assert np.array_equal(pool.X[k], X_run[pool.row[k]]), "Pool の行は出どころの npz の行"
        # --first-round：設定が違えば止まる。同じなら、その回を 1 回目として 2 回目から書く（引数は後に書いたものが効く）
        args_bad = parser.parse_args(common + ["--N", "6", "--tag", "u", "--seeds", "9", "--first-round", str(dirs[0])])
        try:
            rt.run(args_bad, out_root)
            raise AssertionError("1 回目と N が違うのに止まらなかった")
        except SystemExit as e:
            assert "設定が違う" in str(e)
        dirs_f = rt.run(parser.parse_args(common + ["--tag", "f", "--seeds", "9", "--first-round", str(dirs[0])]), out_root)
        record_f = json.loads((dirs_f[1] / "group05_reflection.json").read_text(encoding="utf-8"))
        assert record_f["previous_rounds"] == [dirs[0].name] and record_f["after_round"] == 1
        # --resume：終わった 3 回は読むだけ。4 回目のプロンプトに 1〜3 回目の後の notes がすべて載る
        dirs4 = rt.run(parser.parse_args(common + ["--seeds", "1", "2", "3", "4", "--resume"]), out_root)
        prompt4 = json.loads((dirs4[3] / "group05_personas.json").read_text(encoding="utf-8"))["messages"][1]["content"]
        record4 = json.loads((dirs4[3] / "group05_reflection.json").read_text(encoding="utf-8"))
        assert all(note in prompt4 for record in refl + [record4] for note in record["notes"])
        assert record4["input"]["n_written"] == 3 * n_people
        # 途中で止まった回（done.txt が無い）があれば止まる
        (dirs4[3] / rt.DONE_FILE).unlink()
        args_resume = parser.parse_args(common + ["--seeds", "1", "2", "3", "4", "--resume"])
        try:
            rt.run(args_resume, out_root)
            raise AssertionError("途中の回があるのに止まらなかった")
        except SystemExit as e:
            assert "出力がある" in str(e)
    print(f"s. 振り返り: OK（3 回 × {n_people} 人、notes {len(refl[0]['notes'])} 行、"
          f"4 回目のプロンプト {len(prompt4)} 字）")


def test_reflexion_prompt_variant() -> None:
    """t. 振り返りのプロンプトの版：base は変わらない、pool_gap_first は 1 文足すだけ、args.json に残る、--replay で読み直す"""
    d, n_people, n_personas = 5, 8, 4
    parser = rt.build_parser()
    common = ["--dry-run", "--groups", str(d), "--N", str(n_people), "--personas", str(n_personas)]
    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp)
        base_dirs = rt.run(parser.parse_args(common + ["--tag", "b", "--seeds", "1", "2"]), out_root)
        gap_dirs = rt.run(parser.parse_args(common + ["--tag", "g", "--seeds", "1", "2",
                                                      "--reflection-prompt", "pool_gap_first"]), out_root)
        base_record = json.loads((base_dirs[1] / "group05_reflection.json").read_text(encoding="utf-8"))
        gap_record = json.loads((gap_dirs[1] / "group05_reflection.json").read_text(encoding="utf-8"))
        # (1) base は今までと同じ文：1 文が無く、時刻と割合を書かない 1 文の直前は 11/27 と同じ行
        base_lines = base_record["messages"][1]["content"].splitlines()
        assert rt.POOL_GAP_FIRST_LINE not in base_lines
        words_only = base_lines.index("Write the notes in words only, with no clock times and no percentages.")
        assert base_lines[words_only - 1].startswith("list of people. Describe kinds of people")
        # (2) 入力が同じなら、pool_gap_first は base の時刻と割合の 1 文の前に 1 行足しただけ
        inp = rt.input_from_json(base_record["input"])
        base_msg = rt.reflection_messages(d, inp, 5, "base")
        gap_msg = rt.reflection_messages(d, inp, 5, "pool_gap_first")
        assert base_msg == base_record["messages"], "input_from_json で作り直しても同じプロンプト"
        gap_lines = gap_msg[1]["content"].splitlines()
        assert gap_lines == base_lines[:words_only] + [rt.POOL_GAP_FIRST_LINE] + base_lines[words_only:]
        assert gap_record["messages"][1]["content"].count(rt.POOL_GAP_FIRST_LINE) == 1
        assert not FORBIDDEN_IN_REFLECTION.search(rt.POOL_GAP_FIRST_LINE)
        # (3) 版は args.json に残り、版の違う回を --resume で読むと止まる
        assert json.loads((gap_dirs[1] / "args.json").read_text(encoding="utf-8"))["reflection_prompt"] == "pool_gap_first"
        assert json.loads((base_dirs[1] / "args.json").read_text(encoding="utf-8"))["reflection_prompt"] == "base"
        try:
            rt.run(parser.parse_args(common + ["--tag", "g", "--seeds", "1", "2", "--resume"]), out_root)
            raise AssertionError("版の違う回を読んだのに止まらなかった")
        except SystemExit as e:
            assert "版が今と違う" in str(e)
        # (4) --replay：振り返りのある回だけを読み、回 × 群の記録と notes の表を書く
        records = rt.replay_reflections([base_dirs[1]], [d], lambda g: trial.FakeChat(tg.load_rates20()[g]),
                                        "pool_gap_first", 3, 5)
        assert len(records) == 1 and records[0]["round"] == 2 and records[0]["seed"] == 2
        assert records[0]["original_notes"] == base_record["notes"]
        assert records[0]["messages"][1]["content"] == gap_msg[1]["content"], "入力と種は元の回と同じ"
        rt.write_replay(records, out_root / "replay")
        table = pd.read_csv(out_root / "replay" / "replay.csv")
        assert set(table["which"]) == {"original", "pool_gap_first"}
        assert len(table) == len(base_record["notes"]) + len(records[0]["notes"])
        try:
            rt.replay_reflections([base_dirs[0]], [d], lambda g: trial.FakeChat(tg.load_rates20()[g]), "base", 3, 5)
            raise AssertionError("振り返りの無い 1 回目を読んだのに止まらなかった")
        except SystemExit as e:
            assert "reflection.json が無い" in str(e)
    print(f"t. 振り返りの版: OK（pool_gap_first は 1 行足しただけ、読み直し {len(records)} 件）")


# 骨組みの文に入れない語。回数の上限や「1 回だけ」を書くと、R1〜R4 の中身を教えることになる（主張 2）
FORBIDDEN_IN_OUTLINE = re.compile(r"\brules?\b|\bonce\b|at most|\bonly\b|\bviolat", re.IGNORECASE)


def test_outline_first() -> None:
    """u. 骨組みを先に書かせる版：segments は今と同じ、outline_first は出力の形式の行だけが違う、1 回目の人物像を既存の回から読む"""
    d, n_people, n_personas = 5, 6, 3
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    # (1) segments は今までと同じ system プロンプトと出力の型（Chat には None を渡す）
    assert trial.diary_system_prompt("segments") == trial.SYSTEM_PROMPT and trial.diary_schema("segments") is None
    assert trial.build_messages(d, "MEMORY. x")[0]["content"] == trial.SYSTEM_PROMPT
    # (2) outline_first は、出力の形式の 1 行を OUTLINE_FORMAT_LINES に差し替えただけ。型は outline → segments の順
    base_lines = trial.SYSTEM_PROMPT.split("\n")
    k = base_lines.index(trial.SEGMENTS_FORMAT_LINE)
    assert trial.diary_system_prompt("outline_first").split("\n") == \
        base_lines[:k] + trial.OUTLINE_FORMAT_LINES + base_lines[k + 1:]
    schema = trial.diary_schema("outline_first")
    assert schema is not None and list(schema["properties"]) == ["outline", "segments"]
    assert schema["properties"]["segments"] == trial.DIARY_SCHEMA["properties"]["segments"]
    # (3) 足した行にルールの語が無い
    assert not any(FORBIDDEN_IN_OUTLINE.search(line) for line in trial.OUTLINE_FORMAT_LINES)
    # 1 人ぶんの呼び出し：型が渡り、jsonl に骨組みが残る。採点に使う X は segments から作る
    with tempfile.TemporaryDirectory() as tmp:
        rec = RecordingChat(rates)
        log_path = Path(tmp) / "outline.jsonl"
        X, _ = trial.generate_group(d, "memory_person", n_people, rates, part, rec, seed=1, top_k=4, min_gap=0.03,
                                    warmup=2, max_tries=3, log_path=log_path, diary_format="outline_first")
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert all(m[0]["content"] == trial.diary_system_prompt("outline_first") for m in rec.messages)
        assert all(r["diary_format"] == "outline_first" and len(r["outline"]) == 8 for r in records)
        for r, row in zip(records, X):
            slots, _ = trial.segments_to_slots(json.loads(r["content"])["segments"])
            assert slots is not None and np.array_equal(slots, row)
    # (4) 空回しで 2 回。1 回目の人物像は --first-personas の回から読み、args.json に書き方が残る
    parser = rt.build_parser()
    common = ["--dry-run", "--groups", str(d), "--N", str(n_people), "--personas", str(n_personas)]
    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp)
        source = rt.run(parser.parse_args(common + ["--tag", "s", "--seeds", "1"]), out_root)[0]
        # 偽の応答の人物像は種しだいなので、読んだことが分かるよう元の回の一覧を書き換えておく
        menu_path = source / "group05_personas.json"
        menu = json.loads(menu_path.read_text(encoding="utf-8"))
        menu["personas"] = [f"Read person {j}." for j in range(n_personas)]
        menu_path.write_text(json.dumps(menu), encoding="utf-8")
        dirs = rt.run(parser.parse_args(common + ["--tag", "o", "--seeds", "1", "2", "--diary-format", "outline_first",
                                                  "--reflection-prompt", "pool_gap_first",
                                                  "--first-personas", str(source)]), out_root)
        first = json.loads((dirs[0] / "group05_personas.json").read_text(encoding="utf-8"))
        assert first["personas"] == menu["personas"] and first["personas_from"] == source.name
        second = json.loads((dirs[1] / "group05_personas.json").read_text(encoding="utf-8"))
        assert second["personas_from"] == "" and second["personas"] != menu["personas"], "2 回目は LLM が書く"
        saved = json.loads((dirs[1] / "args.json").read_text(encoding="utf-8"))
        assert saved["diary_format"] == "outline_first"
        assert saved["system_prompt"] == trial.diary_system_prompt("outline_first")
        for p in dirs:
            lines = (p / "group05_memory_person.jsonl").read_text(encoding="utf-8").splitlines()
            assert all(json.loads(line)["outline"] for line in lines)
        # 種が違う回を --first-personas に渡すと止まる。書き方の違う回を --resume で読むと止まる
        for extra, message in ((["--tag", "x", "--seeds", "2", "--first-personas", str(source)], "設定が違う"),
                               (["--tag", "o", "--seeds", "1", "2", "--resume",
                                 "--reflection-prompt", "pool_gap_first"], "書き方が今と違う")):
            try:
                rt.run(parser.parse_args(common + extra), out_root)
                raise AssertionError(f"止まらなかった: {extra}")
            except SystemExit as e:
                assert message in str(e), str(e)
    print(f"u. 骨組みを先に書かせる版: OK（system プロンプトは {len(trial.OUTLINE_FORMAT_LINES) - 1} 行増、2 回 × {n_people} 人）")


def test_group_note() -> None:
    """v. 群の文（group_note）：空なら今と同じ、空でなければ memory_day_text の代わりに 1 人目から載り、条件は同じに引く"""
    d, n_people, warmup = 5, 8, 3
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    note = opro.note_memory_text(["More people take a bath in the evening.", "Fewer people work late."])
    with tempfile.TemporaryDirectory() as tmp:
        runs: dict[str, tuple[RecordingChat, np.ndarray, list[list[dict[str, Any]]]]] = {}
        for name in ("default", "empty", "note"):
            rec = RecordingChat(rates)
            log_path = Path(tmp) / f"{name}.jsonl"
            if name == "default":     # group_note を渡さない（今までの呼び方）
                X, conds = trial.generate_group(d, "memory_person", n_people, rates, part, rec, seed=1, top_k=4,
                                                min_gap=0.03, warmup=warmup, max_tries=3, log_path=log_path)
            else:
                X, conds = trial.generate_group(d, "memory_person", n_people, rates, part, rec, seed=1, top_k=4,
                                                min_gap=0.03, warmup=warmup, max_tries=3, log_path=log_path,
                                                group_note="" if name == "empty" else note)
            runs[name] = (rec, X, conds)
        # (1) 空なら、引数を渡さないときとプロンプトが一字一句同じ
        assert runs["default"][0].messages == runs["empty"][0].messages
        # (2) 偽の応答は種だけで決まるので、1 日も条件も同じになる（条件の乱数の並びがずれていない）
        assert np.array_equal(runs["default"][1], runs["note"][1]) and runs["default"][2] == runs["note"][2]
        # (3) 群の文は 1 人目から全員に載り、コードのメモリ（MEMORY.）は載らない。条件の文は warmup の後に後ろへ付く
        for i, messages in enumerate(runs["note"][0].messages):
            user = messages[1]["content"]
            assert note in user and "MEMORY." not in user
            memory = user.split("\n\n", 1)[1]
            expected = "\n\n".join(t for t in (note, trial.person_text(runs["note"][2][i])) if t)
            assert memory == expected, f"{i} 人目の memory"
            if i < warmup:
                assert memory == note
        assert sum(1 for c in runs["note"][2] if c) > 0, "warmup の後に条件が付く人がいる"
        assert all("MEMORY." in m[1]["content"] for m in runs["default"][0].messages[warmup:])
    try:
        trial.generate_group(d, "memory_day", 2, rates, part, trial.FakeChat(rates), seed=1, top_k=4, min_gap=0.03,
                             warmup=1, max_tries=3, log_path=Path(tempfile.gettempdir()) / "unused.jsonl",
                             group_note=note)
        raise AssertionError("memory_person 以外で group_note を渡したのに止まらなかった")
    except ValueError as e:
        assert "memory_person" in str(e)
    print(f"v. 群の文: OK（{n_people} 人、空なら今と同じ、群の文 {len(note)} 字）")


def test_opro() -> None:
    """w. OPRO の回：空回しで 3 回書く。履歴の点数と並び、差の表、見せない語、群の文が日記に載ること、--first-round・--resume"""
    d, n_people, n_personas = 5, 8, 4
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    parser = opro.build_parser()
    common = ["--dry-run", "--groups", str(d), "--N", str(n_people), "--personas", str(n_personas), "--max-lines", "4",
              "--tag", "t"]
    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp)
        dirs = opro.run(parser.parse_args(common + ["--seeds", "1", "2", "3"]), out_root)
        assert [p.name for p in dirs] == [f"llm_dry_N{n_people}_seed{s}_t" for s in (1, 2, 3)]
        assert not (dirs[0] / "group05_opro.json").exists(), "前の回が無い 1 回目はコードのメモリで書く"
        records = [json.loads((p / "group05_opro.json").read_text(encoding="utf-8")) for p in dirs[1:]]
        # (1) 人物像の一覧のプロンプトは llm_memory_trial の --personas と同じ
        for p in dirs:
            menu = json.loads((p / "group05_personas.json").read_text(encoding="utf-8"))
            assert menu["messages"] == trial.persona_menu_messages(d, n_personas)
        # (2) 履歴：前の回の数だけあり、点数は npz から計算した値。1 回目は参考で、条件の文を外したコードのメモリを添える
        assert [len(r["history"]) for r in records] == [1, 2]
        for r in records:
            for h, run_dir in zip(r["history"], dirs):
                X_run = np.load(run_dir / "group05_memory_person.npz")["X"]
                assert opro.round_score(X_run, rates, part)._asdict() == {k: h[k] for k in opro.RoundScore._fields}
        reference = records[0]["history"][0]
        assert reference["kind"] == "reference" and reference["example_memory"].startswith("MEMORY.")
        assert "This person (" not in reference["example_memory"]
        assert records[1]["history"][1]["note"] == records[0]["note"]
        assert records[1]["history"][1]["score"] == records[0]["score"]["score"], "この回の点数が次の回の履歴に入る"
        # (3) プロンプト：履歴は点数の悪い順（最良が最後）。R1〜R4・起床・就寝・系列の語が無い
        prompt = records[1]["messages"][1]["content"]
        order = sorted(records[1]["history"], key=lambda h: -h["score"])
        positions = [prompt.index(f"Round {h['round']} ") for h in order]
        assert positions == sorted(positions)
        for r in records:
            assert r["messages"][0]["content"] == opro.OPTIMIZER_SYSTEM_PROMPT
            assert not FORBIDDEN_IN_REFLECTION.search(r["messages"][0]["content"] + r["messages"][1]["content"])
        # (4) 差の表：直前の回の行動者率 20 行と、時刻別の表 2 枚（見出し＋20 行）。差の表の 1 マスを確かめる
        gap_lines = records[0]["gap_text"].splitlines()
        assert sum(1 for ln in gap_lines if ln.startswith("- ")) == 20
        assert sum(1 for ln in gap_lines if ln.startswith("Hour starting at:")) == 2
        X1 = np.load(dirs[0] / "group05_memory_person.npz")["X"]
        diff = (trial.hourly_mean(sm.slot_rates(X1)) - trial.hourly_mean(rates)) * 100
        sleep_rows = [ln for ln in gap_lines if ln.startswith("Sleep: ")]
        cell = sleep_rows[1].split(": ", 1)[1].split()[0]
        assert cell == ("." if abs(diff[0, 0]) < 3 else f"{diff[0, 0]:+.0f}"), "差の表の睡眠・04 時台"
        # (5) 群の文：note は上限行以内。書く係には 1 人目から群の文が載り、コードのメモリは載らない
        for r, p in zip(records, dirs[1:]):
            assert 1 <= len(r["note"]) <= 4 and r["group_note"] == opro.note_memory_text(r["note"])
            log = [json.loads(line) for line in (p / "group05_memory_person.jsonl").read_text(encoding="utf-8").splitlines()]
            assert all(row["memory"].startswith(r["group_note"]) and "MEMORY." not in row["memory"] for row in log)
        # (6) 出力は pool_coverage がそのまま読む
        assert len(pc.collect_candidates(dirs, [], d, ["memory_person"]).X) == 3 * n_people
        # (7) --first-round：設定が違えば止まる。同じなら、その回を 1 回目として 2 回目から書く
        try:
            opro.run(parser.parse_args(common + ["--N", "6", "--tag", "u", "--seeds", "9", "--first-round", str(dirs[0])]),
                     out_root)
            raise AssertionError("1 回目と N が違うのに止まらなかった")
        except SystemExit as e:
            assert "設定が違う" in str(e)
        dirs_f = opro.run(parser.parse_args(common + ["--tag", "f", "--seeds", "9", "--first-round", str(dirs[0])]),
                          out_root)
        record_f = json.loads((dirs_f[1] / "group05_opro.json").read_text(encoding="utf-8"))
        assert record_f["previous_rounds"] == [dirs[0].name] and record_f["history"][0]["kind"] == "reference"
        # (8) --resume：終わった 3 回は読むだけ。4 回目の履歴は 3 件。途中で止まった回があれば止まる
        dirs4 = opro.run(parser.parse_args(common + ["--seeds", "1", "2", "3", "4", "--resume"]), out_root)
        record4 = json.loads((dirs4[3] / "group05_opro.json").read_text(encoding="utf-8"))
        assert len(record4["history"]) == 3 and record4["history"][2]["note"] == records[1]["note"]
        (dirs4[3] / opro.DONE_FILE).unlink()
        try:
            opro.run(parser.parse_args(common + ["--seeds", "1", "2", "3", "4", "--resume"]), out_root)
            raise AssertionError("途中の回があるのに止まらなかった")
        except SystemExit as e:
            assert "出力がある" in str(e)
    print(f"w. OPRO: OK（3 回 × {n_people} 人、3 回目のプロンプト {len(prompt)} 字）")


TAG_LINE = re.compile(r"^</?[a-z_]+>$")


def _strip_tags(text: str) -> list[str]:
    """テスト用。タグだけの行と空行を除いた行の並び（xml と plain の文が同じかを比べる）"""
    return [line for line in text.split("\n") if line and not TAG_LINE.match(line)]


def test_xml_prompt() -> None:
    """x. XML タグのプロンプト：plain は今と同じ、xml はタグを外すと plain と同じ文、1 日と条件も同じ"""
    d, n_people, warmup = 10, 9, 3
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    # (1) 日記の system と人物像の一覧
    for diary_format in trial.DIARY_FORMATS:
        plain = trial.diary_system_prompt(diary_format)
        xml = trial.diary_system_prompt(diary_format, "xml")
        assert plain == trial.diary_system_prompt(diary_format, "plain") and _strip_tags(xml) == _strip_tags(plain)
        assert all(f"<{tag}>" in xml for tag in ("role", "rules", "activities", "output_format"))
    assert trial.diary_system_prompt("segments") == trial.SYSTEM_PROMPT
    for hint in ("", "Add more people who bathe in the evening."):
        plain_m = trial.persona_menu_messages(d, 20, hint)
        xml_m = trial.persona_menu_messages(d, 20, hint, "xml")
        assert plain_m == trial.persona_menu_messages(d, 20, hint, "plain")
        assert [_strip_tags(m["content"]) for m in xml_m] == [_strip_tags(m["content"]) for m in plain_m]
        assert "<instruction>" in xml_m[1]["content"] and "<output_format>" in xml_m[1]["content"]
    # (2) 1 群ぶん：plain と xml で同じ種なら 1 日と条件が同じ（偽の応答は種だけで決まる）。user の文もタグを外すと同じ
    with tempfile.TemporaryDirectory() as tmp:
        runs: dict[str, tuple[RecordingChat, np.ndarray, list[list[dict[str, Any]]]]] = {}
        for style in ("default", "plain", "xml"):
            rec = RecordingChat(rates)
            kwargs: dict[str, Any] = {} if style == "default" else {"prompt_style": style}
            X, conds = trial.generate_group(d, "memory_person", n_people, rates, part, rec, seed=2, top_k=4,
                                            min_gap=0.03, warmup=warmup, max_tries=3,
                                            log_path=Path(tmp) / f"{style}.jsonl", personas=["A retired teacher."],
                                            **kwargs)
            runs[style] = (rec, X, conds)
        assert runs["default"][0].messages == runs["plain"][0].messages
        assert np.array_equal(runs["plain"][1], runs["xml"][1]) and runs["plain"][2] == runs["xml"][2]
        for i, (m_plain, m_xml) in enumerate(zip(runs["plain"][0].messages, runs["xml"][0].messages)):
            assert _strip_tags(m_xml[1]["content"]) == _strip_tags(m_plain[1]["content"]), f"{i} 人目の user"
            user = m_xml[1]["content"]
            assert user.startswith("<instruction>\n") and "<person>" in user and "<persona>" in user
            if i >= warmup:
                assert "<memory>" in user and "<hourly_gap>" in user
                assert ("<conditions>" in user) == bool(runs["xml"][2][i])
            else:
                assert "<memory>" not in user
        records = [json.loads(line) for line in (Path(tmp) / "xml.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(r["prompt_style"] == "xml" and r["react_steps"] == [] for r in records)
    try:
        trial.build_messages(d, "", prompt_style="json")
        raise AssertionError("知らない prompt_style で止まらなかった")
    except ValueError as e:
        assert "prompt_style" in str(e)
    print(f"x. XML タグのプロンプト: OK（system {len(trial.diary_system_prompt('segments', 'xml').splitlines())} 行、"
          f"{n_people} 人の user がタグを外すと plain と同じ）")


def test_table_gap() -> None:
    """y. 道具 table_gap：手で数えた距離・マス・日次の活動が挙がり、差が無ければそう書く。見せない語を含まない"""
    target = np.zeros((tg.NUM_ACT20, tg.NUM_SLOTS))
    target[SLEEP], target[MEALS] = 0.5, 0.5             # どの時刻も半数が睡眠、半数が食事
    part = np.zeros(tg.NUM_ACT20)
    part[SLEEP], part[MEALS] = 0.5, 0.5
    X_done = np.full((3, tg.NUM_SLOTS), SLEEP, dtype=np.int8)
    # (1) 全部睡眠の下書き：足した後は睡眠 100%・食事 0%。距離は (50 + 50) / 20 = 5.00 ポイントのまま
    text = trial.table_gap_text(X_done, target, part, np.full(tg.NUM_SLOTS, SLEEP, dtype=np.int8), top_k=3, min_gap=0.03)
    lines = text.split("\n")
    assert "5.00 now, 5.00 with your draft." in text and "diary 4" in lines[0]
    k_over = lines.index("Hours where your draft adds to an activity that already has too MANY people:")
    assert lines[k_over + 1:k_over + 4] == [f"- Sleep, {trial.hour_label(h)}: survey 50%, with your draft 100%"
                                            for h in range(3)]
    k_under = lines.index("Hours where too FEW people are doing an activity and your draft does something else:")
    assert lines[k_under + 1] == "- Meals, 04:00-05:00: survey 50%, with your draft 0%; your draft: Sleep"
    assert "- Sleep: survey 50%, with your draft 100%" in lines and "- Meals: survey 50%, with your draft 0%" in lines
    # (2) 全部食事の下書き：睡眠 75%・食事 25% で距離は 2.50。多すぎの睡眠は下書きに無く、足りない食事は下書きが主にしている
    text = trial.table_gap_text(X_done, target, part, np.full(tg.NUM_SLOTS, MEALS, dtype=np.int8), top_k=3, min_gap=0.03)
    assert "5.00 now, 2.50 with your draft." in text and "No large differences remain around your draft." in text
    # (3) 実際の群で、見せない語を含まない。道具の説明にも含まない
    rates, part_d = tg.load_rates20()[5], tg.load_participation20()[5]
    X = _fake_rows(rates, 8, 1)
    text = trial.table_gap_text(X[:7], rates, part_d, X[7], top_k=6, min_gap=0.03)
    assert not FORBIDDEN_IN_REFLECTION.search(text) and not FORBIDDEN_IN_REFLECTION.search(trial.react_tool_text(2))
    assert sum(1 for line in text.split("\n") if line.startswith("- ")) <= 6 * 4
    print(f"y. 道具 table_gap: OK（手で数えた距離 5.00 → 5.00・2.50、実際の群で {len(text.splitlines())} 行）")


class SchemaRecordingChat(RecordingChat):
    """テスト用。メッセージに加えて、種と出力の型も記録する"""

    def __init__(self, target: np.ndarray) -> None:
        super().__init__(target)
        self.seeds: list[int] = []
        self.schemas: list[dict[str, Any] | None] = []

    def chat(self, messages: list[dict[str, str]], seed: int, schema: dict[str, Any] | None = None,
             max_tokens: int | None = None) -> tuple[str, dict[str, Any]]:
        """種と型を記録してから、偽の応答を返す"""
        self.seeds.append(seed)
        self.schemas.append(schema)
        return super().chat(messages, seed, schema, max_tokens)


def test_react() -> None:
    """z. ReAct：warmup までは 1 回、その後は check 2 回で打ち切り、最後の segments を採る。記録と止まる設定、直し方の 1 文"""
    d, n_people, warmup, checks = 10, 6, 3, 2
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    with tempfile.TemporaryDirectory() as tmp:
        rec = SchemaRecordingChat(rates)
        log_path = Path(tmp) / "react.jsonl"
        X, _ = trial.generate_group(d, "memory_person", n_people, rates, part, rec, seed=4, top_k=6, min_gap=0.03,
                                    warmup=warmup, max_tries=3, log_path=log_path, prompt_style="xml",
                                    react_checks=checks)
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        # (1) 応答の数：warmup までは 1 人 1 回、その後は 1 人 (checks + 1) 回。種はすべて違う
        assert len(rec.seeds) == warmup + (n_people - warmup) * (checks + 1) and len(set(rec.seeds)) == len(rec.seeds)
        for r in records[:warmup]:
            assert r["react_steps"] == [] and r["react_checks"] == 0 and r["tries"] == 1
        assert all(s is None for s in rec.schemas[:warmup]) and "<tool>" not in rec.messages[0][1]["content"]
        # (2) warmup の後：check → check → submit。最後の型は submit だけ。会話は 1 回ごとに 2 通ずつ伸びる
        for j, r in enumerate(records[warmup:]):
            steps = r["react_steps"]
            assert [st["action"] for st in steps] == ["check", "check", "submit"] and r["react_checks"] == checks
            assert all("observation" in st for st in steps[:2]) and "observation" not in steps[2]
            assert np.array_equal(np.array(steps[-1]["row"], dtype=np.int8), X[warmup + j])
            assert r["content"] == steps[-1]["content"] and r["tries"] == checks + 1
            base = warmup + j * (checks + 1)
            for t in range(checks + 1):
                schema = rec.schemas[base + t]
                assert schema is not None
                expected = ["check"] if t == 0 else ["submit"] if t == checks else ["check", "submit"]
                assert schema["properties"]["action"]["enum"] == expected, f"{t} 回目の型"
                assert len(rec.messages[base + t]) == 2 + 2 * t
            assert "<tool>" in rec.messages[base][1]["content"]
            assert rec.messages[base + 1][-1]["content"].startswith("<observation>\n")
            assert rec.messages[base + 2][-1]["content"].endswith('the action must be "submit".')
    # (3) 併用できない設定で止まる
    bad_settings: list[tuple[dict[str, Any], str]] = [({"diary_format": "outline_first", "react_checks": 1}, "segments"),
                                                       ({"react_checks": 4}, "10 回"),
                                                       ({"group_note": "NOTE", "prompt_style": "xml"}, "plain")]
    for kwargs, message in bad_settings:
        try:
            trial.generate_group(d, "memory_person", warmup + 1, rates, part, trial.FakeChat(rates), seed=1, top_k=6,
                                 min_gap=0.03, warmup=warmup, max_tries=3,
                                 log_path=Path(tempfile.gettempdir()) / "unused.jsonl", **kwargs)
            raise AssertionError(f"止まらなかった: {kwargs}")
        except ValueError as e:
            assert message in str(e), str(e)
    print(f"z. ReAct: OK（{n_people} 人、応答 {len(rec.seeds)} 回、warmup の後は check {checks} 回で打ち切り）")
    # (4) 直し方の 1 文：none は今までと同じ文、boundary は最後に 1 行だけ足す。知らない名前は止める
    assert trial.react_tool_text(checks) == trial.react_tool_text(checks, "none")
    plain_tool, hinted = trial.react_tool_text(checks), trial.react_tool_text(checks, "boundary")
    assert hinted == plain_tool + "\n" + trial.REACT_HINTS["boundary"]
    assert not FORBIDDEN_IN_REFLECTION.search(hinted)
    try:
        trial.react_tool_text(checks, "unknown")
        raise AssertionError("知らない react_hint で止まらない")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        rec = SchemaRecordingChat(rates)
        log_path = Path(tmp) / "hint.jsonl"
        trial.generate_group(d, "memory_person", 4, rates, part, rec, seed=4, top_k=6, min_gap=0.03, warmup=3,
                             max_tries=3, log_path=log_path, prompt_style="xml", react_checks=checks,
                             react_hint="boundary")
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert [r["react_hint"] for r in records] == ["none"] * 3 + ["boundary"]
        assert trial.REACT_HINTS["boundary"] in rec.messages[3][1]["content"]


def dry_trial_argv(out_root: Path, tag: str, groups: list[int], extra: list[str] | None = None) -> list[str]:
    """aa〜ac で使う、空回しの llm_memory_trial.py の引数（--seed は付けない）"""
    return ["--dry-run", "--out-root", str(out_root), "--tag", tag, "--groups", *map(str, groups),
            "--conditions", "none", "memory_person", "--N", "8", "--warmup", "3", "--personas", "3", *(extra or [])]


def jsonl_without_seconds(path: Path) -> list[dict[str, Any]]:
    """jsonl を読み、回すたびに変わる所要時間（seconds）を除く"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_parallel_groups() -> None:
    """aa. 群を同時に回しても、順に回したときと同じ生成物・同じ並びの表になる"""
    groups = [5, 0, 10]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        seq = trial.run_trial(trial.parse_args([*dry_trial_argv(root, "seq", groups), "--seed", "3"]))
        par = trial.run_trial(trial.parse_args([*dry_trial_argv(root, "par", groups), "--seed", "3",
                                                "--parallel-groups", "3"]))
        for d in groups:
            for condition in ("none", "memory_person"):
                name = f"group{d:02d}_{condition}"
                assert np.array_equal(np.load(seq / f"{name}.npz")["X"], np.load(par / f"{name}.npz")["X"]), name
                assert jsonl_without_seconds(seq / f"{name}.jsonl") == jsonl_without_seconds(par / f"{name}.jsonl")
        s_seq, s_par = pd.read_csv(seq / "summary.csv"), pd.read_csv(par / "summary.csv")
        assert list(zip(s_par["group"], s_par["condition"])) == [(d, c) for d in groups
                                                                  for c in ("none", "memory_person")]
        drop = ["stem", "minutes"]
        pd.testing.assert_frame_equal(s_seq.drop(columns=drop), s_par.drop(columns=drop))
        for table in ("curve.csv", "participation.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(seq / table).drop(columns=["stem"]),
                                          pd.read_csv(par / table).drop(columns=["stem"]))
        assert json.loads((par / "args.json").read_text(encoding="utf-8"))["parallel_groups"] == 3
    print(f"aa. 群の並列: OK（群 {groups} を順と 3 本同時で回し、生成物と表が一致）")


def test_personas_from() -> None:
    """ab. --personas-from：写し元の人物像をそのまま使い、写し元を記録する。合わない設定で止まる"""
    d, own = 5, ["Alpha person.", "Beta person.", "Gamma person."]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "src_run"
        src.mkdir()
        (src / f"group{d:02d}_personas.json").write_text(json.dumps({"group": d, "personas": own, "content": "C"}),
                                                          encoding="utf-8")
        out = trial.run_trial(trial.parse_args([*dry_trial_argv(root, "copy", [d]), "--seed", "1",
                                                "--personas-from", str(src)]))
        record = json.loads((out / f"group{d:02d}_personas.json").read_text(encoding="utf-8"))
        assert record["personas"] == own and record["content"] == "C"
        assert record["copied_from"] == str(src / f"group{d:02d}_personas.json")
        used = [r["persona"] for r in jsonl_without_seconds(out / f"group{d:02d}_memory_person.jsonl")]
        assert set(used) == set(own), "写し元の 3 人だけが添えられる（偽の LLM の人物像は使わない）"
        # 人数が違う・写し元に群が無い、は群のスレッドで止まり、run_trial がその例外を投げ直す
        bad_runs: list[tuple[list[str], type[Exception]]] = [
            (["--personas", "4", "--personas-from", str(src)], ValueError),
            (["--groups", "0", "--personas-from", str(src)], FileNotFoundError)]
        for k, (extra, error) in enumerate(bad_runs):
            try:
                trial.run_trial(trial.parse_args([*dry_trial_argv(root, f"bad{k}", [d]), "--seed", "1", *extra]))
                raise AssertionError(f"止まらなかった: {extra}")
            except error:
                pass
        try:
            trial.parse_args(["--dry-run", "--personas-from", str(src)])
            raise AssertionError("--personas なしの --personas-from で止まらない")
        except SystemExit:
            pass
    print("ab. 人物像の写し: OK（写し元の 3 人をそのまま使い、写し元を記録。合わない設定で止まる）")


def test_run_seeds() -> None:
    """ac. 種のランナー：同時に回す数、done.txt での飛ばし、途中のフォルダの回し直し、コードの記録"""
    # (1) 同時に回す数：積はスロット数以下。群がスロットより多ければ群をスロット数まで
    assert rs.plan_parallel(2, 4) == (2, 2) and rs.plan_parallel(2, 1) == (1, 1)
    assert rs.plan_parallel(6, 4) == (1, 4) and rs.plan_parallel(1, 4) == (4, 1) and rs.plan_parallel(3, 8) == (2, 3)
    groups, seeds = [5, 0], [1, 2]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        argv = dry_trial_argv(root, "runner", groups)
        dirs = {s: root / trial.run_stem("dry", 8, s, "runner") for s in seeds}
        # (2) 2 種を同時に回す：どちらにも終わりの印・ログ・コードの記録が残り、子には --parallel-groups 2 が渡る
        assert rs.run_seeds(seeds, 4, argv)
        for s, out in dirs.items():
            for name in ("done.txt", "run.log", "code_version.txt", "code.patch", "summary.csv"):
                assert (out / name).exists(), f"種 {s} の {name}"
            assert "# md5" in (out / "code_version.txt").read_text(encoding="utf-8")
            assert json.loads((out / "args.json").read_text(encoding="utf-8"))["parallel_groups"] == 2
            assert list(pd.read_csv(out / "summary.csv")["group"].unique()) == groups
        # (3) もう一度回すと、終わった種は飛ばす（done.txt は書き直さない）
        stamp = {s: (out / "done.txt").read_text(encoding="utf-8") for s, out in dirs.items()}
        mtime = {s: (out / "done.txt").stat().st_mtime_ns for s, out in dirs.items()}
        assert rs.run_seeds(seeds, 4, argv)
        assert all((out / "done.txt").stat().st_mtime_ns == mtime[s] for s, out in dirs.items())
        # (4) done.txt の無いフォルダは途中で止まったものとして消し、回し直す
        (dirs[2] / "done.txt").unlink()
        (dirs[2] / "leftover.txt").write_text("x", encoding="utf-8")
        assert rs.run_seeds(seeds, 4, argv)
        assert not (dirs[2] / "leftover.txt").exists() and (dirs[2] / "done.txt").exists()
        assert (dirs[1] / "done.txt").read_text(encoding="utf-8") == stamp[1]
        # (5) 子が失敗した種は done.txt を置かず False を返す（--groups 99 は無い群）
        assert not rs.run_seeds([7], 4, dry_trial_argv(root, "fail", [99]))
        assert not (root / trial.run_stem("dry", 8, 7, "fail") / "done.txt").exists()
    # (6) ランナーが付ける引数を -- の後ろに書くと止まる
    for reserved in (["--seed", "3"], ["--parallel-groups", "2"]):
        try:
            rs.run_seeds([1], 4, ["--dry-run", *reserved])
            raise AssertionError(f"止まらなかった: {reserved}")
        except ValueError:
            pass
    print(f"ac. 種のランナー: OK（種 {seeds} を同時に回し、飛ばし・回し直し・失敗の扱いを確認）")


def test_tot() -> None:
    """ae. ToT：1 回目だけ枝を書き、枝 0 は XR の 1 回目と同じ。最小の距離の枝で続け、枝は jsonl に残る。止まる設定"""
    d, n_people, warmup, checks, n_branches = 10, 6, 3, 2, 3
    rates, part = tg.load_rates20()[d], tg.load_participation20()[d]
    common: dict[str, Any] = {"top_k": 6, "min_gap": 0.03, "warmup": warmup, "max_tries": 3, "prompt_style": "xml",
                              "react_checks": checks}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs: dict[str, tuple[np.ndarray, list[dict[str, Any]], SchemaRecordingChat]] = {}
        variants: list[tuple[str, dict[str, Any]]] = [("xr", {}), ("one", {"tot_branches": 1}),
                                                       ("tot", {"tot_branches": n_branches})]
        for name, extra in variants:
            rec = SchemaRecordingChat(rates)
            log_path = root / f"{name}.jsonl"
            X, _ = trial.generate_group(d, "memory_person", n_people, rates, part, rec, seed=4, log_path=log_path,
                                        **common, **extra)
            runs[name] = (X, jsonl_without_seconds(log_path), rec)
        X_xr, rec_xr, chat_xr = runs["xr"]
        X_tot, rec_tot, chat_tot = runs["tot"]
        # (1) tot_branches = 1 は引数を渡さないとき（XR）と同じ生成物・同じ種
        assert np.array_equal(runs["one"][0], X_xr) and runs["one"][1] == rec_xr and runs["one"][2].seeds == chat_xr.seeds
        assert all("branches" not in st for r in rec_xr for st in r["react_steps"])
        # (2) 応答の数：warmup の後は 1 人 (checks + 1) + (n_branches − 1) 回。種はすべて違う
        per_person = checks + 1 + n_branches - 1
        assert len(chat_tot.seeds) == warmup + (n_people - warmup) * per_person
        assert len(set(chat_tot.seeds)) == len(chat_tot.seeds)
        assert rec_tot[:warmup] == rec_xr[:warmup] and np.array_equal(X_tot[:warmup], X_xr[:warmup])
        for j, r in enumerate(rec_tot[warmup:]):
            i = warmup + j
            steps = r["react_steps"]
            first, branches = steps[0], steps[0]["branches"]
            assert r["tot_branches"] == n_branches and r["tries"] == per_person
            assert [b["branch"] for b in branches] == list(range(n_branches))
            assert all("branches" not in st for st in steps[1:]), "2 回目からは枝を書かない"
            # (3) 枝 0 の種と下書きは XR の 1 回目と同じ（偽の LLM の下書きは種だけで決まる）
            base_tot, base_xr = warmup + j * per_person, warmup + j * (checks + 1)
            assert chat_tot.seeds[base_tot] == chat_xr.seeds[base_xr] == trial.branch_seed(4, i, 0, 0, 3)
            assert chat_tot.seeds[base_tot + 1:base_tot + n_branches] == [trial.branch_seed(4, i, b, 0, 3)
                                                                         for b in range(1, n_branches)]
            assert branches[0]["row"] == rec_xr[i]["react_steps"][0]["row"]
            # (4) 選ぶのは、書き終えた人に足したときの距離が最小の枝（同じなら番号の小さい枝）。その枝で会話を続ける
            distances = [trial.draft_distance(X_tot[:i], rates, np.array(b["row"], dtype=np.int8)) for b in branches]
            assert [b["distance"] for b in branches] == [round(x, 4) for x in distances]
            chosen = int(np.argmin(distances))
            assert first["chosen_branch"] == chosen and first["row"] == branches[chosen]["row"]
            assert first["content"] == branches[chosen]["content"]
            assert chat_tot.messages[base_tot + n_branches][-2] == {"role": "assistant",
                                                                    "content": branches[chosen]["content"]}
            # 枝はすべて同じ会話（最初のメッセージ）から書く
            assert all(chat_tot.messages[base_tot + b] == chat_tot.messages[base_tot] for b in range(n_branches))
            # 2 回目の種は本筋の通し番号のまま（XR の 2 回目と同じ式）
            assert chat_tot.seeds[base_tot + n_branches] == trial.branch_seed(4, i, 0, 1, 3)
            assert np.array_equal(np.array(steps[-1]["row"], dtype=np.int8), X_tot[i])
    # (5) 合わない設定で止まる
    bad_settings: list[tuple[dict[str, Any], str]] = [({"tot_branches": 3}, "react_checks"),
                                                       ({"tot_branches": 5, "react_checks": 2}, "枝の応答"),
                                                       ({"tot_branches": 0, "react_checks": 2}, "1 以上")]
    for kwargs, message in bad_settings:
        try:
            trial.generate_group(d, "memory_person", warmup + 1, rates, part, trial.FakeChat(rates), seed=1, top_k=6,
                                 min_gap=0.03, warmup=warmup, max_tries=3,
                                 log_path=Path(tempfile.gettempdir()) / "unused.jsonl", **kwargs)
            raise AssertionError(f"止まらなかった: {kwargs}")
        except ValueError as e:
            assert message in str(e), str(e)
    for argv in (["--dry-run", "--tot-branches", "3"], ["--dry-run", "--react-checks", "2", "--tot-branches", "0"]):
        try:
            trial.parse_args(argv)
            raise AssertionError(f"止まらなかった: {argv}")
        except SystemExit:
            pass
    print(f"ae. ToT: OK（{n_people} 人、枝 {n_branches} 本、応答 {len(chat_tot.seeds)} 回。枝 0 は XR の 1 回目と同じ）")


def test_seed_placeholder() -> None:
    """af. run_seeds の {seed} と --personas-from の複数のフォルダ：種ごと・群ごとの写し元の人物像を使う"""
    assert rs.seed_argv(["--personas-from", "a/seed{seed}_x", "b", "--tag", "t"], 42) == \
        ["--personas-from", "a/seed42_x", "b", "--tag", "t"]
    groups, seeds = [5, 0], [1, 2]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 群 5 の人物像は first_seed{s}、群 0 の人物像は second_seed{s} だけにある
        for s in seeds:
            for d, folder in ((5, "first"), (0, "second")):
                src = root / f"{folder}_seed{s}"
                src.mkdir()
                personas = [f"Person {k} of group {d}, seed {s}." for k in range(3)]
                (src / f"group{d:02d}_personas.json").write_text(
                    json.dumps({"group": d, "personas": personas, "content": "C"}), encoding="utf-8")
        argv = dry_trial_argv(root, "placeholder", groups,
                              ["--personas-from", str(root / "first_seed{seed}"), str(root / "second_seed{seed}")])
        assert rs.run_seeds(seeds, 4, argv)
        for s in seeds:
            out = root / trial.run_stem("dry", 8, s, "placeholder")
            for d, folder in ((5, "first"), (0, "second")):
                record = json.loads((out / f"group{d:02d}_personas.json").read_text(encoding="utf-8"))
                assert record["copied_from"] == str(root / f"{folder}_seed{s}" / f"group{d:02d}_personas.json")
                used = {r["persona"] for r in jsonl_without_seconds(out / f"group{d:02d}_memory_person.jsonl")}
                assert used == {f"Person {k} of group {d}, seed {s}." for k in range(3)}
    print(f"af. 種ごとの写し元: OK（種 {seeds} × 群 {groups} が、種と群に合うフォルダの人物像を使う）")


def _write_leaderboard_inputs(root: Path) -> dict[str, Path]:
    """テスト ad の小さな入力（採点 CSV 2 つ・選び直しの出力 2 つ・jsonl・methods.csv・metrics.csv）を root の下に書く

    Returns:
        "scores"・"pool"・"llm"・"methods"・"metrics" → 場所
    """
    paths = {name: root / name for name in ("scores", "pool", "llm")}
    for path in paths.values():
        path.mkdir()
    head = "kind,label,group,resolution,n_people,floor_mae_pt,rate_mae_pt,part_mae_pt,violations_mean\n"
    (paths["scores"] / "scores_a.csv").write_text(
        head + "llm,llm_m_N100_seed42_t:memory_person,5,act20,100,1.0,2.0,3.0,0.5\n"
        "llm,llm_m_N100_seed43_t:memory_person,5,act20,100,1.0,1.0,2.0,0.7\n"
        "llm,tagA:selected,5,act20,100,1.0,0.9,2.1,0.2\n"
        "llm,tagB:selected,5,act20,100,1.0,0.95,2.2,0.3\n"
        "sa,sa_x_seed42_pool,5,act20,100,1.0,0.2,6.0,0.1\n")
    (paths["scores"] / "scores_b.csv").write_text(head + "llm,tagA:selected,5,act20,100,1.0,0.9,2.1,0.2\n")
    os.utime(paths["scores"] / "scores_a.csv", (1_000_000, 1_000_000))       # a が古いファイル
    runs = ["outputs/llm_memory_trial/llm_m_N100_seed42_t", "outputs/llm_memory_trial/llm_m_N100_seed43_t"]
    for tag, objective, day_weight in (("tagA", "floor", 1.0), ("tagB", None, 0.05)):
        (paths["pool"] / tag).mkdir()
        (paths["pool"] / tag / "args.json").write_text(json.dumps(
            {"llm": runs, "llm_conditions": ["memory_person"], "objective": objective, "day_weight": day_weight,
             "n_pick": 100}))
        (paths["pool"] / tag / "summary.csv").write_text(
            "group,method,n_candidates,floor_part_pt\n5,greedy,200,2.0\n5,greedy_swap,200,2.0\n")
    for run, seconds in (("llm_m_N100_seed42_t", [10.0, 20.0]), ("llm_m_N100_seed43_t", [30.0])):
        (paths["llm"] / run).mkdir()
        (paths["llm"] / run / "group05_memory_person.jsonl").write_text(
            "".join(json.dumps({"i": i, "seconds": s}) + "\n" for i, s in enumerate(seconds)))
    paths["methods"] = root / "methods.csv"
    paths["methods"].write_text(
        "method_id,name_ja,role,parent,change,labels,cli,date,decision,decision_reason,setup,report\n"
        "A,手法 A,手法,,a,tagA:selected,,2026-12-01,基準,,,\n"
        "Bm,手法 B,手法,A,b,tagB:selected,,2026-12-02,不採用,,,\n"
        "R,1 回,手法,,r,llm_m_N100_seed42_t:memory_person,,2026-11-30,採用,,,\n"
        "S,SA,比較手法,,s,sa_x_seed42_pool,,2026-11-17,比較手法,,,\n")
    paths["metrics"] = root / "metrics.csv"
    rows = [("rate_mae_pt", "min", "yes", "yes"), ("part_mae_pt", "min", "yes", "no"),
            ("violations_mean", "min", "yes", "yes"), ("rate_over_floor", "min", "no", "yes"),
            ("part_over_floor", "min", "no", "no"), ("floor_part_pt", "none", "no", "no"),
            ("n_runs", "none", "no", "no"), ("run_rate_mae_mean", "min", "no", "no"),
            ("run_rate_mae_sd", "none", "no", "no"), ("sec_per_diary", "min", "no", "no")]
    paths["metrics"].write_text("column,name_ja,unit,direction,role,pareto,wide,source,definition\n"
                                + "".join(f"{c},{c},,{d},,{p},{w},,\n" for c, d, p, w in rows))
    return paths


def test_leaderboard() -> None:
    """ad. 手法の表（build_leaderboard）"""
    # 非劣の判定：行 1 は行 0 と行 3 に負ける。行 0 と行 3 は同じ値で引き分け、行 2 は 2 列目だけ負けるので非劣
    values = np.array([[1.0, 1.0], [2.0, 2.0], [0.5, 3.0], [1.0, 1.0]])
    assert bl.pareto_front(values) == [[], [0, 3], [], []]
    directions = pd.DataFrame({"column": ["a", "b", "c"], "direction": ["min", "max", "abs_min"],
                               "pareto": ["yes", "yes", "yes"]})
    oriented = bl.oriented(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [-3.0]}), directions)
    assert np.allclose(oriented, [[1.0, -2.0, 3.0]])

    with tempfile.TemporaryDirectory() as tmp:
        paths = _write_leaderboard_inputs(Path(tmp))
        methods, metrics = bl.load_methods(paths["methods"]), bl.load_metrics(paths["metrics"])
        scores = bl.load_scores(paths["scores"])
        assert scores.loc[scores["label"] == "tagA:selected", "source_csv"].tolist() == ["scores_a.csv"]
        long = bl.build_long(methods, scores, paths["pool"], paths["llm"])
        long = bl.order_columns(bl.mark_non_dominated(long, metrics), metrics)
        row = {r["method_id"]: r for r in long.to_dict("records")}
        a, b, r, s = row["A"], row["Bm"], row["R"], row["S"]
        assert (a["population"], a["n_candidates"], a["compare_set"]) == ("selected", 200, "act20|g05|selected|n200")
        assert (a["select_objective"], b["select_objective"]) == ("floor", "sum・日次の重み 0.05")
        assert (a["llm"], a["seeds"], a["n_runs"]) == ("m", "42 43", 2)
        assert np.isclose(a["run_rate_mae_mean"], 1.5) and np.isclose(a["run_rate_mae_sd"], np.std([2.0, 1.0], ddof=1))
        assert np.isclose(a["sec_per_diary"], 20.0) and np.isclose(r["sec_per_diary"], 15.0)
        assert np.isclose(a["rate_over_floor"], 0.9) and np.isclose(a["part_over_floor"], 1.05)
        assert a["non_dominated"] is True and b["non_dominated"] is False and b["dominated_by"] == "A"
        assert (r["population"], r["n_runs"]) == ("single_run", 1) and np.isnan(r["run_rate_mae_sd"])
        assert s["population"] == "baseline" and s["non_dominated"] is None     # 比較手法は判定しない
        wide = bl.build_wide(long, metrics, list(methods["method_id"]))
        assert list(wide["method_id"]) == ["A", "Bm", "R", "S"]
        assert list(wide["nd_groups"])[:2] == ["5", ""] and list(wide["dominated_groups"])[:2] == ["", "5"]
        assert np.isclose(wide["rate_mae_pt@g05"].to_numpy(dtype=float)[0], 0.9)

        # 同じ行の値がファイルによって違えば止まる
        (paths["scores"] / "scores_c.csv").write_text(
            "kind,label,group,resolution,n_people,floor_mae_pt,rate_mae_pt,part_mae_pt,violations_mean\n"
            "llm,tagA:selected,5,act20,100,1.0,0.8,2.1,0.2\n")
        try:
            bl.load_scores(paths["scores"])
            raise AssertionError("値の違う行で止まらなかった")
        except ValueError:
            pass
        # methods.csv・metrics.csv の書き間違いで止まる
        paths["methods"].write_text(paths["methods"].read_text().replace("A,b,tagB", "Z,b,tagB"))
        paths["metrics"].write_text(paths["metrics"].read_text().replace("n_runs,n_runs,,none,,no", "n_runs,n_runs,,none,,yes"))
        for loader, path in ((bl.load_methods, paths["methods"]), (bl.load_metrics, paths["metrics"])):
            try:
                loader(path)
                raise AssertionError(f"{path.name} の書き間違いで止まらなかった")
            except ValueError:
                pass
    print("ad. 手法の表: OK（非劣の判定・集団と候補の本数・1 回ずつの値・秒数・床の倍率・出どころ・書き間違いの検出）")


def main() -> None:
    """全テストを順に実行する"""
    test_segments_to_slots()
    test_invalid_segments()
    test_repair()
    test_round_trip()
    test_memory_text()
    test_dry_run()
    test_matches_source()
    test_memory_day_text()
    test_person_conditions()
    test_sources_derived_and_rules()
    test_scoring()
    test_rewrite()
    test_rates_first()
    test_pool_coverage()
    test_compare_models()
    test_personas()
    test_source_curve()
    test_mip_select()
    test_reflexion()
    test_reflexion_prompt_variant()
    test_outline_first()
    test_group_note()
    test_opro()
    test_xml_prompt()
    test_table_gap()
    test_react()
    test_parallel_groups()
    test_personas_from()
    test_run_seeds()
    test_leaderboard()
    test_tot()
    test_seed_placeholder()
    print("すべて OK")


if __name__ == "__main__":
    main()
