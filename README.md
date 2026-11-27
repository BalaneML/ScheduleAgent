# ScheduleAgent

LLM に日本の 1 日の活動スケジュールを 1 人ずつ書かせ、社会生活基本調査 2021 の公表統計（集計表）に合わせる研究のリポジトリです。個票は使いません。

いま入っているのは試行 `src/llm_memory_trial.py` です。書いた活動スケジュールは確定とし、後から直しません（足すだけ）。条件は次の 4 つです。

| 条件 | メモリの中身 |
|---|---|
| `none` | メモリなし。毎回同じプロンプトで 1 人ぶん書く |
| `memory` | 生成済みの時刻別行動者率と集計表の差が大きい箇所（不足・超過それぞれ上位 `top_k` 個）。11/17 の版 |
| `memory_day` | 日次行動者率の差と、差が大きい時間帯の「多すぎる活動・足りない活動」の組。集団の数字だけ |
| `memory_person` | `memory_day` に「この人の条件」（今日しない・する活動、ある時間帯にしている活動）を足す |

`--show-rates-first` を付けると、どの条件でも 1 人目から毎回、その群の時刻別行動者率の要点（1 時間ごとに 5% 以上の活動と割合）をプロンプトに載せます。LLM に見せた文は出力フォルダの `group{d:02d}_rates_first.txt` に残ります。

`--personas 20` を付けると、群ごとに 1 回だけ LLM に「平日の過ごし方が互いに違う 20 人の人物像」を書かせ、1 人に 1 つずつ日記のプロンプトに添えます。どの人物像もほぼ同じ回数使います。人物像の一覧は `group{d:02d}_personas.json` に、各人に添えた人物像は jsonl の `persona` に残ります。人物像の割合は現実と合わないので、候補の型を広げる用途で使い、割合は `pool_coverage.py` の選び直しに任せます。

```mermaid
flowchart LR
    T["tg.load_rates20()[d]<br/>target (20, 96)"] --> MD["memory_day_text(X_done, target, part, top_k, min_gap)"]
    PART["tg.load_participation20()[d]<br/>part (20,)"] --> MD
    PART --> PC["person_conditions(...)<br/>conds"]
    T --> PC
    MD --> P["build_messages(d, memory)"]
    PC --> PT["person_text(conds)"] --> P
    P --> L["client.chat(messages, seed)<br/>content"]
    L --> S["segments_to_slots(segments)<br/>row (96,)"]
    S --> X["X_done に row を足す（確定）"]
    X --> MD
    X --> PC
    X --> SC["score_pools.py<br/>LLM・SA・DGM を同じ指標で採点"]
```

## ファイル

| ファイル | 中身 |
|---|---|
| `src/llm_memory_trial.py` | 試行の本体。LLM には OpenAI 互換の API（llama.cpp の `llama-server` など）でつなぐ |
| `src/schedule_metrics.py` | 採点の指標。較正に使う 2 表、評価だけに残す表（起床・就寝）、系列、R1〜R4 の違反、条件に従った割合 |
| `src/rewrite_trial.py` | 作業 D。llm_memory_trial の出力を出発点に、差に効いている人を LLM に書き直させ、較正の 2 表との差が下がれば採る。`--select shrink` で選ぶ範囲を SA のように広く → 狭くする |
| `src/pool_coverage.py` | LLM の出力と書き直しの提案（採らなかったものも含む）をすべて候補にし、コードが候補から 100 人を選び直す。目的の既定は、各表の床を超えた分だけを数える `floor`（床より下へは合わせない）。`--llm-conditions` で読む条件を絞り、`--source-counts` で「k 回ぶんの出力だけで選び直すと、どこまで合うか」の曲線を出す（`--source-prefix` なら前から k 回の 1 通りだけ）。LLM は呼ばない |
| `src/reflexion_trial.py` | 改善案 A2（振り返り）。人物像つき memory_person を回ごとに書き、2 回目からは書く前に、前の回までの候補から選び直して残った差を LLM に振り返らせ、notes を人物像の一覧のプロンプトに足す。設定は `docs/reflexion_setup.md` |
| `src/mip_select.py` | 改善案 A5。`pool_coverage.py` と同じ候補・同じ目的の選び直しを、混合整数計画として HiGHS（`highspy`）で厳密に解く。今の手順（貪欲法 → 入れ替え）と厳密解・下界の差と、「k 回ぶんの出力だけで床に届くか」を測る。LLM は呼ばない |
| `src/score_pools.py` | LLM・SA・DGM（2 段階学習）の生成物を同じ指標で採点し、1 つの CSV に書く |
| `src/stula_targets.py` | 集計表 2 つを 28 群 × 20 活動の配列で読む。DomainTransfer_trial の `sa_targets.py` からの写し |
| `src/stula_derived_times.py` | 公表の規則で起床・就寝時刻を決め、平均時刻編の公表値を読む。DomainTransfer_trial の `src/eval` などからの写し |
| `src/schedule_rules.py` | SA のルール R1〜R4 の違反を数える（評価だけに使う）。DomainTransfer_trial の `sa_core.py` からの写し |
| `src/compare_models.py` | 2 つの LLM の生成物（none・memory_person）を比べる。none の偏りのモデル間の相関、本数と条件の内訳をそろえて混ぜた候補での選び直し、1 本あたりの所要時間とやり直しの回数 |
| `src/test_llm_memory_trial.py` | 単体テスト 19 項目（a〜s）。g と j は写し元と同じ値が返るかを確かめる |

## 準備

```bash
uv sync    # pyproject.toml・uv.lock から .venv を作る（Python 3.14）
```

集計表の CSV の置き場所は、環境変数 `SCHEDULE_AGENT_STULA_DIR` で指定します。指定しなければ `data/processed/stula/` を読みます。`data/` と `outputs/` は git で管理しません。

| CSV | 使うところ |
|---|---|
| `timeband_weekday.csv`・`timeuse_participation.csv` | 生成（メモリ）と採点。LLM を回す端末にも要る |
| `meantime_wake.csv`・`meantime_bed.csv` | 採点だけ（評価だけに残す表） |

## 実行

```bash
# テスト
.venv/bin/python src/test_llm_memory_trial.py

# サーバーにつながない空回し（形式とループの確認）
.venv/bin/python src/llm_memory_trial.py --dry-run --conditions memory_day memory_person --groups 5 --N 10 --tag dry

# llama-server を立ててから本番
.venv/bin/python src/llm_memory_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 \
    --conditions memory_day memory_person --tag v2 --extra-json '{"top_k": 64}'

# 人物像を群ごとに 20 人ぶん書かせ、1 人に 1 つ添える
.venv/bin/python src/llm_memory_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 \
    --conditions none memory_person --personas 20 --tag persona --extra-json '{"top_k": 64}'

# 群の時刻別行動者率を 1 人目から見せる
.venv/bin/python src/llm_memory_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 \
    --conditions none memory_person --show-rates-first --tag rates_first --extra-json '{"top_k": 64}'

# 書き直し（作業 D）。出発点は v2 の memory_person
.venv/bin/python src/rewrite_trial.py --start outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_v2 \
    --model-tag gemma4-12b --groups 5 0 --select shrink --tag shrink --extra-json '{"top_k": 64}'

# 候補から選び直す（LLM を呼ばない）。選んだ 100 人は outputs/pool_coverage/{tag}/group{d:02d}_selected.npz
R=outputs/rewrite_trial/rewrite_gemma4-12b_from_llm_gemma4-12b_N100_seed42_v2_memory_person
.venv/bin/python src/pool_coverage.py --groups 5 0 \
    --llm outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42 outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_v2 \
          outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_rates_first \
    --rewrite $R ${R}_shrink ${R}_shrink200 --objective floor --tag gemma_floor

# 種を変えて回した人物像つき memory_person だけを候補にし、何回ぶんで床に届くかの曲線も出す
P=outputs/llm_memory_trial/llm_gemma4-12b_N100_seed4
.venv/bin/python src/pool_coverage.py --groups 5 0 --llm ${P}{2,3,4,5,6,7}_persona \
    --llm-conditions memory_person --sizes 200 300 400 500 --source-counts 1 2 3 4 5 --tag persona_only_floor

# 振り返り（改善案 A2）。1 回目は種 42 の人物像の回を読み、2〜6 回目を種 43〜47 で書く。止まったら --resume を足して回し直す
.venv/bin/python src/reflexion_trial.py --model-tag gemma4-12b --groups 5 0 --N 100 --personas 20 \
    --first-round outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42_persona \
    --seeds 43 44 45 46 47 --extra-json '{"top_k": 64}'

# 採点（LLM の出力フォルダと SA の pool を並べる）
.venv/bin/python src/score_pools.py --llm outputs/llm_memory_trial/llm_gemma4-12b_N100_seed42 \
    --sa ../DomainTransfer_trial/outputs/generated/sa_aggregate/sa_rules_K100000_N100_seed42_pool.npz \
    --groups 5 0 --out outputs/score_pools/scores.csv
```

出力は `outputs/llm_memory_trial/{stem}/` に書かれます。同じ名前のフォルダに出力があると止まるので、試し回しには `--tag` を付けてください。
