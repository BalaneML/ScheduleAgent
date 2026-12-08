"""
run_seeds.py
============
llm_memory_trial.py を種ごとに別のプロセスで回し、llama-server のスロット数（-np）まで同時に流すランナー

M5 で実験ごとに手書きしていた ~/llm_models/run_*.sh の役目を、ここにまとめる。

- 終わった種（done.txt がある）は飛ばす。done.txt の無いフォルダは途中で止まったものとして消し、回し直す
- 回したコードの記録（code_version.txt・code.patch）を開始時に 1 度だけ作り、終わった種のフォルダに写す
- 標準出力は種ごとのログに書き、終わったらフォルダの run.log に写す

同時に回す数は次のように決める。群の中は 1 人ずつ順に書くので、同時の問い合わせの数は「種の数 × 群の数」になる。

    群を同時に回す数   parallel_groups = min(群の数, slots)            （子に --parallel-groups で渡す）
    種を同時に回す数   parallel_seeds  = max(1, slots // parallel_groups)
    同時の問い合わせ   parallel_seeds × parallel_groups ≤ slots       （待ちでタイムアウトに当たらない）

1 つの種が失敗したら、まだ始まっていない種は回さず、回っている種が終わるのを待って終了コード 1 で終わる。
opro_trial・reflexion_trial は回の間が依存するので、このランナーでは回さない。

    # M5（llama-server は -np 4）。群 10・26 × 種 42〜47 を、2 種 × 2 群ずつ同時に回す
    nohup caffeinate -i -s .venv/bin/python src/run_seeds.py --seeds 42 43 44 45 46 47 --slots 4 -- \\
        --model-tag gemma4-12b --groups 10 26 --conditions memory_person --N 100 --personas 20 \\
        --prompt-style xml --extra-json '{"top_k": 64}' --tag persona_xml > run_persona_xml.log 2>&1 &
    # サーバーなしの空回し
    .venv/bin/python src/run_seeds.py --seeds 42 43 --slots 4 -- --dry-run --groups 5 0 \\
        --conditions memory_person --N 12 --personas 3 --tag par_smoke

-- の後ろは llm_memory_trial.py の引数をそのまま書く。--seed と --parallel-groups はこのランナーが付けるので書かない。
引数の中の {seed} は種の番号に置き換える（例 --personas-from outputs/llm_memory_trial/llm_gemma4-12b_N100_seed{seed}_persona_xml_react）。

出力

    {out_root}/{stem}/                 llm_memory_trial.py の出力に、code_version.txt・code.patch・run.log・done.txt を足す
    {out_root}/run_logs/{stem}.log     回している間の種ごとのログ（終わったら {stem}/run.log に写す）
    {out_root}/run_logs/{tag}_code/    開始時に作ったコードの記録（HEAD・git status・src/*.py の md5、git diff HEAD）

```mermaid
flowchart LR
    A["main(argv)<br/>runner_argv -- trial_argv"] --> P["plan_parallel(n_groups, slots)<br/>parallel_seeds, parallel_groups"]
    A --> C["write_code_record(record_dir)<br/>code_version.txt・code.patch"]
    P --> R["run_seeds(seeds, slots, trial_argv)"]
    C --> R
    R --> POOL["ThreadPoolExecutor(max_workers=parallel_seeds)"]
    POOL --> S["run_one_seed(seed, ...)<br/>done.txt があれば飛ばす・途中のフォルダは消す"]
    S --> SA["seed_argv(trial_argv, seed)<br/>{seed} を種の番号に置き換える"]
    SA --> T["subprocess: llm_memory_trial.py argv --seed seed --parallel-groups parallel_groups"]
    T --> D["finish_seed(out_dir, log_path, record_dir)<br/>run.log・コードの記録を写し、done.txt"]
```
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_memory_trial as trial  # noqa: E402
import stula_targets as tg  # noqa: E402

TRIAL_SCRIPT = HERE / "llm_memory_trial.py"
RESERVED_ARGS = ("--seed", "--parallel-groups")   # ランナーが付ける引数。trial_argv には書かせない
SEED_PLACEHOLDER = "{seed}"   # trial_argv の中で種の番号に置き換える文字列


def plan_parallel(n_groups: int, slots: int) -> tuple[int, int]:
    """同時に回す種の数と群の数を決める

    Args:
        n_groups: 1 つの種で回す群の数（--groups の個数）
        slots: llama-server のスロット数（-np）

    Returns:
        (parallel_seeds, parallel_groups)。積は slots 以下（群の数が slots より多くても、同時の問い合わせは slots まで）
    """
    if n_groups < 1 or slots < 1:
        raise ValueError(f"群の数 {n_groups}・スロット数 {slots} は 1 以上")
    parallel_groups = min(n_groups, slots)
    return max(1, slots // parallel_groups), parallel_groups


def seed_argv(trial_argv: list[str], seed: int) -> list[str]:
    """trial_argv の中の {seed} を種の番号に置き換える

    種ごとに相手の回のフォルダを --personas-from に渡すために使う。

    Args:
        trial_argv: llm_memory_trial.py の引数（--seed と --parallel-groups を除く）
        seed: 種

    Returns:
        置き換えた引数の並び（{seed} を含まない引数はそのまま）
    """
    return [a.replace(SEED_PLACEHOLDER, str(seed)) for a in trial_argv]


def now_text() -> str:
    """ログに書く時刻（例 12/02 18:10）"""
    return time.strftime("%m/%d %H:%M")


def git_output(args: list[str]) -> str:
    """リポジトリの根で git を呼び、標準出力を返す。git が使えなければその旨の 1 行を返す"""
    try:
        result = subprocess.run(["git", *args], cwd=tg.REPO_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        return f"# git {' '.join(args)} が使えない（{e}）\n"
    return result.stdout


def write_code_record(record_dir: Path) -> None:
    """回したコードの記録を書く（M5 の run_*.sh と同じ中身）

    code_version.txt には HEAD・git status --short・src/*.py の md5 を、code.patch には git diff HEAD を書く。
    未追跡のファイル（git diff に出ない）も md5 で区別できる。

    Args:
        record_dir: 記録を書くフォルダ（無ければ作る）
    """
    record_dir.mkdir(parents=True, exist_ok=True)
    lines = [git_output(["rev-parse", "HEAD"]).rstrip("\n"), git_output(["status", "--short"]).rstrip("\n"), "# md5"]
    for path in sorted(HERE.glob("*.py")):
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        lines.append(f"MD5 ({path.relative_to(tg.REPO_ROOT)}) = {digest}")
    (record_dir / "code_version.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (record_dir / "code.patch").write_text(git_output(["diff", "HEAD"]), encoding="utf-8")


def finish_seed(out_dir: Path, log_path: Path, record_dir: Path) -> None:
    """終わった種のフォルダに、ログとコードの記録を写し、最後に done.txt を置く（done.txt が終わりの印）"""
    shutil.copy(log_path, out_dir / "run.log")
    for name in ("code_version.txt", "code.patch"):
        shutil.copy(record_dir / name, out_dir / name)
    (out_dir / "done.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")


def run_one_seed(seed: int, trial_argv: list[str], parallel_groups: int, record_dir: Path,
                 stop: threading.Event) -> bool:
    """1 つの種を llm_memory_trial.py の子プロセスで回す

    Args:
        seed: 種
        trial_argv: llm_memory_trial.py の引数（--seed と --parallel-groups を除く。{seed} は種の番号に置き換える）
        parallel_groups: 子に渡す --parallel-groups
        record_dir: write_code_record で書いたフォルダ
        stop: ほかの種が失敗したら立つ印。立っていれば始めない

    Returns:
        成功（飛ばした場合を含む）なら True
    """
    argv = [*seed_argv(trial_argv, seed), "--seed", str(seed), "--parallel-groups", str(parallel_groups)]
    args = trial.parse_args(argv)
    stem = trial.run_stem(args.model_tag, args.N, seed, args.tag)
    out_dir = Path(args.out_root) / stem
    if (out_dir / "done.txt").exists():
        print(f"[run] 種 {seed} は終わっている。飛ばす（{stem}）", flush=True)
        return True
    if stop.is_set():
        print(f"[run] 種 {seed} はほかの種が失敗したので始めない", flush=True)
        return False
    if out_dir.exists():
        print(f"[run] 種 {seed} の途中のフォルダを消す（{out_dir}）", flush=True)
        shutil.rmtree(out_dir)
    log_path = Path(args.out_root) / "run_logs" / f"{stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] 種 {seed} 開始 {now_text()}（群 {args.groups} を {parallel_groups} 本ずつ）", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        status = subprocess.run([sys.executable, str(TRIAL_SCRIPT), *argv], stdout=log, stderr=subprocess.STDOUT,
                                cwd=tg.REPO_ROOT).returncode
    if status != 0:
        stop.set()
        tail = log_path.read_text(encoding="utf-8").splitlines()[-5:]
        print(f"[run] 種 {seed} で止まった status={status} {now_text()}\n" + "\n".join(tail), flush=True)
        return False
    finish_seed(out_dir, log_path, record_dir)
    print(f"[run] 種 {seed} 終わり {now_text()}", flush=True)
    return True


def run_seeds(seeds: list[int], slots: int, trial_argv: list[str]) -> bool:
    """種を parallel_seeds 本ずつ同時に回す

    Args:
        seeds: 回す種の並び（この順に始める）
        slots: llama-server のスロット数（-np）
        trial_argv: llm_memory_trial.py の引数（--seed と --parallel-groups を除く）

    Returns:
        すべての種が成功（または終わっていて飛ばした）なら True
    """
    reserved = [a for a in trial_argv if a.split("=")[0] in RESERVED_ARGS]
    if reserved:
        raise ValueError(f"{reserved} はランナーが付けるので、-- の後ろに書かない")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds に同じ種が 2 回ある: {seeds}")
    first = trial.parse_args([*seed_argv(trial_argv, seeds[0]), "--seed", str(seeds[0])])   # 引数の誤りを最初に見つける
    parallel_seeds, parallel_groups = plan_parallel(len(first.groups), slots)
    record_dir = Path(first.out_root) / "run_logs" / f"{first.tag or 'untagged'}_code"
    write_code_record(record_dir)
    print(f"[run] start {now_text()} 種 {seeds}、同時に 種 {parallel_seeds} × 群 {parallel_groups}（slots {slots}）",
          flush=True)
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=parallel_seeds) as pool:
        results = list(pool.map(lambda s: run_one_seed(s, trial_argv, parallel_groups, record_dir, stop), seeds))
    ok = all(results)
    print(f"[run] end {'ok' if ok else '失敗あり'} {now_text()}", flush=True)
    return ok


def main(argv: list[str] | None = None) -> None:
    """CLI。-- の前がランナーの引数、後ろが llm_memory_trial.py の引数"""
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("-- の後ろに llm_memory_trial.py の引数を書く（例: --seeds 42 43 --slots 4 -- --dry-run）")
    split = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="回す種")
    ap.add_argument("--slots", type=int, required=True, help="llama-server のスロット数（-np）。同時の問い合わせの上限")
    args = ap.parse_args(argv[:split])
    if not run_seeds(args.seeds, args.slots, argv[split + 1:]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
