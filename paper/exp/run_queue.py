"""E5 학습을 차례로 돌린다. 밤에 걸어 두는 용도다.

  - paper/exp/configs/ 에서 이름이 패턴에 맞는 설정을 준 순서대로 돌린다.
  - 이미 끝난 실험(experiments/e5/results/{이름}.json 이 있는 것)은 건너뛴다.
  - 중간에 끊긴 실험은 이어서 돌린다(train.py --resume).
  - 실험마다 출력은 experiments/e5/run_logs/{이름}.log 에, 진행 상황은 queue_status.log 에 남긴다.
  - --eval 을 주면 끝난 뒤 표준 점검(eval_e5.py)을 돌린다.
  - --eval-workers 로 표준 점검의 데이터 로더 워커 수를 넘긴다. 주지 않으면 eval_e5.py 의 기본값(6)이다.
    학습의 워커 수는 설정 파일에 있다(make_configs.py --num-workers).

실행 예
  python paper/exp/run_queue.py "lcnn_KS_*_s0_pilot" --eval --out-tag pilot
  python paper/exp/run_queue.py "lcnn_MKS_*_s0" "lcnn_KS_*_s0" --eval
  python paper/exp/run_queue.py "*_s1" "*_s2" --eval --eval-workers 16      # 임대 서버용
"""
from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "paper" / "exp" / "configs"
E5 = ROOT / "experiments" / "e5"
LOGS = E5 / "run_logs"


def note(msg: str) -> None:
    line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOGS / "queue_status.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+", help="설정 이름 패턴(확장자 제외). 예: lcnn_KS_*_s0")
    ap.add_argument("--eval", action="store_true", help="끝난 뒤 eval_e5.py 를 돌린다")
    ap.add_argument("--out-tag", default="", help="eval_e5.py 출력 파일에 붙일 표시")
    ap.add_argument("--eval-workers", type=int, default=None,
                    help="표준 점검(eval_e5.py)의 데이터 로더 워커 수. 주지 않으면 eval_e5.py 의 기본값을 쓴다")
    args = ap.parse_args()
    if args.eval_workers is not None:
        if not args.eval:
            ap.error("--eval-workers 는 --eval 과 함께 쓴다")
        if args.eval_workers < 0:
            ap.error("--eval-workers 는 0 이상이어야 한다")
    LOGS.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    available = sorted(p.stem for p in CONFIGS.glob("*.yaml"))
    for pat in args.patterns:
        names += [n for n in available if fnmatch.fnmatch(n, pat) and n not in names]
    if not names:
        print(f"맞는 설정이 없다: {args.patterns}")
        return 1
    note(f"queue: {len(names)} experiments: {' '.join(names)}")

    done: list[str] = []
    for name in names:
        if (E5 / "results" / f"{name}.json").exists():
            note(f"skip (finished): {name}")
            done.append(name)
            continue
        t0 = time.time()
        with open(LOGS / f"{name}.log", "a", encoding="utf-8") as log:
            code = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "03_train" / "train.py"), "--config",
                 str(CONFIGS / f"{name}.yaml"), "--tb-port", "0", "--resume"],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        note(f"{'ok' if code == 0 else f'FAILED({code})'}: {name} ({(time.time() - t0) / 60:.1f} min)")
        if code == 0:
            done.append(name)

    if args.eval and done:
        t0 = time.time()
        cmd = [sys.executable, str(ROOT / "paper" / "exp" / "eval_e5.py"), "--exp", *done]
        if args.out_tag:
            cmd += ["--out-tag", args.out_tag]
        if args.eval_workers is not None:
            cmd += ["--workers", str(args.eval_workers)]
        with open(LOGS / f"eval_{args.out_tag or 'e5'}.log", "a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        note(f"{'ok' if code == 0 else f'FAILED({code})'}: eval_e5 on {len(done)} experiments ({(time.time() - t0) / 60:.1f} min)")
    note("queue finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
