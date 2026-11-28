"""이어 돌리기 시험. 작은 설정으로 학습을 2에포크 도중에 강제로 끊고, 큐가 부르는 것과 같은 명령으로 다시 돌린다.

  A  끊고 이어 돌린 실험   (resume_test_a)
  B  한 번에 돌린 실험     (resume_test_b)   같은 설정, 같은 시드

보는 것
  - 다시 돌렸을 때 2에포크부터 이어지는가, 끝까지 가서 결과 파일을 쓰는가
  - 결과 파일의 에포크 수와 학습 시간이 이어 돌린 뒤의 몫만 세는가
  - 한 번에 돌린 실험과 수치가 같은가. 난수 상태를 저장하지 않으므로 끊긴 뒤의 에포크는 다를 수 있다

출력은 모두 experiments/paper_cache/resume_test/ (gitignore 대상) 아래에 쓴다. 실행할 때마다 그 폴더를 지우고 다시 만든다.
GPU 를 쓴다(로컬에서 약 9분). 다른 GPU 작업이 없을 때 돌린다. 프로세스를 끝내는 데 taskkill 을 쓰므로 Windows 용이다.

실행: python paper/exp/resume_test.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
REL = "experiments/paper_cache/resume_test"
WORK = ROOT / REL
BASE_CONFIG = ROOT / "paper" / "exp" / "configs" / "lcnn_KS_raw_s0_pilot.yaml"
EPOCHS = 3
KILL_AFTER = 10  # 1에포크가 끝난 뒤 이만큼(초) 지나서 끊는다


def sample(src: str, n_per_class: int, seed: int) -> pd.DataFrame:
    d = pd.read_csv(ROOT / src)
    parts = [d[d.label == lab].sample(n=min(n_per_class, int((d.label == lab).sum())), random_state=seed) for lab in ("real", "fake")]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def make_config(name: str) -> Path:
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg["experiment"] = name
    cfg["data"]["train_manifest"] = f"{REL}/train.csv"
    cfg["data"]["dev_manifest"] = f"{REL}/dev.csv"
    cfg["data"]["eval_manifests"] = {"T1": f"{REL}/T1.csv"}
    cfg["training"]["epochs"] = EPOCHS
    cfg["training"]["early_stopping_patience"] = EPOCHS
    cfg["output_root"] = f"{REL}/out"
    path = WORK / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def command(cfg_path: Path) -> list[str]:
    # run_queue.py 가 부르는 것과 같다
    return [sys.executable, str(ROOT / "scripts" / "03_train" / "train.py"), "--config", str(cfg_path), "--tb-port", "0", "--resume"]


def epochs_logged(name: str) -> list[dict]:
    p = WORK / "out" / "logs" / f"{name}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []


def last_progress(log: Path) -> str:
    text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][-160:] if lines else ""


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    sample("manifests/v3/KS/train.csv", 3200, 0).to_csv(WORK / "train.csv", index=False)
    sample("manifests/v3/KS/dev.csv", 320, 0).to_csv(WORK / "dev.csv", index=False)
    sample("manifests/v3/T1_S.csv", 150, 0).to_csv(WORK / "T1.csv", index=False)
    ck = WORK / "out" / "checkpoints"
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)

    # ── A: 끊는다 ──
    name = "resume_test_a"
    cmd = command(make_config(name))
    resume_pt = ck / f"{name}_resume.pt"
    t0 = time.time()
    with open(WORK / "a_run1.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while not resume_pt.exists():
            if p.poll() is not None:
                print("A 첫 실행이 1에포크 전에 끝났다. 코드:", p.returncode)
                return 1
            time.sleep(0.5)
        t_ep1 = time.time() - t0
        time.sleep(KILL_AFTER)
        still_running = p.poll() is None
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        p.wait()
    print(f"A 첫 실행: 1에포크까지 {t_ep1:.0f}초, 그 뒤 {KILL_AFTER}초에 강제 종료(종료 코드 {p.returncode})", flush=True)
    print("  끊긴 자리:", last_progress(WORK / "a_run1.log"), flush=True)
    check(still_running, "끊을 때 학습이 돌고 있었다")
    check([e["epoch"] for e in epochs_logged(name)] == [1], f"끊긴 뒤 기록된 에포크: {[e['epoch'] for e in epochs_logged(name)]}")
    check(resume_pt.exists(), "이어 돌리기용 파일이 남아 있다")
    check(not (WORK / "out" / "results" / f"{name}.json").exists(), "결과 파일은 아직 없다")

    # ── A: 같은 명령으로 다시 ──
    t0 = time.time()
    with open(WORK / "a_run2.log", "w", encoding="utf-8") as log:
        code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    text2 = (WORK / "a_run2.log").read_text(encoding="utf-8", errors="replace")
    print(f"A 둘째 실행: 종료 코드 {code}, {time.time() - t0:.0f}초", flush=True)
    check(code == 0, "둘째 실행이 정상 종료")
    check("Resumed from epoch 1" in text2, "'Resumed from epoch 1' 이 찍혔다")
    a = epochs_logged(name)
    check([e["epoch"] for e in a] == list(range(1, EPOCHS + 1)), f"기록된 에포크: {[e['epoch'] for e in a]}")
    res_path = WORK / "out" / "results" / f"{name}.json"
    check(res_path.exists(), "결과 파일을 썼다")
    if res_path.exists():
        r = json.loads(res_path.read_text(encoding="utf-8"))
        print(f"  결과 파일: epochs_run {r['epochs_run']}, best_epoch {r['best_epoch']}, train_seconds {r['train_seconds']}, "
              f"T1 EER {r['eval']['T1']['eer'] * 100:.2f}%", flush=True)
        check(r["epochs_run"] == EPOCHS - 1, f"결과 파일의 에포크 수는 이어 돌린 뒤의 몫만 센다({r['epochs_run']})")
    check(not resume_pt.exists(), "끝난 뒤 이어 돌리기용 파일이 지워졌다")
    check(all((ck / f"{name}_ep{i:03d}.pt").exists() for i in range(1, EPOCHS + 1)) and (ck / f"{name}_best.pt").exists(),
          "에포크별 가중치와 best 가 있다")

    # ── B: 한 번에 ──
    name_b = "resume_test_b"
    t0 = time.time()
    with open(WORK / "b_run.log", "w", encoding="utf-8") as log:
        code = subprocess.run(command(make_config(name_b)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"B (한 번에): 종료 코드 {code}, {time.time() - t0:.0f}초", flush=True)
    check(code == 0, "B 가 정상 종료")
    b = epochs_logged(name_b)
    print("  에포크  A(끊고 이음): 학습 손실 / 검증 EER%      B(한 번에): 학습 손실 / 검증 EER%")
    for ea, eb in zip(a, b):
        same = abs(ea["train_loss"] - eb["train_loss"]) < 1e-12 and abs(ea["eer"] - eb["eer"]) < 1e-12
        print(f"    {ea['epoch']}      {ea['train_loss']:.6f} / {ea['eer'] * 100:6.3f}            {eb['train_loss']:.6f} / {eb['eer'] * 100:6.3f}   {'같다' if same else '다르다'}")
    print("전체:", "통과" if ok else "실패")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
