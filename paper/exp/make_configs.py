"""E5 학습 설정을 만든다: 모델 × 학습 조합 × 입력 규격 조건 × 시드.

조건
  raw    그대로 (기존 방식)
  harm   규격 통일: 대역 통과 60 Hz ~ 6.5 kHz, 음량 −23 dBFS, 백색 잡음 −60 dBFS. 학습·검증·평가 모두
  aug      무작위 규격 증강: 학습만. 평가는 그대로. 축마다 확률로 건다(일부 표본은 그대로 남는다)
  aug_all  같은 증강에서 대역 모양·음량·소음 바닥을 모든 학습 표본에 건다(확률 1)
  (값은 scripts/03_train/audio_conditions.py 의 기본값. 여기서 바꾸면 설정 파일에 그대로 적힌다)

이름: {모델}_{조합}_{조건}_s{시드}   예: lcnn_KS_harm_s0
출력: paper/exp/configs/*.yaml. 학습 결과는 experiments/e5/ 아래(gitignore 대상)에 쌓인다.

학습량: 기본은 10에포크 고정이다(patience 를 에포크 수와 같게 둬서 조기 종료가 걸리지 않는다).
  시험 학습에서 검증 EER 이 1에포크부터 1% 아래에서 오르내려 조기 종료가 사실상 무작위로 걸렸다.
  조건 사이의 학습량을 같게 두려고 고정했다. 가중치는 검증 EER 이 가장 낮은 에포크의 것을 쓴다.

실행 예
  python paper/exp/make_configs.py                                   # LCNN, 조합 4개, 조건 4개, 시드 0
  python paper/exp/make_configs.py --combos MKS MK MS                # 3주차 로컬 묶음(KS 는 시험 학습으로 끝남)
  python paper/exp/make_configs.py --models lcnn --combos KS --seeds 0 --tag pilot
  python paper/exp/make_configs.py --models lcnn specrnet rawnet2 aasist --seeds 0 1 2 --compile --num-workers 16   # 임대 서버용

데이터 로더 워커 수(--num-workers)는 기본이 4 다(로컬). 규격 통일과 증강은 워커(CPU)에서 돌기 때문에
임대 서버에서는 CPU 코어 수에 맞춰 올린다. 값은 설정 파일의 data.num_workers 에 적히고 결과 JSON 에도 남는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parent / "configs"
BATCH = {"lcnn": 64, "specrnet": 64, "rawnet2": 64, "aasist": 16}
CONDITIONS = {
    "raw": {},
    "harm": {"condition": {"name": "harmonize", "highpass_hz": 60, "lowpass_hz": 6500,
                           "rms_dbfs": -23.0, "dither_dbfs": -60.0}},
    "aug": {"format_aug": {}},  # 빈 dict: audio_conditions.FORMAT_AUG_DEFAULTS 를 쓴다
    "aug_all": {"format_aug": {"band": {"prob": 1.0}, "level": {"prob": 1.0}, "floor": {"prob": 1.0}}},
}


def make(model: str, combo: str, cond: str, seed: int, epochs: int, patience: int, tag: str,
         full: bool, compile_: bool, num_workers: int = 4) -> dict:
    name = f"{model}_{combo}_{cond}_s{seed}" + (f"_{tag}" if tag else "")
    cfg = {
        "experiment": name,
        "data_combo": combo + ("_full" if full else ""),
        "model": {"name": model},
        "data": {
            "train_manifest": f"manifests/v3/{combo}/{'train_full' if full else 'train'}.csv",
            "dev_manifest": f"manifests/v3/{combo}/dev.csv",
            "eval_manifests": {"T1": "manifests/v3/T1_S.csv", "T2": "manifests/v3/T2_K.csv",
                               "T3": "manifests/v3/T3_M.csv"},
            "num_samples": 64000,
            "num_workers": num_workers,
        },
        "training": {"optimizer": "adam", "lr": 0.0001, "batch_size": BATCH[model], "epochs": epochs,
                     "early_stopping_patience": patience, "weight_decay": 0.0001, "class_weights": [1.0, 1.0]},
        "seed": seed,
        "output_root": "experiments/e5",
        "compile": compile_,
    }
    cfg.update(CONDITIONS[cond])
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lcnn"])
    ap.add_argument("--combos", nargs="+", default=["MKS", "MK", "MS", "KS"])
    ap.add_argument("--conds", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--tag", default="", help="이름 끝에 붙일 표시(예: pilot)")
    ap.add_argument("--full", action="store_true", help="축소판 대신 train_full.csv 로 학습")
    ap.add_argument("--compile", action="store_true", help="torch.compile 을 켠다(Linux 임대 서버용)")
    ap.add_argument("--num-workers", type=int, default=4,
                    help="데이터 로더 워커 수. 기본 4(로컬). 임대 서버에서는 CPU 코어 수에 맞춘다. 0 이면 워커 없이 읽는다")
    args = ap.parse_args()
    if args.num_workers < 0:
        ap.error("--num-workers 는 0 이상이어야 한다")

    OUT.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        for combo in args.combos:
            for cond in args.conds:
                for seed in args.seeds:
                    cfg = make(model, combo, cond, seed, args.epochs, args.patience, args.tag, args.full, args.compile,
                               args.num_workers)
                    path = OUT / f"{cfg['experiment']}.yaml"
                    with open(path, "w", encoding="utf-8") as f:
                        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
                    print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main()
