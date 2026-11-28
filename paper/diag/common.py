"""진단 실험(E1~E3) 공통 설정과 도우미.

모든 스크립트는 저장소 루트에서 실행한다. 예: python paper/diag/e1_headers.py
큰 중간 산출물은 experiments/paper_cache/ (gitignore 대상)에, 표·그림은 paper/results, paper/figures 에 둔다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments" / "paper_cache"
RESULTS = ROOT / "paper" / "results"
FIGS = ROOT / "paper" / "figures"
for _d in (CACHE, RESULTS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts" / "03_train"))

SR = 16_000
N = 64_000  # 모델 입력 길이 (4초)

EVAL = {
    "T1": "T1_speechfake_ko_test.csv",
    "T2": "T2_koaad_holdout.csv",
    "T3": "T3_mlaad_test.csv",
}
# 기존 체크포인트가 실제로 학습한 분할(수정 전 C_all 포함)
TRAIN = {"C1": "C1/train.csv", "C2": "C2/train.csv", "C3": "C3/train.csv", "C_all": "C_all/train.csv"}

BS = chr(92)


def norm(p: str) -> str:
    """manifest 의 Windows 경로 구분자를 통일."""
    return str(p).replace(BS, "/")


def source_group(dataset: str, label: str, language: str, tts_type: str) -> str:
    """표에 쓰는 출처 묶음 이름."""
    if dataset == "koaad":
        return "AI Hub real (KoAAD)" if label == "real" else f"KoAAD fake: {tts_type}"
    if dataset == "mailabs":
        return "M-AILABS real"
    if dataset == "mlaad":
        return "MLAAD fake (ko)" if language == "ko" else "MLAAD fake (non-ko)"
    if dataset == "speechfake-md":
        return f"SpeechFake fake: {tts_type}"
    if dataset == "speechfake-real":
        return "SpeechFake real (CommonVoice)"
    return f"{dataset} {label}"


def eer_fast(y: np.ndarray, s: np.ndarray) -> float:
    """정렬 기반 EER (0~1). y: 1=real, s: 클수록 real. 부트스트랩용.

    metrics.compute_eer 와 같은 정의다: 점수가 같은 표본은 한 묶음으로 넘기고(문턱값은 묶음 사이에만 둘 수 있다),
    ROC 의 이웃한 두 점을 직선으로 이어 FNR = FPR 인 지점을 찾는다.

    2주차에 고쳤다. 이전 구현은 동점 묶음 안의 표본을 하나씩 넘겼다. 모델 출력이 0 이나 1 로 포화해 동점이
    많고, 표본이 라벨 순서로 놓여 있으면(부트스트랩 표본이 그렇다) EER 이 실제보다 낮게 나왔다.
    """
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    last = np.r_[s[1:] != s[:-1], True]            # 동점 묶음의 마지막 위치
    fnr = np.r_[1.0, 1 - np.cumsum(y)[last] / n_pos]
    fpr = np.r_[0.0, np.cumsum(1 - y)[last] / n_neg]
    d = fnr - fpr                                  # 1 에서 -1 로 내려간다
    i = int(np.argmax(d <= 0))
    if d[i] == 0:
        return float(fnr[i])
    t = d[i - 1] / (d[i - 1] - d[i])
    return float(fnr[i - 1] + t * (fnr[i] - fnr[i - 1]))


def eer(y: np.ndarray, s: np.ndarray) -> float:
    """저장소의 지표 구현(metrics.compute_eer)과 같은 값."""
    from metrics import compute_eer

    return float(compute_eer(y, s))


def bootstrap_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """EER 95% 신뢰구간 (라벨별 층화 부트스트랩)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals[b] = eer_fast(y[idx], s[idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
