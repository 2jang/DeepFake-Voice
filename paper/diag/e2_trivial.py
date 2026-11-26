"""E2. 단순 특징 기준선: 신경망 없이, 내용과 무관한 특징만으로 진짜/가짜가 얼마나 갈리는가.

features.py 가 만든 특징을 읽어 로지스틱 회귀(선형)와 히스토그램 부스팅(비선형)을 학습한다.
  - 학습: 기존 체크포인트와 같은 학습 분할(C1·C2·C3·C_all)의 표본
  - 평가: T1·T2·T3 전체
같은 (학습 분할 × 평가셋) 표를 신경망(LCNN) 결과와 나란히 놓는다.

출력: paper/results/e2_trivial_eer.csv, e2_trivial_summary.md
실행: python paper/diag/e2_trivial.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CACHE, EVAL, RESULTS, ROOT, TRAIN, eer

warnings.filterwarnings("ignore")

idx = pd.read_parquet(CACHE / "features_index.parquet")
z = np.load(CACHE / "features.npz")
S = pd.DataFrame(z["scalars"], columns=[str(c) for c in z["scalar_names"]])
L = z["ltas"]                                   # (n, 257) dB
ok = ~np.isnan(S.dur_s.to_numpy())
y_all = (idx.label == "real").to_numpy().astype(int)
freq = np.linspace(0, 8000, 257)

# 전체 음량을 뺀 스펙트럼 모양 (음량 단서와 분리)
Ln = L - L.mean(axis=1, keepdims=True)
# 1kHz 폭 8개 대역의 상대 에너지(dB)
P = 10 ** (L / 10)
bands = np.stack([10 * np.log10(P[:, (freq >= lo) & (freq < lo + 1000)].sum(1) / P.sum(1) + 1e-14)
                  for lo in range(0, 8000, 1000)], axis=1)
top = freq >= 7000
# 7kHz 위의 모양: 0~7kHz 평균 대비
Ltop = L[:, top] - L[:, ~top].mean(axis=1, keepdims=True)

FEATS = {
    "duration":            S[["dur_s"]].to_numpy(),
    "level":               S[["rms_db", "peak_db", "p95_db"]].to_numpy(),
    "silence/zeros":       S[["lead_sil_s", "trail_sil_s", "sil_ratio", "zero_ratio", "floor_db"]].to_numpy(),
    "zero_ratio only":     S[["zero_ratio"]].to_numpy(),
    "noise floor only":    S[["floor_db"]].to_numpy(),
    "scalars (all 11)":    S.to_numpy(),
    "8 bands (1 kHz)":     bands,
    "LTAS < 4 kHz":        Ln[:, freq < 4000],
    "LTAS >= 7 kHz":       Ltop,
    "LTAS full (257)":     Ln,
    "everything":          np.hstack([S.to_numpy(), Ln]),
}


def fit_eval(X: np.ndarray, kind: str) -> list[dict]:
    rows = []
    for c in TRAIN:
        tr = (idx[c].to_numpy()) & ok
        if kind == "logreg":
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
        else:
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced", random_state=0)
        clf.fit(X[tr], y_all[tr])
        for t in EVAL:
            te = (idx[t].to_numpy()) & ok
            s = clf.decision_function(X[te]) if kind == "logreg" else clf.predict_proba(X[te])[:, 1]
            rows.append({"train": c, "test": t, "eer": 100 * eer(y_all[te], s),
                         "n_train": int(tr.sum()), "n_test": int(te.sum())})
    return rows


rows = []
for name, X in FEATS.items():
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=-200.0)
    for kind in (["logreg"] if name not in ("scalars (all 11)", "LTAS full (257)", "everything") else ["logreg", "hgb"]):
        for r in fit_eval(X, kind):
            rows.append({"features": name, "model": kind, "dim": X.shape[1], **r})
        print(f"done: {name} / {kind}", flush=True)
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e2_trivial_eer.csv", index=False, encoding="utf-8-sig")

# 신경망(LCNN) 기존 결과와 나란히
nn = pd.read_csv(ROOT / "experiments" / "results_v2.csv")
nn = nn[nn.experiment.isin(["lcnn_c1", "lcnn_c2", "lcnn_c3", "lcnn_call"])]
nn_rows = [{"features": "(LCNN, existing)", "model": "cnn", "train": {"lcnn_c1": "C1", "lcnn_c2": "C2", "lcnn_c3": "C3", "lcnn_call": "C_all"}[r.experiment],
            "test": t, "eer": 100 * getattr(r, f"{t}_eer")} for r in nn.itertuples() for t in EVAL]
both = pd.concat([pd.DataFrame(nn_rows), res], ignore_index=True)
both["col"] = both.train + "→" + both.test
order = [f"{c}→{t}" for c in TRAIN for t in EVAL]
piv = both.pivot_table(index=["features", "model"], columns="col", values="eer", sort=False)[order].round(2)
pd.set_option("display.width", 260)
print("\nEER (%) — rows: feature set / classifier, columns: train split → test set")
print(piv.to_string())
(RESULTS / "e2_trivial_summary.md").write_text(
    "# E2 단순 특징 기준선 — EER (%)\n\n열: 학습 분할 → 평가셋. 50%를 넘으면 반대로 맞힌다는 뜻이다.\n\n"
    + piv.to_markdown() + "\n", encoding="utf-8")
