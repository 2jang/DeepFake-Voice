"""E2 보조. (1) 단순 특징 EER 표와 신경망 EER 표의 닮은 정도, (2) 합성기별 EER.

출력: paper/results/e2_by_system.csv
실행: python paper/diag/e2_breakdown.py   (e2_trivial.py 를 먼저 실행)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

from common import CACHE, EVAL, RESULTS, ROOT, TRAIN, eer

warnings.filterwarnings("ignore")

# (1) 12칸(학습 4 × 평가 3) 패턴 비교
res = pd.read_csv(RESULTS / "e2_trivial_eer.csv")
nn = pd.read_csv(ROOT / "experiments" / "results_v2.csv").set_index("experiment")
cnn = {(c, t): 100 * nn.loc[e, f"{t}_eer"] for c, e in
       {"C1": "lcnn_c1", "C2": "lcnn_c2", "C3": "lcnn_c3", "C_all": "lcnn_call"}.items() for t in EVAL}
keys = [(c, t) for c in TRAIN for t in EVAL]
print("similarity to the LCNN matrix over 12 (train, test) cells")
for (f, m), d in res.groupby(["features", "model"], sort=False):
    v = d.set_index(["train", "test"]).eer
    a, b = np.array([cnn[k] for k in keys]), np.array([v[k] for k in keys])
    same_side = int(((a > 50) == (b > 50)).sum())
    print(f"  {f:18s} {m:6s} pearson {pearsonr(a, b)[0]:5.2f}  spearman {spearmanr(a, b)[0]:5.2f}  same side of 50%: {same_side}/12")

# (2) 합성기별: 그 합성기의 가짜 vs 평가셋의 진짜 전체
idx = pd.read_parquet(CACHE / "features_index.parquet")
z = np.load(CACHE / "features.npz")
S, L = z["scalars"], z["ltas"]
X = np.nan_to_num(np.hstack([S, L - L.mean(axis=1, keepdims=True)]), nan=0.0, posinf=0.0, neginf=-200.0)
y = (idx.label == "real").to_numpy().astype(int)
ok = ~np.isnan(S[:, 0])
rows = []
for c in ("C3", "C_all"):
    tr = idx[c].to_numpy() & ok
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
    for t in ("T1", "T2"):
        te = idx[t].to_numpy() & ok
        s = clf.predict_proba(X[te])[:, 1]
        yt, tts = y[te], idx.tts_type.to_numpy()[te]
        rows.append({"train": c, "test": t, "system": "(all)", "n_fake": int((yt == 0).sum()), "eer": 100 * eer(yt, s)})
        for sysname in sorted(set(tts[yt == 0])):
            m = (yt == 1) | (tts == sysname)
            rows.append({"train": c, "test": t, "system": sysname, "n_fake": int((tts == sysname).sum()), "eer": 100 * eer(yt[m], s[m])})
out = pd.DataFrame(rows).round(2)
out.to_csv(RESULTS / "e2_by_system.csv", index=False, encoding="utf-8-sig")
print("\ntrivial features (all scalars + LTAS, boosting): EER (%) by TTS system")
print(out.to_string(index=False))
