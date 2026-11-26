"""E1-c. 숫자 하나만으로 진짜/가짜가 얼마나 갈리는가 (학습 없음).

특징 하나를 그대로 점수로 써서 EER 을 잰다. 방향은 둘 다 재고(값이 클수록 진짜 / 클수록 가짜)
작은 쪽과 그 방향을 적는다. 학습 분할(표본)과 평가셋 모두에서 잰다. 학습 분할과 평가셋에서 방향이
반대면, 그 단서를 배운 모델은 그 평가셋에서 거꾸로 맞힌다(EER 50% 초과).

출력: paper/results/e1_single_feature_eer.csv, e1_notch_by_split.csv
실행: python paper/diag/e1_single_feature.py   (features.py 를 먼저 실행)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import CACHE, EVAL, RESULTS, TRAIN, eer

idx = pd.read_parquet(CACHE / "features_index.parquet")
z = np.load(CACHE / "features.npz")
S = pd.DataFrame(z["scalars"], columns=[str(c) for c in z["scalar_names"]])
L = z["ltas"]
ok = ~np.isnan(S.dur_s.to_numpy())
y = (idx.label == "real").to_numpy().astype(int)
freq = np.linspace(0, 8000, 257)
P = 10 ** (L / 10)
tot = P.sum(1)


def rel_db(lo: float, hi: float) -> np.ndarray:
    return 10 * np.log10(P[:, (freq >= lo) & (freq < hi)].sum(1) / tot + 1e-14)


def mean_db(lo: float, hi: float) -> np.ndarray:
    return 10 * np.log10(P[:, (freq >= lo) & (freq <= hi)].mean(1) + 1e-20)


feats = {c: S[c].to_numpy() for c in S.columns}
feats["band_7_7.5k_db"] = rel_db(7000, 7500)
feats["band_7.5_8k_db"] = rel_db(7500, 8001)
feats["edge_drop_db"] = mean_db(7750, 8000) - mean_db(6500, 7000)

SPLITS = [*TRAIN, *EVAL]
rows = []
for name, v in feats.items():
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=-200.0)
    row = {"feature": name}
    for t in SPLITS:
        m = idx[t].to_numpy() & ok
        up, down = 100 * eer(y[m], v[m]), 100 * eer(y[m], -v[m])
        row[f"{t}_eer"] = min(up, down)
        row[f"{t}_larger_is"] = "real" if up <= down else "fake"
    rows.append(row)
out = pd.DataFrame(rows).round(2)
out.to_csv(RESULTS / "e1_single_feature_eer.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 260)
print("single-feature EER (%) inside each split, no training; r/f = which class has the larger values")
show = pd.DataFrame({"feature": out.feature})
for t in SPLITS:
    show[t] = out[f"{t}_eer"].map("{:.1f}".format) + out[f"{t}_larger_is"].map({"real": " r", "fake": " f"})
print(show.to_string(index=False))

# 대역 끝이 깊게 비어 있는 파일(낙차 -20 dB 미만)의 비율: 분할 × 라벨
edge = feats["edge_drop_db"]
rows = []
for t in SPLITS:
    m = idx[t].to_numpy() & ok
    r, f = m & (y == 1), m & (y == 0)
    rows.append({"split": t, "n_real": int(r.sum()), "n_fake": int(f.sum()),
                 "notch_share_real": 100 * float((edge[r] < -20).mean()),
                 "notch_share_fake": 100 * float((edge[f] < -20).mean()),
                 "edge_drop_real_db": float(np.median(edge[r])), "edge_drop_fake_db": float(np.median(edge[f]))})
notch = pd.DataFrame(rows).round(1)
notch.to_csv(RESULTS / "e1_notch_by_split.csv", index=False, encoding="utf-8-sig")
print()
print("share of files with a deep band-edge notch (edge drop < -20 dB), by split and label")
print(notch.to_string(index=False))
