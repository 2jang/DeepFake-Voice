"""E1-b. 처리된 음성의 출처별 신호 통계와 평균 스펙트럼 그림.

features.py 결과를 출처 묶음별로 요약한다(중앙값). 대상은 평가셋 전체 + 학습 분할 표본이다.
출력: paper/results/e1_signal_stats.csv, paper/figures/e1_ltas_by_source.png

실행: python paper/diag/e1_summarize.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CACHE, FIGS, RESULTS

idx = pd.read_parquet(CACHE / "features_index.parquet")
z = np.load(CACHE / "features.npz")
S = pd.DataFrame(z["scalars"], columns=[str(c) for c in z["scalar_names"]])
L = z["ltas"]
ok = ~np.isnan(S.dur_s.to_numpy())
freq = np.linspace(0, 8000, 257)
P = 10 ** (L / 10)
tot = P.sum(1)


def rel_db(lo: float, hi: float) -> np.ndarray:
    return 10 * np.log10(P[:, (freq >= lo) & (freq < hi)].sum(1) / tot + 1e-14)


S["band_7_7.5k_db"] = rel_db(7000, 7500)
S["band_7.5_8k_db"] = rel_db(7500, 8001)
S["has_digital_silence"] = (S.floor_db < -150).astype(float)   # 5% 프레임이 사실상 0
S["group"], S["label"] = idx.group.values, idx.label.values
S = S[ok]

g = S.groupby("group")
out = pd.DataFrame({
    "label": g.label.first(),
    "files": g.size(),
    "dur_s": g.dur_s.median(),
    "rms_db": g.rms_db.median(),
    "peak_db": g.peak_db.median(),
    "lead_sil_s": g.lead_sil_s.median(),
    "trail_sil_s": g.trail_sil_s.median(),
    "zero_ratio": g.zero_ratio.median(),
    "digital_silence_share": g.has_digital_silence.mean(),
    "floor_db": g.floor_db.median(),
    "band_7_7.5k_db": g["band_7_7.5k_db"].median(),
    "band_7.5_8k_db": g["band_7.5_8k_db"].median(),
}).sort_values(["label", "group"]).round(3)
out.to_csv(RESULTS / "e1_signal_stats.csv", encoding="utf-8-sig")
pd.set_option("display.width", 260)
print(out.to_string())

# 평균 스펙트럼(전체 음량으로 정규화) — 전체 대역과 6~8kHz 확대
Ln = L[ok] - 10 * np.log10(tot[ok] + 1e-14)[:, None]
groups = out.index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
cmap_real, cmap_fake = plt.cm.Blues, plt.cm.Reds
reals = [x for x in groups if out.loc[x, "label"] == "real"]
fakes = [x for x in groups if out.loc[x, "label"] == "fake"]
for ax, lim in zip(axes, [(0, 8000), (6000, 8000)]):
    for k, name in enumerate(reals):
        m = (S.group == name).to_numpy()
        ax.plot(freq, Ln[m].mean(0), color=cmap_real(0.45 + 0.5 * k / max(1, len(reals) - 1)), lw=2, label=name)
    for k, name in enumerate(fakes):
        m = (S.group == name).to_numpy()
        ax.plot(freq, Ln[m].mean(0), color=cmap_fake(0.3 + 0.65 * k / max(1, len(fakes) - 1)), lw=1.2, ls="--", label=name)
    ax.set_xlim(*lim)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean LTAS (dB re. total power)")
    ax.grid(alpha=0.3)
axes[0].set_title("Long-term average spectrum by source (16 kHz processed audio)")
axes[1].set_title("Zoom: 6-8 kHz")
axes[1].set_ylim(-95, -40)
axes[1].legend(fontsize=7, ncol=1, loc="lower left")
fig.tight_layout()
fig.savefig(FIGS / "e1_ltas_by_source.png", dpi=160)
print("saved", FIGS / "e1_ltas_by_source.png")
