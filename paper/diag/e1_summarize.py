"""E1-b. 처리된 음성의 출처별 신호 통계와 평균 스펙트럼 그림.

features.py 결과를 출처 묶음별로 요약한다(중앙값). 대상은 평가셋 전체 + 학습 분할 표본이다.
출력: paper/results/e1_signal_stats.csv, paper/figures/e1_ltas_by_source.png

실행: python paper/diag/e1_summarize.py   (e1_headers.py, features.py 를 먼저 실행)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle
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


def mean_db(lo: float, hi: float) -> np.ndarray:
    return 10 * np.log10(P[:, (freq >= lo) & (freq <= hi)].mean(1) + 1e-20)


S["band_7_7.5k_db"] = rel_db(7000, 7500)
S["band_7.5_8k_db"] = rel_db(7500, 8001)
# 대역 끝 낙차: 7.75~8kHz 의 평균 수준이 6.5~7kHz 보다 몇 dB 낮은가. 16kHz 로 내린 파일은 리샘플러의
# 차단 대역 때문에 크게 떨어지고(-20 dB 이하), 원래 16kHz 인 파일은 거의 떨어지지 않는다.
S["edge_drop_db"] = mean_db(7750, 8000) - mean_db(6500, 7000)
S["deep_notch"] = (S.edge_drop_db < -20).astype(float)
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
    "edge_drop_db": g.edge_drop_db.median(),
    "deep_notch_share": g.deep_notch.mean(),
}).sort_values(["label", "group"]).round(3)
out.to_csv(RESULTS / "e1_signal_stats.csv", encoding="utf-8-sig")
pd.set_option("display.width", 260)
print(out.to_string())

# 평균 스펙트럼: 평가셋을 이루는 짝(진짜 출처 vs 가짜 출처)마다 한 칸
#   위: 전체 대역(전체 음량 기준). 아래: 6.5~8kHz 확대(각 곡선의 6.5~7kHz 평균을 0 dB 로 맞춤).
figstyle.apply()
REAL, FAKE = figstyle.CAT[0], figstyle.CAT[1]
Ln = L[ok] - 10 * np.log10(tot[ok] + 1e-14)[:, None]
grp = S.group.to_numpy()
PAIRS = [
    ("SpeechFake (T1): CommonVoice vs 5 synthesis systems", "SpeechFake real (CommonVoice)",
     ["SpeechFake fake: MeloTTS", "SpeechFake fake: SeedVC", "SpeechFake fake: CosyVoice",
      "SpeechFake fake: EdgeTTS", "SpeechFake fake: OpenVoice"]),
    ("KoAAD (T2): AI Hub recordings vs 3 synthesis systems", "AI Hub real (KoAAD)",
     ["KoAAD fake: google_cloud_tts", "KoAAD fake: xtts2", "KoAAD fake: naver_news"]),
    ("M-AILABS vs MLAAD (T3)", "M-AILABS real", ["MLAAD fake (non-ko)", "MLAAD fake (ko)"]),
]
DASH = ["-", (0, (5, 2)), (0, (1, 1.6)), (0, (6, 1.6, 1, 1.6)), (0, (9, 2.5))]
NATIVE = pd.read_csv(RESULTS / "e1_native_format.csv").set_index("group").sample_rate.str.split(":").str[0]


def short(name: str) -> str:
    n = name.replace("SpeechFake fake: ", "").replace("KoAAD fake: ", "").replace("SpeechFake real ", "").strip("()")
    n = {"google_cloud_tts": "Google Cloud TTS", "xtts2": "XTTS-v2", "naver_news": "Naver news (MP3)",
         "AI Hub real (KoAAD": "AI Hub", "M-AILABS real": "M-AILABS", "MLAAD fake (non-ko": "MLAAD, other languages",
         "MLAAD fake (ko": "MLAAD, Korean"}.get(n, n)
    return f"{n}  [{int(NATIVE[name]) / 1000:g} kHz]"


ref = (freq >= 6500) & (freq <= 7000)
fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharey="row")
for j, (title, real, fakes) in enumerate(PAIRS):
    for row, ax in enumerate(axes[:, j]):
        for name, col, ls, lw in [(real, REAL, "-", 2.0)] + [(f, FAKE, DASH[k], 1.5) for k, f in enumerate(fakes)]:
            m = grp == name
            if not m.any():
                continue
            curve = Ln[m].mean(0)
            if row == 1:
                curve = curve - curve[ref].mean()
            ax.plot(freq / 1000, curve, color=col, ls=ls, lw=lw,
                    label=("real: " if name == real else "fake: ") + short(name))
        if row == 0:
            ax.set_title(title)
            ax.set_xlim(0, 8)
            ax.legend(loc="lower left", fontsize=7.6, handlelength=3.4)
        else:
            ax.axvspan(7.5, 8.0, color=figstyle.GRID, alpha=0.55, lw=0)
            ax.text(7.75, 4.2, "resampler\ntransition band", ha="center", va="top", fontsize=7.4, color=figstyle.INK2)
            ax.set_xlim(6.5, 8.0)
            ax.set_ylim(-62, 6)
            ax.set_xlabel("Frequency (kHz)")
axes[0, 0].set_ylabel("Mean spectrum\n(dB re. total power)")
axes[1, 0].set_ylabel("Band-edge detail\n(dB re. own 6.5-7 kHz level)")
fig.tight_layout()
fig.savefig(FIGS / "e1_ltas_by_source.png", dpi=160)
print("saved", FIGS / "e1_ltas_by_source.png")
