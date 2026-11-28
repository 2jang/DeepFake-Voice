"""E3 요약: 섭동별 EER 표(95% 부트스트랩 구간), 저역통과 곡선 그림, 전체 조건 히트맵.

저장된 점수는 float32 확률이라 동점이 생긴다. 동점 때문에 EER 이 1%p 넘게 열려 있던 칸은
e3_saturation.py --rescore 가 로짓 차로 다시 잰다. 그 결과(e3_saturation_check.csv)가 있으면 여기서 그 값을 쓴다
(`rescored` 열이 True).

출력: paper/results/e3_sensitivity_eer.csv, e3_sensitivity_summary.md,
      paper/figures/e3_lowpass_sweep.png, e3_heatmap.png
실행: python paper/diag/e3_summarize.py [--boot 1000] [--recompute]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle

import figstyle
from common import CACHE, EVAL, FIGS, RESULTS, bootstrap_ci, eer

# 조건 목록: (키, 묶음, 그림에 쓰는 이름). 표와 그림의 행 순서가 된다.
COND_INFO = [
    ("clean", "Reference", "unmodified"),
    ("q16", "Reference", "re-quantized to 16 bit (no-op check)"),
    ("soxr_1pass_q16", "Resampler band edge (as left by 16 kHz preprocessing)", "one filter pass, 16 bit"),
    ("rt_up_22050_q16", "Resampler band edge (as left by 16 kHz preprocessing)", "16k → 22.05k → 16k, 16 bit"),
    ("rt_up_24000_q16", "Resampler band edge (as left by 16 kHz preprocessing)", "16k → 24k → 16k, 16 bit"),
    ("rt_up_44100_q16", "Resampler band edge (as left by 16 kHz preprocessing)", "16k → 44.1k → 16k, 16 bit"),
    ("rt_up_24000", "Resampler band edge (as left by 16 kHz preprocessing)", "16k → 24k → 16k, float"),
    ("rt_up_44100", "Resampler band edge (as left by 16 kHz preprocessing)", "16k → 44.1k → 16k, float"),
    ("lp_7750", "Low-pass filter, cutoff", "7.75 kHz"),
    ("lp_7750_q16", "Low-pass filter, cutoff", "7.75 kHz, 16 bit"),
    ("lp_7500", "Low-pass filter, cutoff", "7.5 kHz"),
    ("lp_7250", "Low-pass filter, cutoff", "7.25 kHz"),
    ("lp_7000", "Low-pass filter, cutoff", "7 kHz"),
    ("lp_7000_q16", "Low-pass filter, cutoff", "7 kHz, 16 bit"),
    ("lp_6500", "Low-pass filter, cutoff", "6.5 kHz"),
    ("lp_6000", "Low-pass filter, cutoff", "6 kHz"),
    ("lp_5000", "Low-pass filter, cutoff", "5 kHz"),
    ("lp_4000", "Low-pass filter, cutoff", "4 kHz"),
    ("lp_3000", "Low-pass filter, cutoff", "3 kHz"),
    ("rt_down_15000", "Down-and-up resampling", "via 15 kHz"),
    ("rt_down_14000", "Down-and-up resampling", "via 14 kHz"),
    ("rt_down_12000", "Down-and-up resampling", "via 12 kHz"),
    ("rt_down_8000", "Down-and-up resampling", "via 8 kHz"),
    ("mp3_128k", "MP3 encode and decode", "128 kbit/s"),
    ("mp3_64k", "MP3 encode and decode", "64 kbit/s"),
    ("noise_3e-05", "White noise, level re. full scale", "−90 dB (about 1 LSB)"),
    ("noise_0.0001", "White noise, level re. full scale", "−80 dB"),
    ("noise_0.0003", "White noise, level re. full scale", "−70 dB"),
    ("noise_0.001", "White noise, level re. full scale", "−60 dB"),
    ("noise_1e-4_hi7k", "The same noise restricted to one band", "−80 dB, above 7 kHz only"),
    ("noise_1e-4_lo7k", "The same noise restricted to one band", "−80 dB, below 7 kHz only"),
    ("noise_1e-3_hi7k", "The same noise restricted to one band", "−60 dB, above 7 kHz only"),
    ("noise_1e-3_lo7k", "The same noise restricted to one band", "−60 dB, below 7 kHz only"),
    ("gain_-6dB", "Level", "gain −6 dB"),
    ("gain_-20dB", "Level", "gain −20 dB"),
    ("peak_norm", "Level", "peak-normalized to 0.9"),
    ("trim_sil", "Silence and padding", "leading/trailing silence trimmed"),
    ("repeat_pad", "Silence and padding", "short clips padded by repetition"),
    ("zeros_dither", "Silence and padding", "exact-zero samples dithered"),
    ("gate_to_zero", "Silence and padding", "quiet frames set to exact zero"),
]
COL_GROUPS = [  # (묶음 이름, [(모델 키, 열 이름)])
    ("no augmentation", [("lcnn", "LCNN"), ("specrnet", "SpecRNet"), ("rawnet2", "RawNet2"), ("aasist", "AASIST")]),
    ("+ noise", [("lcnn_musan", "LCNN"), ("specrnet_musan", "SpecRNet")]),
    ("+ codec", [("lcnn_codec", "LCNN"), ("specrnet_codec", "SpecRNet")]),
    ("+ noise & codec", [("lcnn_both", "LCNN"), ("specrnet_both", "SpecRNet")]),
]
SET_TITLE = {"T1": "T1  SpeechFake (Korean)", "T2": "T2  KoAAD hold-out", "T3": "T3  M-AILABS vs MLAAD"}

ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--recompute", action="store_true", help="저장된 구간을 쓰지 않고 전부 다시 계산")
args = ap.parse_args()

# ── EER 과 부트스트랩 구간 (이미 계산한 칸은 건너뜀) ───────────────────────
out_csv = RESULTS / "e3_sensitivity_eer.csv"
done = {}
if out_csv.exists() and not args.recompute:
    old = pd.read_csv(out_csv)
    if "n_boot" in old.columns:
        done = {(r.set, r.model, r.cond): r for r in old[old.n_boot == args.boot].itertuples()}
rows = []
for tset in EVAL:
    f = CACHE / f"e3_scores_{tset}.npz"
    if not f.exists():
        continue
    st = np.load(f)
    y = st["y"].astype(int)
    for key in st.files:
        if "|" not in key:
            continue
        model, cond = key.split("|")
        if (tset, model, cond) in done:
            r = done[(tset, model, cond)]
            rows.append({"set": tset, "model": model, "cond": cond, "eer": r.eer, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi,
                         "n": r.n, "n_boot": r.n_boot})
            continue
        s = st[key]
        lo, hi = bootstrap_ci(y, s, n_boot=args.boot) if args.boot else (np.nan, np.nan)
        rows.append({"set": tset, "model": model, "cond": cond, "eer": 100 * eer(y, s),
                     "ci_lo": 100 * lo, "ci_hi": 100 * hi, "n": len(y), "n_boot": args.boot})
res = pd.DataFrame(rows)
# 동점 때문에 EER 이 정해지지 않던 칸: 로짓 차로 다시 잰 값으로 바꾼다
res["rescored"] = False
sat_csv = RESULTS / "e3_saturation_check.csv"
if sat_csv.exists():
    fix = pd.read_csv(sat_csv)
    for r in fix[fix.eer_logit.notna()].itertuples():
        m = (res.set == r.test) & (res.model == r.model) & (res.cond == r.cond)
        res.loc[m, ["eer", "ci_lo", "ci_hi"]] = [r.eer_logit, r.eer_logit_lo, r.eer_logit_hi]
        res.loc[m, "rescored"] = True
order = {k: i for i, (k, _, _) in enumerate(COND_INFO)}
missing = sorted(set(res.cond) - set(order))
assert not missing, f"COND_INFO 에 없는 조건: {missing}"
res["_o"] = res.cond.map(order)
res = res.sort_values(["set", "_o", "model"]).drop(columns="_o").reset_index(drop=True)
res.to_csv(out_csv, index=False, encoding="utf-8-sig")

models = [m for _, g in COL_GROUPS for m, _ in g]
conds = [k for k, _, _ in COND_INFO if k in set(res.cond)]
pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 200)
md = ["# E3 섭동 민감도 — EER (%)\n",
      "평가 클립의 진짜·가짜 **모두에** 같은 섭동을 건 값이다. 95% 부트스트랩 구간은 `e3_sensitivity_eer.csv` 에 있다.\n",
      "`_q16` 은 섭동 뒤에 16비트로 다시 양자화한 것(실제 파일로 저장한 경우)이다.\n",
      f"동점 때문에 EER 이 1%p 넘게 열려 있던 {int(res.rescored.sum())}칸은 로짓 차로 다시 잰 값이다"
      "(`e3_saturation_check.csv`, CSV 의 `rescored` 열).\n"]
for tset in EVAL:
    d = res[res.set == tset]
    if d.empty:
        continue
    piv = d.pivot_table(index="cond", columns="model", values="eer", sort=False).reindex(conds)[models].round(2)
    print(f"\n== {tset} (n={int(d.n.iloc[0])})")
    print(piv.to_string())
    md += [f"\n## {tset} (n={int(d.n.iloc[0])})\n", piv.to_markdown(), "\n"]
# 학습 분할별 모델(C1·C2·C3): 일부 조건만 돌렸다
SPLIT = [f"{a}_{c}" for c in ("c1", "c2", "c3") for a in ("lcnn", "rawnet2", "aasist")]
if res.model.isin(SPLIT).any():
    md += ["\n# 학습 분할별 모델 (C1·C2·C3 로 학습) — EER (%)\n",
           "기존 결과에서 다른 출처로 평가하면 50%를 넘던 모델들이다. 같은 섭동을 건 값.\n"]
    for tset in EVAL:
        d = res[(res.set == tset) & res.model.isin(SPLIT)]
        if d.empty:
            continue
        piv = (d.pivot_table(index="cond", columns="model", values="eer", sort=False)
               .reindex([c for c in conds if c in set(d.cond)])[[m for m in SPLIT if m in set(d.model)]].round(2))
        print(f"\n== {tset}, split-specific models")
        print(piv.to_string())
        md += [f"\n## {tset}\n", piv.to_markdown(), "\n"]
(RESULTS / "e3_sensitivity_summary.md").write_text("\n".join(md), encoding="utf-8")

# ── 그림 1: 저역통과 차단 주파수별 EER ─────────────────────────────────
figstyle.apply()
C = figstyle.CAT
lp = res[(res.cond.str.fullmatch(r"lp_\d+")) | (res.cond == "clean")].copy()
lp["cut"] = lp.cond.map(lambda c: 8000 if c == "clean" else int(c.split("_")[1]))
series = [  # (모델, 범례 이름, 색, 표식, 증강 여부)
    ("lcnn", "LCNN", C[0], "o", False), ("specrnet", "SpecRNet", C[1], "s", False),
    ("rawnet2", "RawNet2", C[2], "^", False), ("aasist", "AASIST", C[3], "D", False),
    ("lcnn_both", "LCNN, noise & codec augmentation", C[0], "o", True),
    ("specrnet_both", "SpecRNet, noise & codec augmentation", C[1], "s", True),
]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
for ax, tset in zip(axes, EVAL):
    for m, name, col, mk, aug in series:
        d = lp[(lp.set == tset) & (lp.model == m)].sort_values("cut")
        if d.empty:
            continue
        ax.fill_between(d.cut / 1000, d.ci_lo, d.ci_hi, color=col, alpha=0.10, lw=0)
        ax.plot(d.cut / 1000, d.eer, color=col, ls=(0, (4, 2)) if aug else "-", marker=mk, ms=5.5,
                mfc=figstyle.SURFACE if aug else col, mec=col if aug else figstyle.SURFACE, mew=1.1, label=name)
    ax.axhline(50, color=figstyle.MUTED, lw=0.8)
    ax.text(3.05, 51.2, "chance", color=figstyle.MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_title(SET_TITLE[tset])
    ax.set_xlabel("Low-pass cutoff applied to every clip (kHz); 8 = unmodified")
    ax.set_xlim(8.15, 2.85)
    ax.set_ylim(-2, 84)
axes[0].set_ylabel("EER (%)")
axes[1].legend(loc="upper right", ncol=1, handlelength=3.2)
fig.tight_layout()
fig.savefig(FIGS / "e3_lowpass_sweep.png", dpi=160)
plt.close(fig)
print("saved", FIGS / "e3_lowpass_sweep.png")

# ── 그림 2: 전체 조건 × 모델 히트맵 ────────────────────────────────────
cmap, norm = figstyle.seq_cmap(), PowerNorm(gamma=0.5, vmin=0, vmax=80)
rows_y, headers, yy, prev = {}, [], 0.0, None      # 행 위치: 묶음마다 제목 한 줄
for k, grp, _ in COND_INFO:
    if k not in set(res.cond):
        continue
    if grp != prev:
        yy += 0.35 if prev is not None else 0.0
        headers.append((yy, grp))
        yy += 0.95
        prev = grp
    rows_y[k] = yy
    yy += 1.0
total_h = yy
cols_x, col_headers, xx = {}, [], 0.0
for gname, ms in COL_GROUPS:
    col_headers.append((xx, xx + len(ms), gname))
    for m, _ in ms:
        cols_x[m] = xx
        xx += 1.0
    xx += 0.4
total_w = xx - 0.4
label_of = {k: lab for k, _, lab in COND_INFO}
sets = [t for t in EVAL if (res.set == t).any()]
fig, axes = plt.subplots(1, len(sets), figsize=(2.9 + 3.75 * len(sets), 0.235 * total_h + 1.9), sharey=True,
                         gridspec_kw={"wspace": 0.05})
axes = np.atleast_1d(axes)
gap = 0.035
for ax, tset in zip(axes, sets):
    d = res[res.set == tset].set_index(["model", "cond"]).eer
    for (m, k), v in d.items():
        if m not in cols_x or k not in rows_y:
            continue
        fc = cmap(norm(min(v, 80)))
        ax.add_patch(Rectangle((cols_x[m] + gap, rows_y[k] + gap), 1 - 2 * gap, 1 - 2 * gap, fc=fc, ec="none"))
        if v >= 10:
            ax.text(cols_x[m] + 0.5, rows_y[k] + 0.53, f"{v:.0f}", ha="center", va="center", fontsize=6.6,
                    color=figstyle.text_on(fc))
    for x0, x1, gname in col_headers:
        ax.plot([x0 + 0.1, x1 - 0.1], [-2.55, -2.55], color=figstyle.AXIS, lw=0.8, clip_on=False)
        ax.text((x0 + x1) / 2, -2.75, gname, ha="center", va="bottom", fontsize=7.6, color=figstyle.INK2)
    ax.set_xlim(0, total_w)
    ax.set_ylim(total_h, 0)
    ax.set_xticks([cols_x[m] + 0.5 for _, ms in COL_GROUPS for m, _ in ms])
    ax.set_xticklabels([n for _, ms in COL_GROUPS for _, n in ms], rotation=90, fontsize=7.4)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n = int(res[res.set == tset].n.iloc[0])
    ax.set_title(f"{SET_TITLE[tset]}  (n = {n:,})", pad=66, fontsize=10)
axes[0].set_yticks([rows_y[k] + 0.5 for k in rows_y])
axes[0].set_yticklabels([label_of[k] for k in rows_y], fontsize=7.8)
for y0, grp in headers:
    axes[0].text(-0.02, y0 + 0.62, grp, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=8, fontweight="semibold", color=figstyle.INK)
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=list(axes), orientation="horizontal",
                  fraction=0.018, pad=0.012, aspect=60, ticks=[0, 1, 5, 10, 20, 40, 80])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelsize=8)
cb.set_label("EER (%) after applying the same modification to real and fake clips alike. "
             "Cells at 10% or more show the value; all values are in e3_sensitivity_eer.csv.", fontsize=8.5)
fig.savefig(FIGS / "e3_heatmap.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("saved", FIGS / "e3_heatmap.png")
