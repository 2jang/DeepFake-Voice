"""E3 요약: 섭동별 EER 표(95% 부트스트랩 구간)와 저역통과 곡선 그림.

출력: paper/results/e3_sensitivity_eer.csv, e3_sensitivity_summary.md, paper/figures/e3_lowpass_sweep.png
실행: python paper/diag/e3_summarize.py [--boot 1000]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CACHE, EVAL, FIGS, RESULTS, bootstrap_ci, eer

ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()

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
        s = st[key]
        e = 100 * eer(y, s)
        lo, hi = bootstrap_ci(y, s, n_boot=args.boot) if args.boot else (np.nan, np.nan)
        rows.append({"set": tset, "model": model, "cond": cond, "eer": e, "ci_lo": 100 * lo, "ci_hi": 100 * hi, "n": len(y)})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e3_sensitivity_eer.csv", index=False, encoding="utf-8-sig")

conds = list(dict.fromkeys(res.cond))
models = list(dict.fromkeys(res.model))
pd.set_option("display.width", 320, "display.max_columns", 60)
md = ["# E3 섭동 민감도 — EER (%)\n", "평가 클립의 진짜·가짜 모두에 같은 섭동을 건 값이다. 괄호는 95% 부트스트랩 구간.\n"]
for tset in EVAL:
    d = res[res.set == tset]
    if d.empty:
        continue
    piv = d.pivot_table(index="cond", columns="model", values="eer", sort=False).reindex(conds)[[m for m in models if m in d.model.values]].round(2)
    print(f"\n== {tset} (n={int(d.n.iloc[0])})")
    print(piv.to_string())
    md += [f"\n## {tset} (n={int(d.n.iloc[0])})\n", piv.to_markdown(), "\n"]
(RESULTS / "e3_sensitivity_summary.md").write_text("\n".join(md), encoding="utf-8")

# 저역통과 차단 주파수별 EER
lp = res[res.cond.str.startswith("lp_") | (res.cond == "clean")].copy()
lp["cut"] = lp.cond.map(lambda c: 8000 if c == "clean" else int(c.split("_")[1]))
style = {"lcnn": ("C0", "-"), "specrnet": ("C1", "-"), "rawnet2": ("C2", "-"), "aasist": ("C3", "-"),
         "lcnn_both": ("C0", "--"), "specrnet_both": ("C1", "--")}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, tset in zip(axes, EVAL):
    for m, (col, ls) in style.items():
        d = lp[(lp.set == tset) & (lp.model == m)].sort_values("cut")
        if d.empty:
            continue
        ax.plot(d.cut / 1000, d.eer, color=col, ls=ls, marker="o", ms=3.5, label=m.replace("_both", " + aug (noise+codec)"))
        ax.fill_between(d.cut / 1000, d.ci_lo, d.ci_hi, color=col, alpha=0.12)
    ax.axhline(50, color="gray", lw=0.8, ls=":")
    ax.set_title(f"{tset}")
    ax.set_xlabel("Low-pass cutoff applied to all clips (kHz); 8 = unfiltered")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
axes[0].set_ylabel("EER (%)")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "e3_lowpass_sweep.png", dpi=160)
print("saved", FIGS / "e3_lowpass_sweep.png")
