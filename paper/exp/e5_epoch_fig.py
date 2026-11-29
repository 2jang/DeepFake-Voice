"""에포크에 따른 판정 비율을 그린다: 문턱값 0.5 대 검증셋에서 정한 문턱값.

보여 주려는 것: 규격을 통제한 모델은 문턱값 0.5 의 판정 비율이 에포크마다 크게 흔들리고,
에포크마다 검증셋에서 문턱값을 다시 정하면 모인다. 그대로 조건은 둘이 같다.

자료: paper/results/e5_epoch_curve.csv (e5_epoch_curve.py 가 만든다)
출력: paper/figures/e5_epoch_threshold.png
실행: python paper/exp/e5_epoch_fig.py [--exp 이름 ...] [--set T3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper" / "diag"))
DEFAULT = ["lcnn_MKS_raw_s0", "lcnn_MKS_harm_s0_e20", "lcnn_MK_harm_s0"]
TITLE = {"raw": "unprocessed input", "harm": "harmonized input", "aug": "format augmentation (probabilistic)",
         "aug_all": "format augmentation (every sample)"}
SET_TITLE = {"T1": "T1_S", "T2": "T2_K", "T3": "T3_M", "dev": "validation set"}


def title_of(name: str) -> str:
    parts = name.split("_")
    cond = "aug_all" if "_aug_all_" in name else parts[2]
    return f"{parts[0].upper()}, {parts[1]}, {TITLE[cond]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=DEFAULT)
    ap.add_argument("--set", default="T3", choices=list(SET_TITLE))
    ap.add_argument("--out", default="e5_epoch_threshold.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import figstyle

    figstyle.apply()
    real_c, fake_c = figstyle.CAT[0], figstyle.CAT[1]
    d = pd.read_csv(ROOT / "paper" / "results" / "e5_epoch_curve.csv")
    d = d[d.set == args.set]

    fig, axes = plt.subplots(1, len(args.exp), figsize=(3.7 * len(args.exp) + 0.4, 3.9), sharey=True)
    axes = [axes] if len(args.exp) == 1 else list(axes)
    for ax, name in zip(axes, args.exp):
        g = d[d.experiment == name].sort_values("epoch")
        for col, color, marker in (("real_kept", real_c, "o"), ("fake_kept", fake_c, "s")):
            ax.plot(g.epoch, g[f"{col}@0.5"], color=color, lw=1.8, marker=marker, ms=4.4, mec=figstyle.SURFACE, mew=0.7, zorder=3)
            ax.plot(g.epoch, g[f"{col}@dev"], color=color, lw=1.4, ls=(0, (3, 2)), zorder=2)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        n = int(g.epoch.max())
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xticks(range(1, n + 1) if n <= 10 else range(2, n + 1, 2))
        ax.set_xlabel("epoch")
        ax.set_title(title_of(name), fontsize=9.5)
    axes[0].set_ylabel(f"correctly judged on {SET_TITLE[args.set]} (%)")
    handles = [Line2D([], [], color=real_c, lw=1.8, marker="o", ms=4.4, mec=figstyle.SURFACE, mew=0.7, label="real speech, threshold 0.5"),
               Line2D([], [], color=real_c, lw=1.4, ls=(0, (3, 2)), label="real speech, validation threshold"),
               Line2D([], [], color=fake_c, lw=1.8, marker="s", ms=4.4, mec=figstyle.SURFACE, mew=0.7, label="fake speech, threshold 0.5"),
               Line2D([], [], color=fake_c, lw=1.4, ls=(0, (3, 2)), label="fake speech, validation threshold")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / "paper" / "figures" / args.out
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
