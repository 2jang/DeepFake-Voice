"""E9. 대역 가림: 모델의 판정이 어느 주파수 대역에 달려 있는가.

평가 클립(4초)의 한 대역만 바꾸고 점수가 얼마나 움직이는지 본다. 대역은 500 Hz 폭으로 16개(0~8 kHz)다.
가리는 방법은 둘이다.

  zero     그 대역을 비운다. 대역의 에너지가 사라진다
  shuffle  그 대역의 크기 스펙트럼은 두고 위상만 무작위로 바꾼다. 대역의 평균 에너지는 그대로이고,
           그 안의 시간 구조(말소리의 세부)는 사라진다

zero 에서만 판정이 움직이고 shuffle 에서는 그대로면, 모델은 그 대역에 "에너지가 있는가"를 보는 것이다.
둘 다 움직이면 그 대역의 내용을 본다.

- 처리는 0 으로 채우기 전의 구간에만 건다(짧은 클립의 채움 구간은 그대로 0 이다).
- 처리한 클립은 실제 파일처럼 16비트로 반올림한다.
- 규격 통일 조건으로 학습한 모델에는 처리 뒤에 같은 전처리를 건다(평가용 섭동과 같은 순서).
- 점수는 두 로짓의 차(진짜 − 가짜)다. 0 이상이면 진짜로 판정한다.

모델과 평가셋
  --old   기존 체크포인트(1주차 E3 의 이름). 기존 평가셋(T1·T2·T3, E3 과 같은 표본)에서 본다
  --e5    E5 모델(experiments/e5/results/{이름}.json). v3 평가셋(T1_S·T2_K·T3_M)에서 본다

단계
  score   experiments/paper_cache/e9_scores.npz 에 쌓는다(이어 돌릴 수 있다). GPU
  report  paper/results/e9_band_occlusion.csv, paper/figures/e9_band_occlusion.png

실행 예
  python paper/exp/e9_band_occlusion.py score --old lcnn lcnn_c1 lcnn_c3 --e5 "lcnn_MKS_*_s0"
  python paper/exp/e9_band_occlusion.py report
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_train"))
sys.path.insert(0, str(ROOT / "paper" / "diag"))

CACHE = ROOT / "experiments" / "paper_cache"
RESULTS = ROOT / "paper" / "results"
FIGS = ROOT / "paper" / "figures"
E5 = ROOT / "experiments" / "e5"
SR, N = 16_000, 64_000
BAND_HZ = 500
BANDS = [(lo, lo + BAND_HZ) for lo in range(0, SR // 2, BAND_HZ)]
METHODS = ("zero", "shuffle")
EVAL_SEED = 20261127  # dataset.AudioDataset 의 평가용 난수와 같은 값
V3_SETS = {"T1": "manifests/v3/T1_S.csv", "T2": "manifests/v3/T2_K.csv", "T3": "manifests/v3/T3_M.csv"}


def variants() -> list[str]:
    return ["clean"] + [f"{m}_{lo}" for m in METHODS for lo, _ in BANDS]


def occlude(x: np.ndarray, valid: np.ndarray, variant: str, gid: np.ndarray) -> np.ndarray:
    """x: [n, N] float32. 채우기 전 구간(valid)에만 대역 처리를 걸고 16비트로 반올림한다."""
    if variant == "clean":
        return x
    method, lo = variant.split("_")
    lo = int(lo)
    out = x.copy()
    for i in range(len(x)):
        v = int(valid[i])
        X = np.fft.rfft(x[i, :v].astype(np.float64))
        f = np.fft.rfftfreq(v, 1 / SR)
        m = (f >= lo) & (f < lo + BAND_HZ)
        if method == "zero":
            X[m] = 0
        else:
            ph = np.random.default_rng([EVAL_SEED, int(gid[i]), lo]).uniform(0, 2 * np.pi, int(m.sum()))
            X[m] = np.abs(X[m]) * np.exp(1j * ph)
        out[i, :v] = np.fft.irfft(X, n=v)
    return (np.clip(np.rint(out * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)


def load_v3(tset: str, per_class: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(ROOT / V3_SETS[tset])
    df = pd.concat([g.sample(n=min(per_class, len(g)), random_state=0) for _, g in df.groupby("label")]).reset_index(drop=True)
    x = np.zeros((len(df), N), dtype=np.float32)
    valid = np.zeros(len(df), dtype=np.int64)
    for i, p in enumerate(df.file_path):
        w, sr = sf.read(str(ROOT / str(p).replace(chr(92), "/")), dtype="float32")
        assert sr == SR
        if w.ndim > 1:
            w = w[:, 0]
        valid[i] = min(len(w), N)
        if len(w) > N:
            s = (len(w) - N) // 2
            w = w[s:s + N]
        x[i, :len(w)] = w
    return df, x, valid


def load_old(tset: str, per_class: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """기존 평가셋. E3 과 같은 표본에서 클래스당 per_class 개를 다시 뽑는다."""
    import e3_sensitivity as e3

    df, x, _, _, y, short, _ = e3.load_set(tset)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(per_class, int((y == c).sum())), replace=False) for c in (0, 1)]))
    df = df.iloc[idx].reset_index(drop=True)
    valid = np.full(len(idx), N, dtype=np.int64)
    if short[idx].any():  # 짧은 클립은 채우기 전 길이를 파일에서 다시 읽는다
        for j in np.flatnonzero(short[idx]):
            valid[j] = min(sf.info(str(ROOT / e3.norm(df.file_path[j]))).frames, N)
    return df, x[idx], valid


def score(args: argparse.Namespace) -> None:
    import torch

    import e3_sensitivity as e3
    import eval_e5
    from audio_conditions import harmonize

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = CACHE / "e9_scores.npz"
    store = dict(np.load(out_path)) if out_path.exists() else {}

    models = []  # (태그, 모델, 배치, 전처리 설정, 평가셋 종류)
    for tag in args.old:
        models.append((f"old:{tag}", e3.load_model(tag), e3.ALL_MODELS[tag][2], None, "old"))
    names = sorted(p.stem for p in (E5 / "results").glob("*.json"))
    for name in [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in args.e5)]:
        summary = json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))
        models.append((f"e5:{name}", eval_e5.load_model(summary), eval_e5.BATCH[summary["config"]["model"]["name"]],
                       summary["config"].get("condition"), "v3"))
    print(f"device {dev} | models {[m[0] for m in models]} | 변형 {len(variants())}개", flush=True)

    @torch.inference_mode()
    def logits(m, x: np.ndarray, bs: int) -> np.ndarray:
        out = []
        for i in range(0, len(x), bs):
            b = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                zz = m(b).float()
            out.append((zz[:, 1] - zz[:, 0]).double().cpu().numpy())
        return np.concatenate(out)

    for kind, loader in (("old", load_old), ("v3", load_v3)):
        group = [m for m in models if m[4] == kind]
        if not group:
            continue
        for tset in args.sets:
            todo = [(m, v) for m in group for v in variants() if f"{m[0]}|{kind}{tset}|{v}" not in store]
            if not todo:
                continue
            df, x, valid = loader(tset, args.per_class)
            y = (df.label == "real").to_numpy().astype(np.int8)
            gid = np.arange(len(df))
            df[["file_path", "label"]].assign(valid_len=valid).to_csv(CACHE / f"e9_clips_{kind}{tset}.csv", index=False)
            store[f"y|{kind}{tset}"] = y
            print(f"[{kind} {tset}] {len(df)}개 (진짜 {int(y.sum())}, 가짜 {int((1 - y).sum())})", flush=True)
            for v in variants():
                need = [m for m in group if f"{m[0]}|{kind}{tset}|{v}" not in store]
                if not need:
                    continue
                xv = occlude(x, valid, v, gid)
                for tag, m, bs, cond, _ in need:
                    xin = xv
                    if cond is not None:
                        xin = np.stack([harmonize(xv[i], cond, np.random.default_rng([EVAL_SEED, i]), int(valid[i])) for i in range(len(xv))])
                    store[f"{tag}|{kind}{tset}|{v}"] = logits(m, xin, bs)
                np.savez(out_path, **store)
                print(f"  {v:14s} " + "  ".join(f"{t[0].split(':')[1][:18]} {100 * (store[f'{t[0]}|{kind}{tset}|{v}'] >= 0).mean():5.1f}" for t in need), flush=True)
    print("done", flush=True)


def report(args: argparse.Namespace) -> None:
    store = np.load(CACHE / "e9_scores.npz")
    rows = []
    keys = [k for k in store.files if not k.startswith("y|")]
    for tag, tset in sorted({tuple(k.split("|")[:2]) for k in keys}):
        y = store[f"y|{tset}"].astype(int)
        base = store[f"{tag}|{tset}|clean"]
        kind, name = tag.split(":", 1)
        for label, c in (("real", 1), ("fake", 0)):
            b = base[y == c]
            rows.append({"kind": kind, "model": name, "set": tset, "label": label, "method": "clean", "band_lo": -1, "band_hi": -1,
                         "n": len(b), "judged_real": 100 * float((b >= 0).mean()), "d_judged_real": 0.0,
                         "mean_dlogit": 0.0, "median_dlogit": 0.0, "flip": 0.0, "median_logit": float(np.median(b))})
            for method in METHODS:
                for lo, hi in BANDS:
                    k = f"{tag}|{tset}|{method}_{lo}"
                    if k not in store.files:
                        continue
                    s = store[k][y == c]
                    rows.append({"kind": kind, "model": name, "set": tset, "label": label, "method": method, "band_lo": lo, "band_hi": hi,
                                 "n": len(s), "judged_real": 100 * float((s >= 0).mean()),
                                 "d_judged_real": 100 * float((s >= 0).mean() - (b >= 0).mean()),
                                 "mean_dlogit": float((s - b).mean()), "median_dlogit": float(np.median(s - b)),
                                 "flip": 100 * float(((s >= 0) != (b >= 0)).mean()), "median_logit": float(np.median(s))})
    d = pd.DataFrame(rows)
    d.round(4).to_csv(RESULTS / "e9_band_occlusion.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320, "display.max_rows", 400, "display.max_columns", 40)
    piv = d[d.method != "clean"].pivot_table(index=["kind", "model", "set", "label", "method"], columns="band_lo", values="d_judged_real", sort=False)
    print("진짜로 판정한 비율의 변화(%p). 열은 가린 대역의 아래 끝(Hz)")
    print(piv.round(0).astype(int).to_string())
    print(f"wrote {RESULTS / 'e9_band_occlusion.csv'}")
    tags = args.fig_models or list(dict.fromkeys(d.kind + ":" + d.model))
    figure(d, tags, FIGS / args.fig_name)


MODEL_NAME = {  # 그림에 쓰는 이름(영어 원고용)
    "old:lcnn": "LCNN, all three source pairs", "old:specrnet": "SpecRNet, all three source pairs",
    "old:rawnet2": "RawNet2, all three source pairs", "old:aasist": "AASIST, all three source pairs",
    "old:lcnn_c1": "LCNN, M-AILABS + MLAAD", "old:lcnn_c2": "LCNN, M-AILABS/CommonVoice + MLAAD/SpeechFake",
    "old:lcnn_c3": "LCNN, AI Hub/CommonVoice + KoAAD/SpeechFake",
}
COND_NAME = {"raw": "unprocessed input", "harm": "harmonized input", "aug": "format augmentation", "aug_all": "format augmentation, every sample"}
SET_NAME = {"oldT1": "T1  CommonVoice vs SpeechFake", "oldT2": "T2  AI Hub vs KoAAD", "oldT3": "T3  M-AILABS vs MLAAD",
            "v3T1": "T1_S  CommonVoice vs SpeechFake", "v3T2": "T2_K  AI Hub vs KoAAD", "v3T3": "T3_M  M-AILABS vs MLAAD"}


def model_name(tag: str) -> str:
    if tag in MODEL_NAME:
        return MODEL_NAME[tag]
    kind, name = tag.split(":", 1)
    parts = name.split("_")  # 예: lcnn_MKS_aug_all_s0
    if kind == "e5" and len(parts) >= 4:
        seed_at = next(i for i, x in enumerate(parts) if x.startswith("s") and x[1:].isdigit())
        return f"{parts[0].upper()}, {parts[1]}, {COND_NAME.get('_'.join(parts[2:seed_at]), '_'.join(parts[2:seed_at]))}"
    return name


def figure(d: pd.DataFrame, tags: list[str], out: Path) -> None:
    """모델(행) × 평가셋(열). 가로축은 가린 대역, 세로축은 진짜로 판정한 비율."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import figstyle

    figstyle.apply()
    real_c, fake_c = figstyle.CAT[0], figstyle.CAT[1]
    d = d.assign(tag=d.kind + ":" + d.model)
    tags = [t for t in tags if t in set(d.tag)]
    sets_of = {t: sorted(d[d.tag == t].set.unique()) for t in tags}
    ncol = max(len(v) for v in sets_of.values())
    leg_h = 0.24 * (5 if ncol == 1 else (3 if ncol == 2 else 2)) + 0.18
    fig, axes = plt.subplots(len(tags), ncol, figsize=(3.55 * ncol + 0.4, 1.95 * len(tags) + 0.5 + leg_h), sharex=True, sharey=True, squeeze=False)
    x = np.array([(lo + BAND_HZ / 2) / 1000 for lo, _ in BANDS])
    for i, t in enumerate(tags):
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(sets_of[t]):
                ax.set_visible(False)
                continue
            part = d[(d.tag == t) & (d.set == sets_of[t][j])]
            for label, col, mk in (("real", real_c, "o"), ("fake", fake_c, "s")):
                base = part[(part.label == label) & (part.method == "clean")].judged_real.iloc[0]
                ax.axhline(base, color=col, lw=0.9, alpha=0.45, zorder=1)
                for method, ls in (("zero", "-"), ("shuffle", (0, (2.2, 2.2)))):
                    y = part[(part.label == label) & (part.method == method)].sort_values("band_lo").judged_real.to_numpy()
                    ax.plot(x, y, color=col, ls=ls, lw=1.6 if method == "zero" else 1.3,
                            marker=mk if method == "zero" else None, ms=3.6, mec=figstyle.SURFACE, mew=0.6, zorder=3)
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xlim(0, 8)
            ax.set_xticks(range(0, 9, 2))
            if i == 0 or sets_of[t] != sets_of[tags[i - 1]]:
                ax.set_title(SET_NAME.get(sets_of[t][j], sets_of[t][j]), fontsize=9.5)
            if j == 0:
                ax.set_ylabel("judged real (%)")
                ax.text(0.0, 1.20 if (i == 0 or sets_of[t] != sets_of[tags[i - 1]]) else 1.06, model_name(t), transform=ax.transAxes,
                        fontsize=9.5, fontweight="semibold", color=figstyle.INK, va="bottom", ha="left")
    for ax in axes[-1]:
        ax.set_xlabel("occluded band, centre frequency (kHz)")
    handles = [Line2D([], [], color=real_c, marker="o", ms=4, lw=1.6, label="real speech, band emptied"),
               Line2D([], [], color=real_c, ls=(0, (2.2, 2.2)), lw=1.3, label="real speech, band phase-scrambled"),
               Line2D([], [], color=fake_c, marker="s", ms=4, lw=1.6, label="fake speech, band emptied"),
               Line2D([], [], color=fake_c, ls=(0, (2.2, 2.2)), lw=1.3, label="fake speech, band phase-scrambled"),
               Line2D([], [], color=figstyle.MUTED, lw=0.9, alpha=0.7, label="unmodified clips (thin horizontal lines)")]
    leg_cols = 1 if ncol == 1 else (2 if ncol == 2 else 3)  # 그림 폭에 맞춰 범례를 접는다
    leg_rows = -(-len(handles) // leg_cols)
    fig.legend(handles=handles, loc="upper center", ncol=leg_cols, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.24 * leg_rows + 0.18) / fig.get_figheight()), h_pad=2.2)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("score")
    a.add_argument("--old", nargs="*", default=[])
    a.add_argument("--e5", nargs="*", default=[])
    a.add_argument("--sets", nargs="+", default=["T1", "T2", "T3"])
    a.add_argument("--per-class", type=int, default=500)
    r = sub.add_parser("report")
    r.add_argument("--fig-models", nargs="*", default=[], help="그림에 넣을 모델(예: old:lcnn e5:lcnn_MKS_raw_s0). 비우면 전부")
    r.add_argument("--fig-name", default="e9_band_occlusion.png")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
