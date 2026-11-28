"""E3 보조. 섭동을 걸었을 때 (1) 어느 쪽이 틀리는지, (2) 합성기별로 어떤지, (3) 짧은 클립에서 어떤지.

EER 은 문턱값을 다시 고른 값이라 "어느 클래스가 넘어갔는지"를 감춘다. 여기서는 배포 때와 같은 고정 문턱값
0.5(P(real) > 0.5 이면 진짜)로 클래스별 정답률을 본다.

출력: paper/results/e3_class_rates.csv, e3_by_system.csv, e3_short_clips.csv, e3_breakdown.md
실행: python paper/diag/e3_breakdown.py   (e3_sensitivity.py 를 먼저 실행)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import CACHE, EVAL, RESULTS, eer

# 본문에 쓰는 조건: 실제 파일처럼 16비트로 저장한 쪽(_q16)을 대표로 둔다
KEY_CONDS = ["clean", "soxr_1pass_q16", "rt_up_44100_q16", "lp_7750_q16", "lp_7000_q16", "lp_4000",
             "rt_down_8000", "mp3_128k", "mp3_64k",
             "noise_3e-05", "noise_0.0001", "noise_0.001",
             "noise_1e-4_hi7k", "noise_1e-4_lo7k", "noise_1e-3_hi7k", "noise_1e-3_lo7k",
             "gain_-6dB", "gain_-20dB", "peak_norm",
             "trim_sil", "repeat_pad", "zeros_dither", "gate_to_zero"]
KEY_MODELS = ["lcnn", "specrnet", "rawnet2", "aasist", "lcnn_musan", "specrnet_musan",
              "lcnn_codec", "specrnet_codec", "lcnn_both", "specrnet_both"]
SPLIT_MODELS = [f"{a}_{c}" for c in ("c1", "c2", "c3") for a in ("lcnn", "rawnet2", "aasist")]

rates, by_sys, short_rows = [], [], []
for tset in EVAL:
    f = CACHE / f"e3_scores_{tset}.npz"
    if not f.exists():
        continue
    st = np.load(f)
    y, short = st["y"].astype(int), st["short"].astype(bool)
    clips = pd.read_csv(CACHE / f"e3_clips_{tset}.csv")
    assert len(clips) == len(y) and np.array_equal((clips.label == "real").to_numpy().astype(int), y)
    tts = clips.tts_type.fillna("none").to_numpy()
    for key in st.files:
        if "|" not in key:
            continue
        model, cond = key.split("|")
        s = st[key]
        # (1) 고정 문턱값 0.5 에서의 클래스별 정답률
        rates.append({"set": tset, "model": model, "cond": cond, "eer": 100 * eer(y, s),
                      "real_as_real": 100 * float((s[y == 1] > 0.5).mean()),
                      "fake_as_fake": 100 * float((s[y == 0] <= 0.5).mean()),
                      "mean_p_real_on_real": float(s[y == 1].mean()),
                      "mean_p_real_on_fake": float(s[y == 0].mean())})
        if cond not in KEY_CONDS or model not in KEY_MODELS:
            continue
        # (2) 합성기별: 그 합성기의 가짜 vs 진짜 전체 (T3 은 합성기가 많아 건너뜀)
        if tset in ("T1", "T2"):
            for name in sorted(set(tts[y == 0])):
                m = (y == 1) | (tts == name)
                by_sys.append({"set": tset, "model": model, "cond": cond, "system": name,
                               "n_fake": int((tts == name).sum()), "eer": 100 * eer(y[m], s[m]),
                               "fake_as_fake": 100 * float((s[tts == name] <= 0.5).mean())})
        # (3) 4초보다 짧아 0으로 채운 클립 / 긴 클립
        if cond in ("clean", "repeat_pad", "zeros_dither", "gate_to_zero", "trim_sil"):
            for name, m in (("short (<4 s, zero-padded)", short), ("long (>=4 s)", ~short)):
                if y[m].sum() == 0 or (1 - y[m]).sum() == 0:
                    continue
                short_rows.append({"set": tset, "model": model, "cond": cond, "subset": name,
                                   "n_real": int(y[m].sum()), "n_fake": int((1 - y[m]).sum()),
                                   "eer": 100 * eer(y[m], s[m]),
                                   "real_as_real": 100 * float((s[m & (y == 1)] > 0.5).mean()),
                                   "fake_as_fake": 100 * float((s[m & (y == 0)] <= 0.5).mean())})

rates = pd.DataFrame(rates).round(3)
rates.to_csv(RESULTS / "e3_class_rates.csv", index=False, encoding="utf-8-sig")
by_sys = pd.DataFrame(by_sys).round(2)
by_sys.to_csv(RESULTS / "e3_by_system.csv", index=False, encoding="utf-8-sig")
short_df = pd.DataFrame(short_rows).round(2)
short_df.to_csv(RESULTS / "e3_short_clips.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 400)
md = ["# E3 보조 표\n",
      "칸의 형식: `EER (진짜를 진짜로 / 가짜를 가짜로)`. 괄호 안은 고정 문턱값 0.5 에서의 클래스별 정답률(%)이다.",
      "EER 은 문턱값을 다시 고르므로 한쪽 클래스가 통째로 넘어가도 낮게 나올 수 있다. 괄호 안을 함께 봐야 한다.\n"]


def cell_table(d: pd.DataFrame, conds: list[str], models: list[str]) -> pd.DataFrame:
    d = d.copy()
    d["cell"] = (d.eer.map("{:.1f}".format) + " (" + d.real_as_real.map("{:.0f}".format) + "/"
                 + d.fake_as_fake.map("{:.0f}".format) + ")")
    piv = d.pivot(index="cond", columns="model", values="cell")
    return piv.reindex([c for c in conds if c in piv.index])[[m for m in models if m in piv.columns]]


print("(1) EER (real kept / fake kept at threshold 0.5)")
for tset in EVAL:
    d = rates[(rates.set == tset) & rates.cond.isin(KEY_CONDS) & rates.model.isin(KEY_MODELS)]
    if d.empty:
        continue
    piv = cell_table(d, KEY_CONDS, KEY_MODELS)
    print(f"\n== {tset}")
    print(piv.to_string())
    md += [f"\n## {tset} — C_all 로 학습한 모델\n", piv.to_markdown(), "\n"]
for tset in EVAL:
    d = rates[(rates.set == tset) & rates.model.isin(SPLIT_MODELS)]
    if d.empty:
        continue
    piv = cell_table(d, KEY_CONDS, SPLIT_MODELS)
    print(f"\n== {tset}, split-specific models")
    print(piv.to_string())
    md += [f"\n## {tset} — C1·C2·C3 로 학습한 모델\n", piv.to_markdown(), "\n"]

print("\n(2) EER (%) by TTS system — that system's fakes vs all reals of the set")
md += ["\n# 합성기별 EER (%) — 그 합성기의 가짜 vs 평가셋의 진짜 전체\n"]
for tset in ("T1", "T2"):
    d = by_sys[by_sys.set == tset]
    if d.empty:
        continue
    for model in ("lcnn", "specrnet", "rawnet2", "aasist", "specrnet_both"):
        piv = d[d.model == model].pivot(index="cond", columns="system", values="eer").reindex(
            [c for c in KEY_CONDS if c in set(d.cond)])
        print(f"\n== {tset} / {model}")
        print(piv.to_string())
        md += [f"\n## {tset} / {model}\n", piv.to_markdown(), "\n"]

print("\n(3) short vs long clips — EER (%)")
md += ["\n# 짧은 클립(4초 미만, 0으로 채움)과 긴 클립 — EER (%)\n"]
if not short_df.empty:
    for tset in EVAL:
        dd = short_df[(short_df.set == tset) & short_df.model.isin(KEY_MODELS)]
        if dd.empty:
            continue
        piv = dd.pivot_table(index=["subset", "cond"], columns="model", values="eer", sort=False)[
            [m for m in KEY_MODELS if m in set(dd.model)]]
        n = dd.drop_duplicates("subset").set_index("subset")[["n_real", "n_fake"]]
        print(f"\n== {tset}   {n.to_dict('index')}")
        print(piv.to_string())
        md += [f"\n## {tset}  ({'; '.join(f'{k}: 진짜 {v.n_real}, 가짜 {v.n_fake}' for k, v in n.iterrows())})\n",
               piv.to_markdown(), "\n"]
(RESULTS / "e3_breakdown.md").write_text("\n".join(md), encoding="utf-8")
