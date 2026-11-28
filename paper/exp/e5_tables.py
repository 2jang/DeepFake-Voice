"""E5 의 표를 만든다. eval_e5.py 의 출력(e5_eval*.csv, e5_by_group*.csv, e5_natural_sr*.csv)과 학습 로그를 읽는다.

  표 A  학습 조합 × 조건: 검증 EER(본 합성기)과, 평가셋마다 진짜를 진짜로 / 가짜를 가짜로 판정한 비율(문턱값 0.5), EER
  표 B  같은 것을 검증셋에서 정한 문턱값으로
  표 C  합성기 계열별·화자별로 진짜로 판정한 비율
  표 D  섭동별로 진짜를 진짜로 / 가짜를 가짜로 판정한 비율
  표 E  자연 실험(같은 화자의 진짜 음성, 원본 샘플레이트가 다름). 표 E2 는 같은 것을 책별로 나눈 것
  표 F  에포크별 검증 EER
  표 G  같은 합성기 계열이 두 출처에 있는 경우(MeloTTS·OpenVoice, XTTS)의 판정
  표 H  검증셋(본 합성기)을 짝(M, K, S)별로 나눈 EER 과 판정 비율
  표 I  T3_M 의 가짜(모두 MLAAD)를 언어로 나눈 판정. 같은 출처·같은 계열 안에서 언어만 다른 경우를 본다

표 E2, H, I 는 표본 단위 점수(experiments/e5/scores)와 manifest 를 읽는다. 없으면 그 표를 건너뛴다.

시드가 여럿이면 평균 ± 표준편차를 적는다. 하나면 값(과 EER 의 95% 구간)을 적는다.
평가셋의 짝이 학습 조합에 없으면 출처 밖 평가다(MK → T1, MS → T2, KS → T3). 표에서 † 로 표시한다.

실행: python paper/exp/e5_tables.py [--tag pilot] [--out e5_tables.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper" / "diag"))
from common import eer_fast  # noqa: E402

E5 = ROOT / "experiments" / "e5"
RESULTS = ROOT / "paper" / "results"
COND = {"raw": "그대로", "harm": "규격 통일", "aug": "증강(확률)", "aug_all": "증강(모든 표본)"}
COMBOS = ["MKS", "MK", "MS", "KS", "M", "K"]
TESTS = {"T1": ("T1_S", "S"), "T2": ("T2_K", "K"), "T3": ("T3_M", "M")}
PERT = {"clean": "섭동 없음", "soxr_1pass_q16": "대역 끝 감쇠 1회", "lp_7000_q16": "7kHz 저역통과", "noise_-60dB": "잡음 −60 dBFS",
        "noise_hi7k": "7kHz 위 잡음", "gain_-20dB": "음량 −20 dB", "mp3_64k": "MP3 64k", "zeros_dither": "디지털 무음 제거"}
SYSTEM = {"melo_openvoice": "MeloTTS·OpenVoice", "seedvc": "SeedVC", "xtts": "XTTS", "minimax_speech_02": "MiniMax Speech-02"}
PAIRS = {"M": "M 짝 (M-AILABS·MLAAD)", "K": "K 짝 (AI Hub·KoAAD)", "S": "S 짝 (CommonVoice·SpeechFake)"}


def agg(v: pd.Series, digits: int = 1) -> str:
    v = v.dropna()
    if len(v) == 0:
        return "—"
    if len(v) == 1:
        return f"{v.iloc[0]:.{digits}f}"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"


def outside(combo: str, test: str) -> str:
    return "†" if TESTS[test][1] not in combo else ""


def order(df: pd.DataFrame) -> list[tuple]:
    keys = df[["model", "combo", "condition"]].drop_duplicates()
    keys["_c"] = keys.combo.map({c: i for i, c in enumerate(COMBOS)})
    keys["_k"] = keys.condition.map({c: i for i, c in enumerate(COND)})
    return [tuple(r) for r in keys.sort_values(["model", "_c", "_k"])[["model", "combo", "condition"]].itertuples(index=False)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="eval_e5.py 의 --out-tag")
    ap.add_argument("--out", default="", help="쓸 파일 이름(paper/results 아래). 비우면 e5_tables{_tag}.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    tag = f"_{args.tag}" if args.tag else ""
    ev = pd.read_csv(RESULTS / f"e5_eval{tag}.csv")
    grp = pd.read_csv(RESULTS / f"e5_by_group{tag}.csv")
    nat = pd.read_csv(RESULTS / f"e5_natural_sr{tag}.csv")
    clean = ev[ev.cond == "clean"]
    keys = order(ev)
    seeds = ev.groupby(["model", "combo", "condition"]).seed.nunique()
    md: list[str] = [f"# E5 표 ({'tag ' + args.tag if args.tag else '전체'})\n",
                     f"실험 {ev.experiment.nunique()}개. 시드 수: {sorted(seeds.unique().tolist())}. "
                     "†는 출처 밖 평가(평가셋의 짝이 학습 조합에 없다). 점수는 두 로짓의 차이고, 문턱값 0.5는 차 0이다.\n"]

    def sel(d: pd.DataFrame, k: tuple) -> pd.DataFrame:
        return d[(d.model == k[0]) & (d.combo == k[1]) & (d.condition == k[2])]

    # 표 A, B
    for name, rcol, fcol, title in (("A", "real_kept@0.5", "fake_kept@0.5", "문턱값 0.5"),
                                    ("B", "real_kept@dev", "fake_kept@dev", "검증셋에서 정한 문턱값")):
        md += [f"\n## 표 {name}. 진짜를 진짜로 / 가짜를 가짜로 판정한 비율 (%), {title}\n",
               "| 모델 | 학습 조합 | 조건 | 검증 EER | " + " | ".join(f"{TESTS[t][0]}: 진짜 / 가짜 | {TESTS[t][0]} EER" for t in TESTS) + " |",
               "|---|---|---|---:|" + "---:|---:|" * len(TESTS)]
        for k in keys:
            d = sel(clean, k)
            cells = []
            for t in TESTS:
                dt = d[d.test == t]
                mark = outside(k[1], t)
                eer = agg(dt.eer) if len(dt) != 1 else f"{dt.eer.iloc[0]:.1f} [{dt.eer_lo.iloc[0]:.1f}, {dt.eer_hi.iloc[0]:.1f}]"
                cells += [f"{mark}{agg(dt[rcol])} / {agg(dt[fcol])}", eer]
            dev_eer = agg(d.drop_duplicates("experiment").dev_eer, 2)
            md.append(f"| {k[0]} | {k[1]} | {COND[k[2]]} | {dev_eer} | " + " | ".join(cells) + " |")

    # 표 C: 계열별·화자별
    md += ["\n## 표 C. 묶음별로 진짜로 판정한 비율 (%), 문턱값 0.5\n",
           "가짜는 0, 진짜는 100이 정답이다. 범위는 묶음(합성기 계열 또는 화자)별 값의 최소~최대다.\n",
           "| 모델 | 학습 조합 | 조건 | T1 MeloTTS·OpenVoice | T1 SeedVC | T1 진짜 | T2 XTTS | T2 진짜 (화자 범위) | T3 가짜 (계열 범위) | T3 진짜 (화자 범위) |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    def one(d: pd.DataFrame, test: str, group: str) -> str:
        return agg(d[(d.test == test) & (d.group == group)]["judged_real@0.5"])

    def rng(d: pd.DataFrame, test: str, label: str) -> str:
        v = d[(d.test == test) & (d.label == label)].groupby("group")["judged_real@0.5"].mean()
        return "—" if v.empty else (f"{v.min():.1f}" if v.min() == v.max() else f"{v.min():.1f}~{v.max():.1f}")

    for k in keys:
        d = sel(grp, k)
        t1_real = agg(d[(d.test == "T1") & (d.label == "real")].groupby("experiment").apply(
            lambda g: np.average(g["judged_real@0.5"], weights=g.n), include_groups=False))
        md.append(f"| {k[0]} | {k[1]} | {COND[k[2]]} | {one(d, 'T1', 'sfmd:melo_openvoice')} | {one(d, 'T1', 'sfmd:seedvc')} | {t1_real} | "
                  f"{one(d, 'T2', 'koaad:xtts')} | {rng(d, 'T2', 'real')} | {rng(d, 'T3', 'fake')} | {rng(d, 'T3', 'real')} |")

    # 표 G: 같은 합성기 계열이 두 출처에 있는 경우
    md += ["\n## 표 G. 같은 합성기 계열, 다른 출처: 가짜를 진짜로 판정한 비율 (%), 문턱값 0.5\n",
           "두 계열 모두 어느 학습 조합에도 없다. 0이 정답이다. 출처에 따라 원본 규격이 다르다(SpeechFake 16kHz, KoAAD 24kHz, MLAAD 22.05kHz).\n",
           "| 모델 | 학습 조합 | 조건 | MeloTTS·OpenVoice: SpeechFake (T1) | MeloTTS·OpenVoice: MLAAD (T3) | XTTS: KoAAD (T2) | XTTS: MLAAD (T3) |",
           "|---|---|---|---:|---:|---:|---:|"]
    for k in keys:
        d = sel(grp, k)
        md.append(f"| {k[0]} | {k[1]} | {COND[k[2]]} | {one(d, 'T1', 'sfmd:melo_openvoice')} | {one(d, 'T3', 'mlaad:melo_openvoice')} | "
                  f"{one(d, 'T2', 'koaad:xtts')} | {one(d, 'T3', 'mlaad:xtts')} |")

    # 표 D: 섭동
    conds = [c for c in PERT if c in set(ev.cond)]
    md += ["\n## 표 D. 섭동을 건 뒤 진짜를 진짜로 / 가짜를 가짜로 판정한 비율 (%), 문턱값 0.5\n",
           "섭동은 진짜와 가짜에 똑같이 건다.\n"]
    for t in TESTS:
        md += [f"\n**{TESTS[t][0]}**\n", "| 모델 | 학습 조합 | 조건 | " + " | ".join(PERT[c] for c in conds) + " |", "|---|---|---|" + "---:|" * len(conds)]
        for k in keys:
            d = sel(ev, k)
            d = d[d.test == t]
            cells = [f"{d[d.cond == c]['real_kept@0.5'].mean():.0f} / {d[d.cond == c]['fake_kept@0.5'].mean():.0f}" for c in conds]
            md.append(f"| {k[0]} | {outside(k[1], t)}{k[1]} | {COND[k[2]]} | " + " | ".join(cells) + " |")

    # 표 E: 자연 실험
    srs = sorted(nat.native_sr.unique())
    md += ["\n## 표 E. 자연 실험: probe 화자의 진짜 음성을 진짜로 판정한 비율 (%), 문턱값 0.5\n",
           "| 모델 | 학습 조합 | 조건 | " + " | ".join(f"원본 {s / 1000:g}kHz" for s in srs) + " | 최대 차 |", "|---|---|---|" + "---:|" * (len(srs) + 1)]
    for k in keys:
        d = sel(nat, k)
        vals = [d[d.native_sr == s]["judged_real@0.5"] for s in srs]
        spread = max(v.mean() for v in vals) - min(v.mean() for v in vals)
        md.append(f"| {k[0]} | {k[1]} | {COND[k[2]]} | " + " | ".join(agg(v) for v in vals) + f" | {spread:.1f} |")

    # 표 E2: 자연 실험을 책(녹음 묶음)별로. 원본 샘플레이트는 책에 따라 갈리므로 둘을 나눠 본다
    probe_csv = E5 / "scores" / "P_natural_sr_sample.csv"
    if probe_csv.exists():
        probe = pd.read_csv(probe_csv, usecols=["file_path", "original_sr"])
        probe["book"] = probe.file_path.str.extract(r"/([^/]+?)_\d+_f\d+\.wav$")[0]
        cells_of = probe.groupby(["book", "original_sr"]).indices  # (책, 샘플레이트) → 행 번호
        cols = sorted(cells_of, key=lambda c: (c[1], c[0]))
        md += ["\n## 표 E2. 자연 실험을 책별로: 진짜로 판정한 비율 (%), 문턱값 0.5\n",
               "probe 화자의 원본 샘플레이트는 책에 따라 갈린다. 같은 책에 두 샘플레이트가 있는 칸끼리 비교해야 샘플레이트만의 차이다.\n",
               "| 모델 | 학습 조합 | 조건 | " + " | ".join(f"{b} {sr / 1000:g}kHz (n={len(cells_of[(b, sr)])})" for b, sr in cols) + " |",
               "|---|---|---|" + "---:|" * len(cols)]
        exps = ev.drop_duplicates("experiment").set_index("experiment")
        for k in keys:
            vals: dict[tuple, list[float]] = {c: [] for c in cols}
            for name in exps[(exps.model == k[0]) & (exps.combo == k[1]) & (exps.condition == k[2])].index:
                f = E5 / "scores" / f"{name}__P__clean.npz"
                if not f.exists():
                    continue
                with np.load(f) as z:
                    s = z["logit"]
                for c in cols:
                    vals[c].append(100 * float((s[cells_of[c]] >= 0).mean()))
            md.append(f"| {k[0]} | {k[1]} | {COND[k[2]]} | " + " | ".join(agg(pd.Series(vals[c], dtype=float)) for c in cols) + " |")

    # 표 F: 학습 곡선. 에포크 수가 다른 실험이 섞이면 가장 긴 것에 열을 맞춘다
    curves = []
    for name in ev.drop_duplicates("experiment").sort_values(["model", "combo", "condition", "seed"]).experiment:
        logf, resf = E5 / "logs" / f"{name}.jsonl", E5 / "results" / f"{name}.json"
        if not (logf.exists() and resf.exists()):
            continue
        ep = [json.loads(l) for l in logf.read_text(encoding="utf-8").splitlines() if l.strip()]
        curves.append((name, ep, json.loads(resf.read_text(encoding="utf-8"))["best_epoch"]))
    n_ep = max([10] + [len(ep) for _, ep, _ in curves])
    md += ["\n## 표 F. 에포크별 검증 EER (%)\n", "굵은 칸이 고른 에포크다. 마지막 열은 에포크당 학습 시간의 중앙값이다.\n",
           "| 실험 | " + " | ".join(str(i) for i in range(1, n_ep + 1)) + " | 고른 에포크 | 에포크당(초) |", "|---|" + "---:|" * (n_ep + 2)]
    for name, ep, best in curves:
        cells = [f"**{100 * e['eer']:.2f}**" if i + 1 == best else f"{100 * e['eer']:.2f}" for i, e in enumerate(ep)]
        cells += ["—"] * (n_ep - len(cells))
        md.append(f"| {name} | " + " | ".join(cells) + f" | {best} | {np.median([e['train_sec'] for e in ep]):.0f} |")

    # 표 H, I: 표본 단위 점수와 manifest 를 같은 순서로 읽는다. 실험의 설정에 적힌 manifest 를 쓴다
    exps = ev.drop_duplicates("experiment").set_index("experiment")
    manifests: dict[Path, pd.DataFrame] = {}

    def names(k: tuple) -> list[str]:
        return list(exps[(exps.model == k[0]) & (exps.combo == k[1]) & (exps.condition == k[2])].index)

    def load(name: str, part: str) -> tuple[pd.DataFrame, np.ndarray] | None:
        resf, scf = E5 / "results" / f"{name}.json", E5 / "scores" / f"{name}__{part}__clean.npz"
        if not (resf.exists() and scf.exists()):
            return None
        data = json.loads(resf.read_text(encoding="utf-8"))["config"]["data"]
        path = ROOT / (data["dev_manifest"] if part == "dev" else data["eval_manifests"][part])
        if not path.exists():
            return None
        if path not in manifests:
            manifests[path] = pd.read_csv(path, usecols=["label", "language", "pair", "system"])
        with np.load(scf) as z:
            s = z["logit"]
        return (manifests[path], s) if len(manifests[path]) == len(s) else None

    def series(v: list[float]) -> pd.Series:
        return pd.Series(v, dtype=float)

    # 표 H: 검증셋을 짝별로
    rows = []
    for k in keys:
        whole: list[float] = []
        vals = {p: {"eer": [], "real": [], "fake": []} for p in PAIRS}
        for name in names(k):
            got = load(name, "dev")
            if got is None:
                continue
            man, s = got
            y = (man.label == "real").to_numpy().astype(int)
            whole.append(100 * eer_fast(y, s))
            for p in PAIRS:
                m = (man.pair == p).to_numpy()
                if not m.any() or y[m].min() == y[m].max():
                    continue
                vals[p]["eer"].append(100 * eer_fast(y[m], s[m]))
                vals[p]["real"].append(100 * float((s[m & (y == 1)] >= 0).mean()))
                vals[p]["fake"].append(100 * float((s[m & (y == 0)] < 0).mean()))
        if not whole:
            continue
        cells = []
        for p in PAIRS:
            v = vals[p]
            cells += [agg(series(v["eer"]), 2), f"{agg(series(v['real']))} / {agg(series(v['fake']))}" if v["eer"] else "—"]
        rows.append(f"| {k[0]} | {k[1]} | {COND[k[2]]} | {agg(series(whole), 2)} | " + " | ".join(cells) + " |")
    if rows:
        md += ["\n## 표 H. 검증셋을 짝별로: EER (%)과 진짜를 진짜로 / 가짜를 가짜로 판정한 비율 (%), 문턱값 0.5\n",
               "검증셋은 학습에서 본 합성기, 처음 보는 화자다. 짝이 학습 조합에 없으면 검증셋에도 없다(—). S 짝의 진짜는 211개뿐이다.\n",
               "| 모델 | 학습 조합 | 조건 | 전체 EER | " + " | ".join(f"{PAIRS[p]} EER | {p}: 진짜 / 가짜" for p in PAIRS) + " |",
               "|---|---|---|---:|" + "---:|---:|" * len(PAIRS)] + rows

    # 표 I: T3_M 의 가짜를 언어로. 가짜는 모두 MLAAD 라 출처와 규격 경로가 같다
    rows, head = [], None
    for k in keys:
        vals: dict[str, list[float]] = {}
        for name in names(k):
            got = load(name, "T3")
            if got is None:
                continue
            man, s = got
            fake = (man.label == "fake").to_numpy()
            ko = (man.language == "ko").to_numpy()
            if not (fake & ko).any():
                continue
            shared = man.language.isin(set(man.language[~fake])).to_numpy()   # 평가셋의 진짜에 있는 언어
            fam_id = man.system[fake & ko].value_counts().index[0]            # 한국어 클립이 가장 많은 계열
            fam = (man.system == fam_id).to_numpy()
            masks = {"진짜와 같은 언어": fake & shared, "그 밖의 언어": fake & ~shared & ~ko, "한국어": fake & ko,
                     f"{SYSTEM.get(fam_id, fam_id)}: 한국어": fake & fam & ko, f"{SYSTEM.get(fam_id, fam_id)}: 그 밖의 언어": fake & fam & ~ko}
            head = head or [f"{c} (n={int(m.sum()):,})" for c, m in masks.items()]
            for c, m in masks.items():
                vals.setdefault(c, []).append(100 * float((s[m] >= 0).mean()))
        if vals:
            rows.append(f"| {k[0]} | {outside(k[1], 'T3')}{k[1]} | {COND[k[2]]} | " + " | ".join(agg(series(v)) for v in vals.values()) + " |")
    if rows:
        md += ["\n## 표 I. T3_M의 가짜를 언어로 나눈 것: 가짜를 진짜로 판정한 비율 (%), 문턱값 0.5\n",
               "0이 정답이다. 가짜는 모두 같은 출처(MLAAD)다. '진짜와 같은 언어'는 T3_M의 진짜(M-AILABS)에 있는 언어다. "
               "마지막 두 열은 한국어 클립이 가장 많은 계열 하나를 한국어와 그 밖의 언어로 나눈 것이다.\n",
               "| 모델 | 학습 조합 | 조건 | " + " | ".join(head) + " |", "|---|---|---|" + "---:|" * len(head)] + rows

    out = RESULTS / (args.out or f"e5_tables{tag}.md")
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
