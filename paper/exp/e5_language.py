"""T3_M 의 가짜(모두 MLAAD)에서 언어에 따라 판정이 달라지는가. 합성기 계열을 고정하고 본다.

3주차에는 한국어 클립 138개를 다른 언어 전체와 견줬다(e5_tables.md 의 표 I). 계열이 섞여 있었고,
문턱값 0.5 와 가중치 하나로 본 값이었다. 여기서는
  표 1  한국어 클립이 가장 많은 계열 하나 안에서 언어별 판정 비율. 그 계열의 세부 모델(tts_type)을 맞춘 줄도 둔다
  표 2  계열을 고정한 언어 효과: 같은 계열 안에서 언어 L 과 그 밖의 언어의 판정 비율 차를 계열에 걸쳐 평균(95% 구간)
  표 3  그 효과가 학습 조합에서 그 언어의 진짜 비율을 따르는가(언어에 걸친 순위 상관)
를 낸다.

판정은 에포크마다 그 에포크의 검증셋에서 정한 문턱값으로 하고, 마지막 5에포크의 가중치를 평균한다.
클립마다 "다섯 가중치 가운데 진짜로 판정한 비율"을 값으로 쓴다. 점수는 e5_epoch_curve.py 가 만든 것이다.

출력: paper/results/e5_language.csv, e5_language.md.  GPU 를 쓰지 않는다.
실행: python paper/exp/e5_language.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_epoch_curve as ec  # noqa: E402  (점수 위치, 이름표)
import eval_e5 as ev  # noqa: E402

LAST = 5
MIN_CELL = 10       # 계열 안에서 언어 L 과 그 밖의 언어가 각각 이만큼은 있어야 비교한다
LANGS = ["ko", "en", "es", "de", "fr", "it", "pl", "ru", "zh-cn", "vi", "hi", "nl"]
LANG_NAME = {"ko": "한국어", "en": "영어", "es": "스페인어", "de": "독일어", "fr": "프랑스어", "it": "이탈리아어", "pl": "폴란드어",
             "ru": "러시아어", "zh-cn": "중국어", "vi": "베트남어", "hi": "힌디어", "nl": "네덜란드어"}


def judged_real(name: str, y_dev: np.ndarray) -> np.ndarray | None:
    """T3_M 의 클립마다, 마지막 LAST 에포크 가운데 진짜로 판정한 비율(0~1). 문턱값은 에포크마다 검증셋에서 정한다."""
    eps = sorted(int(p.name.split("__ep")[1][:3]) for p in ec.OUT.glob(f"{name}__ep*__T3.npz"))[-LAST:]
    if len(eps) < LAST:
        return None
    votes = []
    for e in eps:
        with np.load(ec.OUT / f"{name}__ep{e:03d}__dev.npz") as z:
            thr = ev.eer_threshold(y_dev, z["logit"])
        with np.load(ec.OUT / f"{name}__ep{e:03d}__T3.npz") as z:
            votes.append(z["logit"] >= thr)
    return np.mean(votes, axis=0)


def within_family(v: np.ndarray, fake: pd.DataFrame, lang: str, rng: np.random.Generator, n_boot: int):
    """계열을 고정한 언어 효과(%p): 계열마다 (언어 L 의 평균 − 그 밖의 언어의 평균)을 내고 조화 가중으로 평균한다."""
    cells = []
    for _, g in fake.groupby("system"):
        a, b = v[g.row[g.language == lang].to_numpy()], v[g.row[g.language != lang].to_numpy()]
        if len(a) >= MIN_CELL and len(b) >= MIN_CELL:
            cells.append((a, b))
    if not cells:
        return None
    w = np.array([1 / (1 / len(a) + 1 / len(b)) for a, b in cells])
    est = float(np.sum(w * np.array([a.mean() - b.mean() for a, b in cells])) / w.sum())
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = np.sum(w * np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for a, b in cells])) / w.sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * est, 100 * lo, 100 * hi, len(cells), int(sum(len(a) for a, _ in cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)

    t3 = pd.read_csv(ec.ROOT / ev.TESTS["T3"])
    fake = t3[t3.label == "fake"].reset_index().rename(columns={"index": "row"})
    fam = fake[fake.language == "ko"].system.value_counts().index[0]      # 한국어 클립이 가장 많은 계열
    fm = fake[fake.system == fam]
    variant = fm[fm.language == "ko"].tts_type.value_counts().index[0]    # 그 계열에서 한국어 클립의 세부 모델
    fam_langs = [lang for lang, n in fm.language.value_counts().items() if n >= MIN_CELL]

    names = sorted({p.name.split("__ep")[0] for p in ec.OUT.glob("*__ep*__T3.npz")}, key=lambda n: ec.label_of(n)[0])
    rows, t1, t2, t3rows = [], [], [], []
    prior_cache: dict[str, pd.Series] = {}
    for name in names:
        summary = ec.summary_of(name)
        y_dev = (pd.read_csv(ec.manifest_of(summary, "dev"), usecols=["label"]).label == "real").to_numpy().astype(int)
        v = judged_real(name, y_dev)
        if v is None:
            continue
        label = ec.label_of(name)[1]
        # 표 1
        cells, cells_v = [], []
        for lang in fam_langs:
            a = v[fm.row[fm.language == lang].to_numpy()]
            b = v[fm.row[(fm.language == lang) & (fm.tts_type == variant)].to_numpy()]
            cells.append(f"{100 * a.mean():.1f}")
            cells_v.append(f"{100 * b.mean():.1f}" if len(b) >= MIN_CELL else "—")
            rows.append({"experiment": name, "table": "family", "language": lang, "n": len(a), "judged_real": 100 * a.mean(),
                         "n_same_variant": len(b), "judged_real_same_variant": 100 * b.mean() if len(b) else np.nan})
        t1.append(f"| {label} | " + " | ".join(cells) + " | " + " | ".join(cells_v) + " |")
        # 표 2
        eff, cells = {}, []
        for lang in LANGS:
            r = within_family(v, fake, lang, rng, args.boot)
            if r is None:
                cells.append("—")
                continue
            eff[lang] = r[0]
            cells.append(f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]")
            rows.append({"experiment": name, "table": "within_family", "language": lang, "n": r[4], "effect_pp": r[0], "lo": r[1], "hi": r[2], "families": r[3]})
        t2.append(f"| {label} | " + " | ".join(cells) + " |")
        # 표 3: 학습에서 그 언어의 진짜 비율
        train_path = summary["config"]["data"]["train_manifest"]
        if train_path not in prior_cache:
            tr = pd.read_csv(ec.ROOT / train_path, usecols=["label", "language"])
            prior_cache[train_path] = tr.groupby("language").label.apply(lambda s: float((s == "real").mean()))
        p = prior_cache[train_path]
        ls = [lang for lang in LANGS if lang in eff]
        x, yv = [p.get(lang, 0.0) for lang in ls], [eff[lang] for lang in ls]
        rho, pv = spearmanr(x, yv) if len(set(yv)) > 1 else (np.nan, np.nan)
        t3rows.append(f"| {label} | {len(ls)} | {rho:+.2f} | {pv:.2f} | {100 * p.get('ko', 0.0):.1f} | {eff.get('ko', np.nan):+.1f} | {100 * p.get('en', 0.0):.1f} | {eff.get('en', np.nan):+.1f} |")
        rows.append({"experiment": name, "table": "prior_rank_corr", "language": "", "n": len(ls), "rho": rho, "p": pv})

    pd.DataFrame(rows).round(4).to_csv(ev.RESULTS / "e5_language.csv", index=False, encoding="utf-8-sig")
    n_of = {lang: int((fm.language == lang).sum()) for lang in fam_langs}
    nv_of = {lang: int(((fm.language == lang) & (fm.tts_type == variant)).sum()) for lang in fam_langs}
    fam_title = fam
    md = ["# E5 언어 점검 표\n",
          f"T3_M 의 가짜 {len(fake):,}개(모두 MLAAD)를 쓴다. 칸은 가짜를 진짜로 판정한 비율(%)이고 0 이 정답이다.",
          f"판정은 에포크마다 검증셋에서 정한 문턱값으로 하고, 마지막 {LAST}에포크의 가중치를 평균했다.\n",
          f"\n## 표 1. 한 계열 안에서 언어별 ({fam_title})\n",
          f"한국어 클립이 가장 많은 계열이다. 뒤의 열들은 세부 모델을 한국어 클립과 같은 것({variant})으로 맞춘 값이다.\n",
          "| 모델 | " + " | ".join(f"{LANG_NAME.get(lang, lang)} (n={n_of[lang]})" for lang in fam_langs) + " | "
          + " | ".join(f"{LANG_NAME.get(lang, lang)}, 같은 세부 모델 (n={nv_of[lang]})" for lang in fam_langs) + " |",
          "|---|" + "---:|" * (2 * len(fam_langs))] + t1
    md += ["\n## 표 2. 계열을 고정한 언어 효과 (%p)\n",
           "같은 계열 안에서 그 언어의 클립과 그 밖의 언어의 클립을 견준 차다. 양수면 그 언어의 가짜를 더 자주 진짜로 판정한다. 괄호는 95% 구간이다.",
           f"계열 안에 그 언어와 그 밖의 언어가 각각 {MIN_CELL}개 이상 있는 계열만 쓴다.\n",
           "| 모델 | " + " | ".join(LANG_NAME[lang] for lang in LANGS) + " |", "|---|" + "---:|" * len(LANGS)] + t2
    md += ["\n## 표 3. 언어 효과는 학습의 언어 구성을 따르는가\n",
           "표 2 의 언어 효과와, 학습 조합에서 그 언어의 진짜 비율 사이의 순위 상관이다. 따른다면 양의 상관이 나와야 한다.\n",
           "| 모델 | 언어 수 | 순위 상관 | p | 학습의 한국어 가운데 진짜 (%) | 한국어 효과 (%p) | 학습의 영어 가운데 진짜 (%) | 영어 효과 (%p) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"] + t3rows
    out = ev.RESULTS / "e5_language.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
