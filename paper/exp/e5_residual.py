"""E5 준비. 규격 통일이 "내용과 무관한 단서"를 얼마나 없애는가를 신경망 없이 잰다.

1주차 E2 는 음량·무음·평균 스펙트럼만으로 같은 출처 평가의 EER 이 0.01~6.3 %임을 보였다.
여기서는 모델 입력과 같은 4초 클립에 규격 통일의 각 단계를 건 뒤 같은 특징을 다시 뽑는다.
단계를 걸수록 이 EER 이 50 %(우연)에 가까워져야 한다. 남는 만큼이 규격 통일로 지우지 못한 단서다.

  조건   raw          그대로
         band         대역 통과(60 Hz ~ 6.5 kHz)만
         band_level   대역 통과 + 음량 정규화
         harm         대역 통과 + 음량 정규화 + 백색 잡음 −60 dBFS (E5 의 규격 통일 조건)
         harm_-50     잡음만 −50 dBFS 로 키운 것 (잡음 수준의 영향)
         aug          무작위 규격 증강. 학습 표본에만 걸고 평가 표본은 그대로 둔다(E5 의 증강 조건과 같다).
                      증강이 규격 단서를 충분히 흔들면, 증강한 학습 표본으로 배운 분류기는 평가에서 맞히지 못한다
         aug_all      같은 증강에서 대역 모양·음량·소음 바닥을 **모든** 학습 표본에 건 것(확률 1).
                      aug 는 일부 표본을 그대로 두므로, 그 표본에 남은 단서의 영향을 가른다
  학습   v3 학습 조합(MKS, MK, MS, KS)에서 클래스당 1만 개
  평가   T1_S, T2_K, T3_M 전체

출력: paper/results/e5_residual_eer.csv, e5_residual_summary.md, e5_residual_single.csv
실행: python paper/exp/e5_residual.py [--workers 8] [--per-class 10000]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_train"))
sys.path.insert(0, str(ROOT / "paper" / "diag"))

from audio_conditions import FormatAugment, harmonize  # noqa: E402
from common import eer_fast  # noqa: E402

CACHE = ROOT / "experiments" / "paper_cache"
RESULTS = ROOT / "paper" / "results"
SR, N, FRAME = 16_000, 64_000, 320
COMBOS = ("MKS", "MK", "MS", "KS")
TESTS = {"T1": "T1_S", "T2": "T2_K", "T3": "T3_M"}
CONDS = {
    "raw": None,
    "band": {"rms_dbfs": None, "dither_dbfs": None},
    "band_level": {"dither_dbfs": None},
    "harm": {},
    "harm_-50": {"dither_dbfs": -50.0},
    "aug": ("format_aug", {}),
    "aug_all": ("format_aug", {"band": {"prob": 1.0}, "level": {"prob": 1.0}, "floor": {"prob": 1.0}}),
}
SCALARS = ["rms_db", "peak_db", "p95_db", "floor_db", "dyn_db", "sil_ratio", "zero_ratio", "dc"]


def feats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fdb = 20 * np.log10(np.sqrt(np.mean(x.reshape(-1, FRAME) ** 2, axis=1)) + 1e-9)
    floor, p95 = float(np.percentile(fdb, 5)), float(np.percentile(fdb, 95))
    sc = np.array([
        10 * np.log10(np.mean(x ** 2) + 1e-12), 20 * np.log10(np.abs(x).max() + 1e-9), p95, floor, p95 - floor,
        float(np.mean(fdb < -50.0)), float(np.mean(x == 0)), float(x.mean()),
    ], dtype=np.float32)
    _, p = welch(x, fs=SR, window="hann", nperseg=512, noverlap=256, detrend=False, scaling="spectrum")
    return sc, (10 * np.log10(p + 1e-14)).astype(np.float32)


def work(args: tuple[str, list[str], list[int], list[bool]]) -> tuple[np.ndarray, np.ndarray]:
    cond, paths, gids, is_train = args
    cfg = CONDS[cond]
    aug = FormatAugment(cfg[1]) if isinstance(cfg, tuple) else None
    sc = np.full((len(paths), len(SCALARS)), np.nan, dtype=np.float32)
    lt = np.full((len(paths), 257), np.nan, dtype=np.float32)
    for i, (p, gid, tr) in enumerate(zip(paths, gids, is_train)):
        try:
            x, _ = sf.read(str(ROOT / p), dtype="float32")
            if x.ndim > 1:
                x = x[:, 0]
            valid = min(len(x), N)
            x = x[(len(x) - N) // 2:][:N] if len(x) > N else np.pad(x, (0, N - len(x)))  # 평가와 같은 가운데 4초
            rng = np.random.default_rng([20261127, gid])
            if aug is not None:
                y = aug(x, rng, valid) if tr else x      # 증강은 학습 표본에만
            else:
                y = x if cfg is None else harmonize(x, cfg, rng, valid)
            sc[i], lt[i] = feats(y)
        except Exception:
            pass
    return sc, lt


def features_for(cond: str, idx: pd.DataFrame, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """조건 하나의 특징. 조건마다 따로 저장해 두고, 표본이 같으면 다시 계산하지 않는다."""
    cache = CACHE / f"e5_residual_{cond}.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["scalars"]) == len(idx):
            return z["scalars"], z["ltas"]
    paths = idx.file_path.tolist()
    is_train = idx[list(COMBOS)].any(axis=1).tolist()
    chunks = [(cond, paths[i:i + 400], list(range(i, min(i + 400, len(paths)))), is_train[i:i + 400])
              for i in range(0, len(paths), 400)]
    t0, sc_all, lt_all = time.time(), [], []
    with ProcessPoolExecutor(workers) as ex:
        for k, (sc, lt) in enumerate(ex.map(work, chunks)):
            sc_all.append(sc)
            lt_all.append(lt)
            if k % 50 == 0:
                print(f"  [{cond}] {min((k + 1) * 400, len(paths)):>7,} / {len(paths):,} ({time.time() - t0:.0f}s)", flush=True)
    S, L = np.concatenate(sc_all), np.concatenate(lt_all)
    np.savez(cache, scalars=S, ltas=L)
    return S, L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-class", type=int, default=10_000)
    ap.add_argument("--conds", nargs="+", default=list(CONDS), help="이 조건만 다시 계산하고 나머지는 기존 표를 둔다")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    warnings.filterwarnings("ignore")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cols = ["file_path", "label", "source", "system", "spk"]
    parts = []
    for c in COMBOS:
        d = pd.read_csv(ROOT / "manifests" / "v3" / c / "train.csv", usecols=cols)
        d = pd.concat([g.sample(n=min(args.per_class, len(g)), random_state=0) for _, g in d.groupby("label")])
        parts.append(d.assign(tag=c))
    for t, f in TESTS.items():
        parts.append(pd.read_csv(ROOT / "manifests" / "v3" / f"{f}.csv", usecols=cols).assign(tag=t))
    rows = pd.concat(parts, ignore_index=True)
    member = pd.crosstab(rows.file_path, rows.tag).astype(bool)
    idx = rows.drop(columns="tag").drop_duplicates("file_path").set_index("file_path").join(member).reset_index()
    print(f"files: {len(idx):,} | " + " ".join(f"{t}={int(idx[t].sum()):,}" for t in (*COMBOS, *TESTS)), flush=True)

    idx.to_parquet(CACHE / "e5_residual_index.parquet", index=False)
    old_cache = CACHE / "e5_residual_feats.npz"   # 이전 형식(조건을 한 파일에 모은 것)이 있으면 나눠 둔다
    if old_cache.exists():
        z = np.load(old_cache)
        if len(z["scalars"]) == len(idx):
            for j, c in enumerate(list(CONDS)[:z["scalars"].shape[1]]):
                if not (CACHE / f"e5_residual_{c}.npz").exists():
                    np.savez(CACHE / f"e5_residual_{c}.npz", scalars=z["scalars"][:, j], ltas=z["ltas"][:, j])
    conds = [c for c in CONDS if c in args.conds]
    per = [features_for(c, idx, args.workers) for c in conds]
    S, L = np.stack([p[0] for p in per], axis=1), np.stack([p[1] for p in per], axis=1)
    ok = ~np.isnan(S[:, 0, 0])
    print(f"unreadable: {int((~ok).sum())}")
    y = (idx.label == "real").to_numpy().astype(int)
    freq = np.linspace(0, 8000, 257)

    def feature_sets(j: int) -> dict[str, np.ndarray]:
        s, lt = S[:, j], L[:, j]
        shape = lt - lt.mean(axis=1, keepdims=True)  # 전체 음량을 뺀 스펙트럼 모양
        lo = freq < 6000
        return {
            "level (rms, peak, p95)": s[:, :3],
            "floor/zeros": s[:, 3:7],
            "scalars (8)": s,
            "LTAS shape < 6 kHz": lt[:, lo] - lt[:, lo].mean(axis=1, keepdims=True),
            "LTAS >= 7 kHz vs below": lt[:, freq >= 7000] - lt[:, freq < 7000].mean(axis=1, keepdims=True),
            "LTAS shape (257)": shape,
            "everything": np.hstack([s, shape]),
        }

    res, single = [], []
    for j, cond in enumerate(conds):
        for name, X in feature_sets(j).items():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=-200.0)
            kinds = ["hgb"] if name in ("scalars (8)", "LTAS shape (257)", "everything", "LTAS shape < 6 kHz") else ["logreg"]
            for kind in kinds:
                for c in COMBOS:
                    tr = idx[c].to_numpy() & ok
                    clf = (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced",
                                                          random_state=0) if kind == "hgb" else
                           make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")))
                    clf.fit(X[tr], y[tr])
                    for t in TESTS:
                        te = idx[t].to_numpy() & ok
                        s = clf.predict_proba(X[te])[:, 1]
                        res.append({"cond": cond, "features": name, "model": kind, "train": c, "test": t,
                                    "eer": 100 * eer_fast(y[te], s),
                                    "real_kept@0.5": 100 * float((s[y[te] == 1] >= 0.5).mean()),
                                    "fake_kept@0.5": 100 * float((s[y[te] == 0] < 0.5).mean())})
            print(f"done: {cond} / {name}", flush=True)
        # 숫자 하나를 그대로 점수로 썼을 때 (학습 없음): 방향과 EER
        for t in (*COMBOS, *TESTS):
            m = idx[t].to_numpy() & ok
            for k, sname in enumerate(SCALARS):
                e = 100 * eer_fast(y[m], S[m, j, k])
                single.append({"cond": cond, "set": t, "feature": sname, "eer": min(e, 100 - e),
                               "higher_is": "real" if e < 50 else "fake"})

    out, single = pd.DataFrame(res), pd.DataFrame(single)
    for frame, fname in ((out, "e5_residual_eer.csv"), (single, "e5_residual_single.csv")):
        if (RESULTS / fname).exists():      # 다시 계산하지 않은 조건은 기존 표에서 가져온다
            old = pd.read_csv(RESULTS / fname)
            frame = pd.concat([old[~old.cond.isin(conds)], frame], ignore_index=True)
        frame["cond"] = pd.Categorical(frame.cond, categories=list(CONDS), ordered=True)
        frame = frame.sort_values("cond", kind="stable")
        frame.round(3).to_csv(RESULTS / fname, index=False, encoding="utf-8-sig")
        if fname == "e5_residual_eer.csv":
            out = frame
    out["col"] = out.train + "→" + out.test
    order = [f"{c}→{t}" for c in COMBOS for t in TESTS]
    piv = out.pivot_table(index=["features", "model", "cond"], columns="col", values="eer", sort=False)[order].round(1)
    print("\nEER (%) — 행: 특징 / 분류기 / 조건, 열: 학습 조합 → 평가셋")
    print(piv.to_string())
    (RESULTS / "e5_residual_summary.md").write_text(
        "# 규격 통일 단계별 단순 특징 기준선 — EER (%)\n\n"
        "열: 학습 조합 → 평가셋. 50 %에 가까울수록 그 특징으로는 구분되지 않는다. 50 %를 넘으면 반대로 맞힌다.\n\n"
        + piv.to_markdown() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
