"""E1-b / E2 공용. 처리된 16kHz 음성에서 "내용과 무관한" 단순 특징을 뽑는다.

대상 파일
  - 평가셋 T1·T2·T3 전체
  - 학습 분할 C1·C2·C3·C_all(수정 전, 기존 체크포인트가 학습한 것)에서 각각 무작위 표본
특징 (파일 전체 기준)
  - 스칼라 11개: 길이, RMS, 피크, DC, 클리핑 비율, 완전한 0 샘플 비율,
                앞 무음, 뒤 무음, 무음 비율, 잡음 바닥(프레임 RMS 5%), 프레임 RMS 95%
  - LTAS 257개: Welch(nperseg=512, hop=256, Hann) 파워 스펙트럼의 dB 값 (모델 STFT 와 같은 해상도)
출력: experiments/paper_cache/features_index.parquet, features.npz

실행: python paper/diag/features.py [--limit N] [--per-train 40000]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch

from common import CACHE, EVAL, ROOT, SR, TRAIN, norm, source_group

SCALARS = ["dur_s", "rms_db", "peak_db", "dc", "clip_ratio", "zero_ratio",
           "lead_sil_s", "trail_sil_s", "sil_ratio", "floor_db", "p95_db"]
FRAME = 320          # 20 ms
SIL_DB = -50.0       # 이 값보다 작은 프레임을 무음으로 본다 (dBFS)


def feats_one(path: str) -> tuple[np.ndarray, np.ndarray]:
    x, sr = sf.read(str(ROOT / norm(path)), dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    n = len(x)
    if n < 512:
        x = np.pad(x, (0, 512 - n))
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.abs(x).max())
    nf = len(x) // FRAME
    fdb = 20 * np.log10(np.sqrt(np.mean(x[:nf * FRAME].reshape(nf, FRAME) ** 2, axis=1)) + 1e-9)
    active = fdb > SIL_DB
    if active.any():
        lead = float(np.argmax(active)) * FRAME / SR
        trail = float(np.argmax(active[::-1])) * FRAME / SR
    else:
        lead = trail = nf * FRAME / SR
    sc = np.array([
        n / SR,
        20 * np.log10(rms + 1e-9),
        20 * np.log10(peak + 1e-9),
        float(x.mean()),
        float(np.mean(np.abs(x) >= 0.999)),
        float(np.mean(x == 0)),
        lead, trail,
        float(1 - active.mean()),
        float(np.percentile(fdb, 5)),
        float(np.percentile(fdb, 95)),
    ], dtype=np.float32)
    _, p = welch(x, fs=SR, window="hann", nperseg=512, noverlap=256, detrend=False, scaling="spectrum")
    return sc, (10 * np.log10(p + 1e-14)).astype(np.float32)


def feats_chunk(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    sc = np.full((len(paths), len(SCALARS)), np.nan, dtype=np.float32)
    lt = np.full((len(paths), 257), np.nan, dtype=np.float32)
    for i, p in enumerate(paths):
        try:
            sc[i], lt[i] = feats_one(p)
        except Exception:
            pass
    return sc, lt


def build_index(per_train: int, limit: int) -> pd.DataFrame:
    cols = ["file_path", "dataset", "label", "language", "speaker_id", "tts_type"]
    parts = []
    for tag, f in EVAL.items():
        d = pd.read_csv(ROOT / "manifests" / f, usecols=cols)
        if limit:
            d = d.sample(n=min(limit, len(d)), random_state=0)
        d["tag"] = tag
        parts.append(d)
    for tag, f in TRAIN.items():
        d = pd.read_csv(ROOT / "manifests" / f, usecols=cols).drop_duplicates("file_path")
        k = limit or (per_train * 3 // 2 if tag == "C_all" else per_train)
        d = d.sample(n=min(k, len(d)), random_state=0)
        d["tag"] = tag
        parts.append(d)
    allrows = pd.concat(parts, ignore_index=True)
    allrows["file_path"] = allrows.file_path.map(norm)
    member = pd.crosstab(allrows.file_path, allrows.tag).astype(bool)
    base = allrows.drop(columns="tag").drop_duplicates("file_path").set_index("file_path")
    idx = base.join(member).reset_index()
    for t in list(EVAL) + list(TRAIN):
        if t not in idx:
            idx[t] = False
    idx["group"] = [source_group(r.dataset, r.label, r.language, r.tts_type) for r in idx.itertuples()]
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="시험용: 분할마다 N개만")
    ap.add_argument("--per-train", type=int, default=40_000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    idx = build_index(args.per_train, args.limit)
    print(f"files: {len(idx):,}  | " + "  ".join(f"{t}={int(idx[t].sum()):,}" for t in list(EVAL) + list(TRAIN)), flush=True)
    paths = idx.file_path.tolist()
    chunks = [paths[i:i + 500] for i in range(0, len(paths), 500)]
    t0 = time.time()
    sc_all, lt_all = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (sc, lt) in enumerate(ex.map(feats_chunk, chunks)):
            sc_all.append(sc)
            lt_all.append(lt)
            if k % 50 == 0:
                done = (k + 1) * 500
                print(f"  {min(done, len(paths)):>8,} / {len(paths):,}  ({time.time() - t0:.0f}s)", flush=True)
    sc, lt = np.concatenate(sc_all), np.concatenate(lt_all)
    bad = int(np.isnan(sc[:, 0]).sum())
    suffix = "_test" if args.limit else ""
    idx.to_parquet(CACHE / f"features_index{suffix}.parquet", index=False)
    np.savez(CACHE / f"features{suffix}.npz", scalars=sc, ltas=lt, scalar_names=np.array(SCALARS))
    print(f"done: {len(idx):,} files, unreadable {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
