"""E1-a. 원본 파일 헤더 전수 조사: 출처별 샘플레이트·형식·채널·길이.

raw_metadata.csv 의 모든 원본 파일(data/)의 헤더만 읽는다. 오디오 본문은 읽지 않는다.
출력: experiments/paper_cache/raw_headers.parquet (파일별), paper/results/e1_native_format.csv (출처별 요약)

실행: python paper/diag/e1_headers.py [--limit N]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import soundfile as sf

from common import CACHE, RESULTS, ROOT, norm, source_group


def info_chunk(paths: list[str]) -> list[tuple]:
    out = []
    for p in paths:
        try:
            i = sf.info(str(ROOT / norm(p)))
            out.append((i.samplerate, i.channels, i.format, i.subtype, i.frames))
        except Exception:
            out.append((0, 0, "ERR", "", 0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞에서 N개만")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "metadata" / "raw_metadata.csv", low_memory=False,
                     usecols=["file_path", "dataset", "label", "language", "tts_type"])
    if args.limit:
        df = df.sample(n=args.limit, random_state=0).reset_index(drop=True)
    paths = df.file_path.tolist()
    chunks = [paths[i:i + 2000] for i in range(0, len(paths), 2000)]

    t0 = time.time()
    rows: list[tuple] = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, res in enumerate(ex.map(info_chunk, chunks)):
            rows.extend(res)
            if k % 100 == 0:
                print(f"  {len(rows):>9,} / {len(paths):,}  ({time.time() - t0:.0f}s)", flush=True)
    h = pd.DataFrame(rows, columns=["sr", "channels", "format", "subtype", "frames"])
    df = pd.concat([df, h], axis=1)
    df["group"] = [source_group(r.dataset, r.label, r.language, r.tts_type) for r in df.itertuples()]
    df["dur_s"] = (df.frames / df.sr.where(df.sr > 0)).astype("float32")
    if not args.limit:
        df.to_parquet(CACHE / "raw_headers.parquet", index=False)

    def dist(s: pd.Series) -> str:
        vc = s.value_counts(normalize=True)
        return ", ".join(f"{k}: {v:.1%}" for k, v in vc.head(4).items())

    g = df.groupby("group")
    summ = pd.DataFrame({
        "label": g.label.first(),
        "files": g.size(),
        "sample_rate": g.sr.agg(dist),
        "format": g.format.agg(dist),
        "subtype": g.subtype.agg(dist),
        "channels": g.channels.agg(dist),
        "dur_median_s": g.dur_s.median().round(2),
        "unreadable": g.format.agg(lambda s: int((s == "ERR").sum())),
    }).sort_values(["label", "group"])
    out = RESULTS / ("e1_native_format.csv" if not args.limit else "e1_native_format_test.csv")
    summ.to_csv(out, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(summ.to_string())
    print(f"\n{len(df):,} files in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
