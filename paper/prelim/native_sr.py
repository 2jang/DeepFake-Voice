"""출처·라벨별 원본 샘플레이트 표본 조사 (각 150개, 파일 헤더만 읽음).

실행: python paper/prelim/native_sr.py   (저장소 루트에서, data/ 원본 필요)
"""
from collections import Counter
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "metadata" / "raw_metadata.csv", low_memory=False,
                 usecols=["file_path", "dataset", "label", "language", "tts_type"])


def group(r) -> str:
    if r.dataset == "mlaad":
        return "mlaad fake (ko)" if r.language == "ko" else "mlaad fake (non-ko)"
    if r.dataset == "koaad":
        return f"koaad {r.label} {r.tts_type if r.label == 'fake' else '(aihub)'}"
    if r.dataset == "speechfake-md":
        return f"speechfake fake {r.tts_type}"
    return f"{r.dataset} {r.label}"


df["g"] = [group(r) for r in df.itertuples()]
for g, d in df.groupby("g"):
    rates, exts, fail = Counter(), Counter(), 0
    for p in d.sample(n=min(150, len(d)), random_state=0).file_path:
        p = ROOT / str(p).replace(chr(92), "/")
        exts[p.suffix.lower()] += 1
        try:
            rates[sf.info(p).samplerate] += 1
        except Exception:
            fail += 1
    print(f"{g:40s} n={len(d):>7,}  sr={dict(rates.most_common(4))}  ext={dict(exts)}  unreadable={fail}")
