"""임대 서버에 올릴 음성 파일의 목록을 만든다.

E5 를 돌리는 데 필요한 파일의 합집합이다: 학습 조합(MKS, MK, MS, KS)의 train·dev, 평가셋 T1_S·T2_K·T3_M,
자연 실험 P_natural_sr. manifests/v3/ 의 file_path 를 그대로 쓴다(저장소 루트 기준 상대 경로).

목록은 한 줄에 경로 하나, 따옴표 없이, LF 줄바꿈으로 쓴다. tar -T 에 그대로 넣을 수 있다.
쉼표·공백·한글이 든 경로가 있으므로 CSV 로 쓰면 안 된다(따옴표가 붙는다).

경로가 디스크의 실제 이름과 대소문자까지 같은지도 확인한다. Windows 는 대소문자를 가리지 않지만 Linux 는 가린다.
os.path.exists 로는 알 수 없어서 부모 폴더를 읽어 견준다.

출력: experiments/paper_cache/upload_files_e5.txt, 데이터셋 폴더별 목록 upload_files_e5_{폴더}.txt
실행: python paper/exp/upload_list.py [--combos MKS MK MS KS]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "manifests" / "v3"
OUT = ROOT / "experiments" / "paper_cache"
COMMON = ["T1_S.csv", "T2_K.csv", "T3_M.csv", "P_natural_sr.csv"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="+", default=["MKS", "MK", "MS", "KS"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    seconds: dict[str, float] = {}
    for rel in [f"{c}/{part}.csv" for c in args.combos for part in ("train", "dev")] + COMMON:
        d = pd.read_csv(V3 / rel, usecols=["file_path", "duration_sec"])
        seconds.update(zip(d.file_path.str.replace("\\", "/", regex=False), d.duration_sec))
    files = sorted(seconds)

    # 대소문자까지 같은가
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in files:
        d, b = f.rsplit("/", 1)
        by_dir[d].append(b)
    listing: dict[str, set] = {}

    def ls(path: str) -> set:
        if path not in listing:
            listing[path] = set(os.listdir(ROOT / path)) if (ROOT / path).is_dir() else set()
        return listing[path]

    bad = []
    for d, names in by_dir.items():
        parts = d.split("/")
        if any(parts[i] not in ls("/".join(parts[:i]) or ".") for i in range(len(parts))):
            bad.append(d + "/")
            continue
        bad += [f"{d}/{b}" for b in names if b not in ls(d)]
    if bad:
        print(f"디스크의 이름과 다른 경로 {len(bad):,}개. 예: {bad[:3]}")
        raise SystemExit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "upload_files_e5.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(files) + "\n")
    groups: dict[str, list[str]] = defaultdict(list)
    for f in files:
        groups[f.split("/")[1]].append(f)   # processed/{데이터셋 폴더}/...
    print(f"{'폴더':18s} {'파일':>9s} {'시간':>8s} {'GB(16kHz 16비트)':>16s}")
    for name, items in sorted(groups.items()):
        with open(OUT / f"upload_files_e5_{name}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(items) + "\n")
        sec = sum(seconds[i] for i in items)
        print(f"{name:18s} {len(items):9,d} {sec / 3600:8.1f} {sec * 32000 / 1e9:16.1f}")
    sec = sum(seconds.values())
    print(f"{'합계':18s} {len(files):9,d} {sec / 3600:8.1f} {sec * 32000 / 1e9:16.1f}")
    print(f"쉼표가 든 경로 {sum(',' in f for f in files):,}개, 공백 {sum(' ' in f for f in files):,}개, "
          f"ASCII 가 아닌 글자 {sum(not f.isascii() for f in files):,}개, 가장 긴 경로 {max(map(len, files))}자")
    print(f"wrote {OUT / 'upload_files_e5.txt'} 와 폴더별 목록 {len(groups)}개 (디스크의 이름과 모두 같다)")


if __name__ == "__main__":
    main()
