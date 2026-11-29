"""임대 서버 스크립트(rental_run.sh)를 시험할 작은 데이터 묶음을 만든다.

실제 묶음과 같은 모양(이름, 폴더, SHA256SUMS)인데 표본만 조금 들어 있다. 로컬의 Linux 컨테이너에서
rental_run.sh 를 처음부터 끝까지 돌려 보는 데 쓴다. 수치를 내는 용도가 아니다.

  {out}/data/audio_mini.tar.zst      분할에서 뽑은 처리본 음성 (processed/...)
  {out}/data/manifests_v3.tar.zst    같은 이름의 작은 분할 (manifests/v3/...)
  {out}/data/ext_mini.tar.zst        외부 평가셋 표본 (data/inthewild/..., data/asvspoof19/...)
  {out}/data/manifests_e8.tar.zst    외부 평가셋의 작은 manifest (manifests/e8/...)
  {out}/data/SHA256SUMS

실행: python paper/exp/rental_smoke_data.py --out D:/pack_test
      (zstd 실행 파일이 PATH 에 없으면 --zstd 로 경로를 준다)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V3 = {"MKS/train.csv": 1600, "MK/train.csv": 1600, "MS/train.csv": 1600, "KS/train.csv": 1600,
      "MKS/dev.csv": 300, "MK/dev.csv": 300, "MS/dev.csv": 300, "KS/dev.csv": 300,
      "T1_S.csv": 300, "T2_K.csv": 300, "T3_M.csv": 300, "P_natural_sr.csv": 300}
E8 = {"ITW.csv": 300, "ASV19.csv": 300}


def pick(d: pd.DataFrame, n: int, by: str, seed: int = 0) -> pd.DataFrame:
    """묶음(by)마다 고르게 뽑는다. 라벨이 한쪽만 남지 않게 하려는 것이다."""
    groups = [g for _, g in d.groupby(by)]
    per = max(1, n // len(groups))
    out = pd.concat([g.sample(n=min(per, len(g)), random_state=seed) for g in groups])
    return out.sort_index()


def pack(out: Path, files: list[tuple[Path, str]], zstd: str) -> None:
    """(디스크의 경로, 묶음 안의 이름) 목록을 tar.zst 로 쓴다."""
    with subprocess.Popen([zstd, "-3", "-T0", "-q", "-f", "-o", str(out)], stdin=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdin, mode="w|", format=tarfile.PAX_FORMAT) as tf:
            for path, name in files:
                tf.add(str(path), arcname=name, recursive=False)
        proc.stdin.close()
    if proc.returncode != 0:
        raise SystemExit(f"zstd 실패: {out}")
    print(f"  {out.name}: 파일 {len(files):,}개, {out.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/pack_test")
    ap.add_argument("--zstd", default=shutil.which("zstd") or r"C:\Users\zxcizc\anaconda3\Library\bin\zstd.exe")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data = Path(args.out) / "data"
    work = Path(args.out) / "_work"
    shutil.rmtree(work, ignore_errors=True)
    data.mkdir(parents=True, exist_ok=True)

    audio: dict[str, Path] = {}
    manifests: list[tuple[Path, str]] = []
    for rel, n in V3.items():
        d = pd.read_csv(ROOT / "manifests" / "v3" / rel)
        by = "original_sr" if rel.startswith("P_") else "label"
        s = pick(d, n, by)
        dst = work / "manifests" / "v3" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(dst, index=False)
        manifests.append((dst, f"manifests/v3/{rel}"))
        for f in s.file_path.str.replace("\\", "/", regex=False):
            audio[f] = ROOT / f
        print(f"manifests/v3/{rel}: {len(s)}개 ({s[by].value_counts().to_dict()}), 4초 미만 {(s.duration_sec < 4).sum()}개")
    ext: dict[str, Path] = {}
    ext_manifests: list[tuple[Path, str]] = []
    for rel, n in E8.items():
        src = ROOT / "manifests" / "e8" / rel
        if not src.exists():
            print(f"manifests/e8/{rel} 이 없다. 외부 평가셋은 넣지 않는다")
            continue
        s = pick(pd.read_csv(src), n, "label")
        dst = work / "manifests" / "e8" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(dst, index=False)
        ext_manifests.append((dst, f"manifests/e8/{rel}"))
        for f in s.file_path.str.replace("\\", "/", regex=False):
            ext[f] = ROOT / f
        print(f"manifests/e8/{rel}: {len(s)}개 ({s.label.value_counts().to_dict()})")

    pack(data / "audio_mini.tar.zst", [(p, f) for f, p in sorted(audio.items())], args.zstd)
    pack(data / "manifests_v3.tar.zst", manifests, args.zstd)
    if ext_manifests:
        pack(data / "ext_mini.tar.zst", [(p, f) for f, p in sorted(ext.items())], args.zstd)
        pack(data / "manifests_e8.tar.zst", ext_manifests, args.zstd)
    lines = []
    for p in sorted(data.glob("*.tar.zst")):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()} *{p.name}")
    (data / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {data}")


if __name__ == "__main__":
    main()
