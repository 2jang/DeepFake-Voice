"""AI Hub(KoAAD 의 진짜 음성)의 실제 화자를 라벨 파일에서 확인한다.

manifest 의 speaker_id 는 폴더 이름(TS_구연체_001, VS_구연체_001 ...)이라 706개다.
라벨 파일(02.라벨링데이터/**.json)의 reciter 항목에는 낭독자 번호·나이대·성별이 있다. 여기서 확인하는 것:
  1. 라벨 파일 이름의 마지막 숫자가 reciter.id 와 같은가 (음성 파일·폴더 이름의 숫자도 같은 번호다)
  2. 번호 하나가 여러 발화 스타일과 Training·Validation 에 걸쳐 같은 사람(같은 나이대·성별)인가
그렇다면 폴더 이름 끝의 세 자리 숫자가 화자다.

출력: paper/results/e4_aihub_speakers.csv (낭독자 번호, 성별, 나이대, 스타일 수, v3 역할, 파일 수)
실행: python paper/exp/aihub_speakers.py   (라벨 파일 약 1.3만 개를 읽는다. 2~3분)
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from sources import ROOT

RESULTS = ROOT / "paper" / "results"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for f in (ROOT / "data" / "aihub").glob("*/02.라벨링데이터/**/*.json"):
        j = json.loads(f.read_text(encoding="utf-8"))
        j = j[0] if isinstance(j, list) else j
        rec = j["reciter"]
        parts = j["id"].split("-")  # 예: F-A301-P03-C-001 → 스타일 F, 대본 A301, ..., 낭독자 001
        rows.append({"split": f.parts[-4] if f.parts[-3].startswith("02.") else f.parts[-3],
                     "style": parts[0], "name_id": int(parts[-1]), "rid": int(rec["id"]),
                     "age": int(rec["age"]), "gender": rec["gender"]})
    lab = pd.DataFrame(rows)
    print(f"label files: {len(lab):,}")
    same = (lab.name_id == lab.rid).mean()
    print(f"file-name id equals reciter.id: {100 * same:.2f}%")
    per = lab.groupby("rid").agg(labels=("rid", "size"), ages=("age", "nunique"), genders=("gender", "nunique"),
                                 age=("age", "first"), gender=("gender", "first"),
                                 styles=("style", "nunique"), splits=("split", "nunique"))
    print(f"reciters: {len(per)} | with more than one age or gender: {int(((per.ages > 1) | (per.genders > 1)).sum())}"
          f" | in several styles: {int((per.styles > 1).sum())} | in both Training and Validation: {int((per.splits > 1).sum())}")
    assert same == 1.0 and (per.ages == 1).all() and (per.genders == 1).all()

    roles = pd.read_parquet(ROOT / "manifests" / "v3" / "roles.parquet", columns=["source", "spk", "role", "speaker_id"])
    a = roles[roles.source == "aihub"]
    spk = a.groupby("spk").agg(role=("role", "first"), files=("role", "size"), folders=("speaker_id", "nunique"))
    spk["rid"] = spk.index.str[-3:].astype(int)
    out = spk.merge(per[["age", "gender", "styles"]], left_on="rid", right_index=True, how="left").sort_values("rid")
    assert out.age.notna().all(), "라벨에 없는 화자가 있다"
    out[["rid", "gender", "age", "styles", "folders", "role", "files"]].to_csv(
        RESULTS / "e4_aihub_speakers.csv", index=False, encoding="utf-8-sig")
    print(f"speakers in processed audio: {len(out)} (folders: {int(out.folders.sum())})")
    print(out.groupby(["role", "gender"]).agg(speakers=("rid", "size"), files=("files", "sum")).to_string())
    print(out.groupby("role").age.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
