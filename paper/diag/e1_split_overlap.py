"""E1-d. 학습 분할과 평가셋 사이의 겹침: 같은 파일, 같은 화자(진짜), 같은 합성기(가짜).

manifest 의 speaker_id 는 진짜 음성에서는 화자, 가짜 음성에서는 '데이터셋_언어_합성기' 다.
그래서 진짜 쪽 겹침은 화자 겹침, 가짜 쪽 겹침은 합성기(와 언어) 겹침을 뜻한다.

출력: paper/results/e1_split_overlap.csv
실행: python paper/diag/e1_split_overlap.py
"""
from __future__ import annotations

import pandas as pd

from common import EVAL, RESULTS, ROOT

COLS = ["file_path", "label", "speaker_id"]
tests = {t: pd.read_csv(ROOT / "manifests" / f, usecols=COLS) for t, f in EVAL.items()}
rows = []
for c in ("C1", "C2", "C3", "C_all", "C_all_v2"):
    tr = pd.read_csv(ROOT / "manifests" / c / "train.csv", usecols=COLS)
    spk, files = set(tr.speaker_id), set(tr.file_path)
    for t, d in tests.items():
        for lab in ("real", "fake"):
            dd = d[d.label == lab]
            rows.append({"train": c, "test": t, "label": lab, "n_test": len(dd),
                         "test_ids": dd.speaker_id.nunique(),
                         "ids_in_train": len(set(dd.speaker_id) & spk),
                         "files_with_seen_id_pct": round(100 * dd.speaker_id.isin(spk).mean(), 1),
                         "same_file_in_train_pct": round(100 * dd.file_path.isin(files).mean(), 2)})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "e1_split_overlap.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print("ids = speakers for real speech, synthesis systems for fake speech")
print(out.to_string(index=False))
