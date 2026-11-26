"""E3-b. 자연 실험: 같은 화자의 진짜 음성인데 원본 샘플레이트만 다른 경우.

M-AILABS 의 독일어 화자 한 명(rebecca_braunert_plunkett)은 책에 따라 원본이 16k / 22.05k / 44.1k 로 다르다.
  - 이 화자는 C1 의 검증 분할에만 있다. C1 로 학습한 모델과 C3 로 학습한 모델은 이 화자를 본 적이 없다.
    (C2·C_all 학습에는 들어 있으므로 그 모델들은 여기서 쓰지 않는다. lcnn_call 만 참고로 넣는다.)
  - 전처리(soxr_hq 로 16k, PCM_16 저장)는 모든 파일에 같다. 남는 차이는 원본 샘플레이트의 흔적(대역 끝)과
    책(녹음 세션)이다. 책의 영향을 가르기 위해, 원본이 16k 인 파일에 전처리와 같은 대역 끝 감쇠를
    걸어 같은 흔적을 만들어 준 조건(soxr_1pass_q16, rt_up_44100_q16)도 함께 본다.

섭동 실험(e3_sensitivity.py)과 달리 여기의 'clean' 은 아무것도 건드리지 않은 실제 처리 파일이다.

출력: paper/results/e3_natural_sr.csv
실행: python paper/diag/e3_natural_sr.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import welch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from common import BS, CACHE, N, RESULTS, ROOT, SR, norm
from e3_sensitivity import center_crop, dev, roundtrip, score, soxr_one_pass, with_q16

from models import get_model  # noqa: E402  (scripts/03_train)

SPEAKER = "mailabs_de_rebecca_braunert_plunkett"
MODELS = {  # 태그: (구조, 체크포인트, 배치, 이 화자를 학습에서 봤는가)
    "lcnn_c1": ("lcnn", "lcnn_c1", 256, False),
    "rawnet2_c1": ("rawnet2", "rawnet2_c1", 64, False),
    "aasist_c1": ("aasist", "aasist_c1", 24, False),
    "lcnn_c3": ("lcnn", "lcnn_c3", 256, False),
    "rawnet2_c3": ("rawnet2", "rawnet2_c3", 64, False),
    "aasist_c3": ("aasist", "aasist_c3", 24, False),
    "lcnn_call": ("lcnn", "lcnn_call", 256, True),
}
CONDS = {"clean": lambda x, ctx: x,
         "soxr_1pass_q16": with_q16(soxr_one_pass),             # 전처리와 같은 감쇠 한 번
         "rt_up_44100_q16": roundtrip(44100, quantize=True)}    # 왕복: 같은 감쇠 두 번
PER_CELL = 1000  # (책, 원본 샘플레이트)마다 최대 개수


def load_model(arch: str, ckpt: str) -> torch.nn.Module:
    m = get_model(arch, num_classes=2, num_samples=N)
    st = torch.load(ROOT / "experiments" / "checkpoints" / f"{ckpt}_best.pt", map_location="cpu", weights_only=True)
    consume_prefix_in_state_dict_if_present(st, "_orig_mod.")
    m.load_state_dict(st)
    return m.eval().to(dev)


def edge_drop(x: np.ndarray) -> np.ndarray:
    """7.75~8kHz 평균 수준 - 6.5~7kHz 평균 수준 (dB). e1_summarize.py 와 같은 정의."""
    f, p = welch(x, fs=SR, nperseg=512, axis=-1)
    hi = p[:, (f >= 7750) & (f <= 8000)].mean(1)
    lo = p[:, (f >= 6500) & (f <= 7000)].mean(1)
    return 10 * np.log10(hi + 1e-20) - 10 * np.log10(lo + 1e-20)


def main() -> None:
    d = pd.read_csv(ROOT / "manifests" / "C1" / "dev.csv")
    h = pd.read_parquet(CACHE / "raw_headers.parquet")
    h = h[h.dataset == "mailabs"].copy()
    h["stem"] = h.file_path.str.split(BS).str[-1].str[:-4]
    h["book"] = h.file_path.str.split(BS).str[6]
    h["spk_dir"] = h.file_path.str.split(BS).str[5]

    # 대상 화자: 원본 샘플레이트와 책을 붙인다 (이 화자 안에서 파일 이름은 겹치지 않는다)
    hs = h[h.spk_dir == SPEAKER.replace("mailabs_de_", "")]
    assert hs.stem.is_unique
    spk = d[d.speaker_id == SPEAKER].copy()
    spk["stem"] = spk.file_path.str.split("/").str[-1].str[:-4]
    spk = spk.merge(hs[["stem", "sr", "book"]], on="stem", how="left")
    assert spk.sr.notna().all()
    spk["group"] = "target speaker"
    spk = pd.concat([g.sample(n=min(PER_CELL, len(g)), random_state=0) for _, g in spk.groupby(["book", "sr"])])

    # 참고: 같은 검증 분할의 다른 진짜 화자(원본이 모두 16k 인지 확인)와 가짜(MLAAD)
    oth = d[(d.dataset == "mailabs") & (d.speaker_id != SPEAKER)].copy()
    oth["stem"] = oth.file_path.str.split("/").str[-1].str[:-4]
    hu = h.drop_duplicates("stem", keep=False)   # 이름이 유일한 것만 붙인다
    oth = oth.merge(hu[["stem", "sr"]], on="stem", how="left")
    print(f"other dev real speakers: {len(oth)} files, native sr matched for {oth.sr.notna().mean():.1%};"
          f" distribution {oth.sr.value_counts(dropna=False).to_dict()}", flush=True)
    oth = oth[oth.sr == 16000].sample(n=2000, random_state=0)
    oth["group"], oth["book"] = "other dev real speakers", "(various)"
    fk = d[d.label == "fake"].sample(n=2000, random_state=0).copy()
    fk["group"], fk["book"], fk["sr"] = "dev fake (MLAAD)", "(various)", 22050

    df = pd.concat([spk, oth, fk], ignore_index=True)
    x = np.stack([center_crop(sf.read(str(ROOT / norm(p)), dtype="float32")[0]) for p in df.file_path]).astype(np.float32)
    df["native_sr"] = df.sr.astype(int)
    print(f"{len(df)} clips loaded", flush=True)

    models = {t: load_model(a, c) for t, (a, c, _, _) in MODELS.items()}
    ctx = {"gid": np.arange(len(df))}
    rows = []
    for cname, fn in CONDS.items():
        xp = fn(x, ctx)
        df["edge"] = edge_drop(xp)
        sc = {t: score(models[t], xp, MODELS[t][2]) for t in models}
        for (grp, book, sr), g in df.groupby(["group", "book", "native_sr"], sort=False):
            i = g.index.to_numpy()
            for t in models:
                s = sc[t][i]
                rows.append({"cond": cname, "group": grp, "book": book, "native_sr": sr, "n": len(i),
                             "edge_drop_db": float(np.median(df.edge.to_numpy()[i])),
                             "model": t, "seen_in_training": MODELS[t][3],
                             "called_real_pct": 100 * float((s > 0.5).mean()), "mean_p_real": float(s.mean())})
        print(f"  {cname} done", flush=True)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / "e3_natural_sr.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 260, "display.max_columns", 40)
    for cname in CONDS:
        o = out[out.cond == cname]
        piv = o.pivot_table(index=["group", "book", "native_sr", "n", "edge_drop_db"], columns="model",
                            values="called_real_pct", sort=False)[list(MODELS)].round(1)
        print(f"\n== {cname}: share of clips called REAL at threshold 0.5 (%)")
        print(piv.to_string())


if __name__ == "__main__":
    main()
