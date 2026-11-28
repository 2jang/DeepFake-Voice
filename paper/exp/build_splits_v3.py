"""E4. 분할 다시 만들기 (v3).

기존 분할의 문제
  - 조합(C1, C2, C3)마다 따로 화자를 나눴다. 그래서 한 조합의 검증·평가 파일이 다른 조합의 학습에 들어갔다.
  - 진짜 음성의 '화자'가 실제 화자가 아니었다(AI Hub 는 폴더, CommonVoice 는 파일).
  - 가짜 음성은 합성기를 나누지 않았다. 평가셋의 합성기가 학습에도 있었다.

v3 의 규칙
  1. 파일마다 역할을 한 번만 정한다: train / dev / test / probe / excluded.
     학습 조합과 평가셋은 이 표를 걸러서 만든다. 그래서 어떤 조합으로 학습해도 모든 평가셋과 겹치지 않는다.
  2. 진짜 음성은 실제 화자 단위로 나눈다.
       AI Hub      낭독자 89명을 70 / 10 / 20 %로
       M-AILABS    언어마다 평가 화자 1명, 화자가 4명 이상인 언어는 검증 화자 1명, 나머지는 학습.
                   여러 사람이 읽은 책(mix)은 뺀다. 원본 샘플레이트가 섞인 화자 1명은 probe 로 따로 둔다
       CommonVoice 공식 분할(train / dev / test) 폴더를 그대로 따른다. other 와 invalidated 는 뺀다
  3. 가짜 음성은 합성기 계열 단위로 나눈다. 평가 계열은 어떤 출처에서도 학습·검증에 쓰지 않는다.
       평가 고정: xtts(KoAAD 와 MLAAD), melo_openvoice, seedvc
       학습 고정: edge_tts, cosyvoice, google_cloud_tts, naver_news
       MLAAD 에만 있는 계열은 25 %를 무작위로 평가에 둔다
     검증(dev)의 가짜는 학습 계열에서 파일(또는 묶음)을 떼어 만든다.
  4. MLAAD 는 M-AILABS 원본 파일을 합성한 것이다. 원본 화자의 역할도 맞춘다.
       학습 계열 × 학습 화자 → train,  학습 계열 × 검증 화자 → dev,  평가 계열 × 평가 화자 → test
       그 밖의 칸은 뺀다. 그래서 평가 화자의 목소리나 문장은 학습에 진짜로도 가짜로도 들어가지 않는다.
  5. SeedVC 는 CommonVoice 음성을 변환한 것이다. 변환에 쓴 파일이 학습·검증의 진짜에 있으면 뺀다.

만드는 것 (manifests/v3/, gitignore 대상)
  roles.parquet                       파일별 역할과 근거
  {MKS,MK,MS,KS,M,K}/train.csv        학습용 축소판(클래스당 최대 10만 개, 고정 표본)
  {..}/train_full.csv                 같은 규칙으로 상한 없이 뽑은 전체판
  {..}/dev.csv                        검증(클래스당 최대 5천 개)
  T1_S.csv, T2_K.csv, T3_M.csv        평가셋
  P_natural_sr.csv                    probe: 원본 샘플레이트가 섞인 화자의 진짜 음성
요약 표는 paper/results/e4_*.csv 에 둔다.

실행: python paper/exp/build_splits_v3.py
"""
from __future__ import annotations

import itertools
import math
import sys

import numpy as np
import pandas as pd

from sources import MAILABS_LANGS, PROBE_SPEAKER, ROOT, load_pool

SEED = 0
OUT = ROOT / "manifests" / "v3"
RESULTS = ROOT / "paper" / "results"

AIHUB_TEST, AIHUB_DEV = 0.20, 0.10
TEST_FAMILY_FRAC = 0.25
FORCED_TEST = {"xtts", "melo_openvoice", "seedvc"}
FORCED_TRAIN = {"edge_tts", "cosyvoice", "google_cloud_tts", "naver_news"}
DEV_FILE_FRAC = 0.05    # 화자 정보가 없는 SpeechFake 가짜: 파일 단위로 뗀다
DEV_GROUP_FRAC = 0.10   # KoAAD 가짜: 음성 이름 접두사(Google) 또는 기사(네이버) 단위로 뗀다

TRAIN_CAP = 100_000     # 축소판의 클래스당 상한
DEV_CAP = 5_000
T_REAL_PER_SPK = {"K": 300, "M": 750}   # 평가셋에서 화자당 진짜 파일 상한
T_FAKE_PER_SYSTEM = 2_000               # T1: 합성기당 가짜 상한
T3_FAKE_TOTAL = 6_000                   # T3: 가짜 총수(계열마다 고르게)

PAIRS = {"M": ("mailabs", "mlaad"), "K": ("aihub", "koaad"), "S": ("cv", "sfmd")}
# S 하나만으로는 진짜가 277개뿐이라 학습 조합으로 두지 않는다
COMBOS = [c for c in ("".join(c) for r in (3, 2, 1) for c in itertools.combinations("MKS", r)) if c != "S"]
COLS = ["file_path", "dataset", "label", "language", "speaker_id", "tts_type", "duration_sec",
        "original_sr", "pair", "source", "spk", "system", "native_fmt", "role"]


def pick(rng: np.random.Generator, items, n: int) -> list:
    """정렬한 뒤 섞어서 앞의 n 개를 고른다(입력 순서와 무관하게 같은 결과)."""
    items = sorted(items)
    return [items[i] for i in rng.permutation(len(items))[:n]]


def assign_roles(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = df.copy()
    df["role"] = "excluded"
    df["reason"] = ""

    # ── 진짜: AI Hub ──
    spk = sorted(df[df.source == "aihub"].spk.unique())
    order = [spk[i] for i in rng.permutation(len(spk))]
    n_te, n_dv = round(len(spk) * AIHUB_TEST), round(len(spk) * AIHUB_DEV)
    spk_role = {s: "test" for s in order[:n_te]}
    spk_role.update({s: "dev" for s in order[n_te:n_te + n_dv]})
    spk_role.update({s: "train" for s in order[n_te + n_dv:]})

    # ── 진짜: M-AILABS (언어별) ──
    m = df[df.source == "mailabs"]
    cat = m.groupby("spk").spk_cat.first()
    lang = m.groupby("spk").language.first()
    reason_spk = {}
    for s in cat.index:
        if cat[s] == "mix":
            spk_role[s], reason_spk[s] = "excluded", "mix_book"
        elif s == PROBE_SPEAKER:
            spk_role[s] = "probe"
    for lg in MAILABS_LANGS:
        named = [s for s in cat.index if lang[s] == lg and s not in spk_role]
        order = [sorted(named)[i] for i in rng.permutation(len(named))]
        spk_role[order[0]] = "test"
        rest = order[1:]
        if len(named) >= 4:
            spk_role[rest[0]] = "dev"
            rest = rest[1:]
        spk_role.update({s: "train" for s in rest})

    real_spk = df.source.isin(["aihub", "mailabs"])
    df.loc[real_spk, "role"] = df.loc[real_spk, "spk"].map(spk_role)
    df.loc[real_spk, "reason"] = df.loc[real_spk, "spk"].map(reason_spk).fillna("")

    # ── 진짜: CommonVoice ──
    c = df.source == "cv"
    df.loc[c, "role"] = df.loc[c, "grp"].map({"train": "train", "dev": "dev", "test": "test"}).fillna("excluded")
    df.loc[c & (df.role == "excluded"), "reason"] = "cv_" + df.loc[c & (df.role == "excluded"), "grp"]

    # ── 가짜: 합성기 계열의 역할 ──
    fams = sorted(df[df.label == "fake"].system.unique())
    free = [f for f in fams if f not in FORCED_TEST | FORCED_TRAIN]
    test_fams = set(FORCED_TEST) | set(pick(rng, free, math.ceil(len(free) * TEST_FAMILY_FRAC)))
    fam_role = {f: ("test" if f in test_fams else "train") for f in fams}
    sys_role = df.system.map(fam_role)

    # MLAAD: 계열의 역할 × 원본 화자의 역할
    f = df.source == "mlaad"
    src_role = df.loc[f, "spk"].map(spk_role)
    fr = sys_role[f]
    role = pd.Series("excluded", index=src_role.index)
    role[(fr == "train") & (src_role == "train")] = "train"
    role[(fr == "train") & (src_role == "dev")] = "dev"
    role[(fr == "test") & (src_role == "test")] = "test"
    why = pd.Series("", index=src_role.index)
    ex = role == "excluded"
    why[ex] = "system_" + fr[ex] + "_x_speaker_" + src_role[ex]
    why[ex & (src_role == "excluded")] = "source_mix_book"
    why[ex & (src_role == "probe")] = "source_probe_speaker"
    df.loc[f, "role"], df.loc[f, "reason"] = role, why

    # SpeechFake 가짜: 학습 계열은 파일 단위로 검증을 뗀다
    s = df.source == "sfmd"
    df.loc[s, "role"] = sys_role[s]
    tr = df.index[s & (sys_role == "train")]
    df.loc[pick(rng, tr, round(len(tr) * DEV_FILE_FRAC)), "role"] = "dev"
    # SeedVC: 변환에 쓴 CommonVoice 파일이 학습·검증의 진짜면 뺀다
    cv_role = df[c].assign(stem=df[c].file_path.str.split("/").str[-1].str[:-4]).set_index("stem").role
    vc = s & (df.system == "seedvc")
    leak = vc & df.grp.map(cv_role).isin(["train", "dev"])
    df.loc[leak, ["role", "reason"]] = ["excluded", "seedvc_source_in_train_or_dev"]

    # KoAAD 가짜: 학습 계열은 묶음 단위로 검증을 뗀다
    k = df.source == "koaad"
    df.loc[k, "role"] = sys_role[k]
    for system in sorted(df[k & (sys_role == "train")].system.unique()):
        groups = df[k & (df.system == system)].grp.unique()
        dev_groups = pick(rng, groups, max(1, round(len(groups) * DEV_GROUP_FRAC)))
        df.loc[k & (df.system == system) & df.grp.isin(dev_groups), "role"] = "dev"

    assert df.role.isin(["train", "dev", "test", "probe", "excluded"]).all()
    return df


def waterfill(avail: dict[str, int], total: int) -> dict[str, int]:
    """출처마다 같은 몫을 주되, 모자란 출처는 전부 쓰고 남은 몫을 나머지에 다시 나눈다."""
    alloc, remaining = {}, total
    keys = sorted(avail, key=lambda k: (avail[k], k))
    for i, k in enumerate(keys):
        alloc[k] = min(avail[k], remaining // (len(keys) - i))
        remaining -= alloc[k]
    return alloc


def sample_balanced(part: pd.DataFrame, cap: int, rng: np.random.Generator, by: str = "source") -> pd.DataFrame:
    """클래스마다 by(출처)별로 고르게 뽑고, 두 클래스의 수를 맞춘다."""
    avail = {lab: part[part.label == lab][by].value_counts().to_dict() for lab in ("real", "fake")}
    n = min(cap, *(sum(a.values()) for a in avail.values()))
    out = []
    for lab in ("real", "fake"):
        for key, take in waterfill(avail[lab], n).items():
            idx = part.index[(part.label == lab) & (part[by] == key)]
            out.append(part.loc[pick(rng, idx, take)])
    return pd.concat(out).sample(frac=1, random_state=SEED)


def build_tests(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    te = df[df.role == "test"]
    tests = {}
    # T1 (S): CommonVoice 공식 test + 평가 계열 합성기마다 최대 T_FAKE_PER_SYSTEM
    fake = [te.loc[pick(rng, g.index, T_FAKE_PER_SYSTEM)] for _, g in te[te.source == "sfmd"].groupby("arch")]
    tests["T1_S"] = pd.concat([te[te.source == "cv"], *fake])
    # T2 (K): 평가 화자마다 최대 300 + XTTS-v2 전부
    real = [te.loc[pick(rng, g.index, T_REAL_PER_SPK["K"])] for _, g in te[te.source == "aihub"].groupby("spk")]
    tests["T2_K"] = pd.concat([*real, te[te.source == "koaad"]])
    # T3 (M): 평가 화자마다 최대 750 + MLAAD 평가 계열을 계열마다 고르게
    real = [te.loc[pick(rng, g.index, T_REAL_PER_SPK["M"])] for _, g in te[te.source == "mailabs"].groupby("spk")]
    ml = te[te.source == "mlaad"]
    alloc = waterfill(ml.system.value_counts().to_dict(), T3_FAKE_TOTAL)
    fake = [ml.loc[pick(rng, ml.index[ml.system == fam], n)] for fam, n in alloc.items()]
    tests["T3_M"] = pd.concat([*real, *fake])
    return {k: v.sort_values("file_path") for k, v in tests.items()}


def describe(name: str, d: pd.DataFrame) -> dict:
    row = {"manifest": name, "files": len(d), "real": int((d.label == "real").sum()),
           "fake": int((d.label == "fake").sum())}
    for src in ("mailabs", "aihub", "cv", "mlaad", "koaad", "sfmd"):
        row[src] = int((d.source == src).sum())
    row["real_speakers"] = d[d.label == "real"].spk.nunique()
    row["fake_systems"] = d[d.label == "fake"].system.nunique()
    # 규격 편향: 16kHz 로 내린 적이 있는 파일(원본이 16kHz 가 아닌 파일)의 비율
    for lab in ("real", "fake"):
        x = d[d.label == lab]
        row[f"{lab}_resampled_pct"] = round(100 * (x.original_sr != 16000).mean(), 1) if len(x) else float("nan")
    return row


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)

    df = assign_roles(load_pool())
    df["original_sr"] = df.native_sr  # manifest 의 original_sr 열을 원본 값으로 바로잡는다
    df.to_parquet(OUT / "roles.parquet")
    rng = np.random.default_rng(SEED + 1)
    summary = []

    def save(name: str, d: pd.DataFrame) -> None:
        path = OUT / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        d[COLS].to_csv(path, index=False)
        summary.append(describe(name, d))

    for combo in COMBOS:
        srcs = [s for p in combo for s in PAIRS[p]]
        tr = df[(df.role == "train") & df.source.isin(srcs)]
        dv = df[(df.role == "dev") & df.source.isin(srcs)]
        save(f"{combo}/train", sample_balanced(tr, TRAIN_CAP, rng))
        save(f"{combo}/train_full", sample_balanced(tr, 10**9, rng))
        save(f"{combo}/dev", sample_balanced(dv, DEV_CAP, rng))
    for name, d in build_tests(df, rng).items():
        save(name, d)
    save("P_natural_sr", df[df.role == "probe"].sort_values("file_path"))

    # ── 요약 표 (저장소에 남긴다) ──
    roles = (df.groupby(["pair", "source", "label", "role", "reason"]).agg(
        files=("file_path", "size"), hours=("duration_sec", lambda s: round(s.sum() / 3600, 1))).reset_index())
    roles.to_csv(RESULTS / "e4_roles_summary.csv", index=False, encoding="utf-8-sig")

    real = df[df.label == "real"]
    spk = (real[real.source != "cv"].groupby(["source", "language", "spk", "role"]).agg(
        files=("file_path", "size"), hours=("duration_sec", lambda s: round(s.sum() / 3600, 1)),
        native_sr=("native_sr", lambda s: "/".join(str(v) for v in sorted(s.unique())))).reset_index())
    spk.to_csv(RESULTS / "e4_speakers.csv", index=False, encoding="utf-8-sig")

    fake = df[df.label == "fake"]
    fam = (fake.groupby("system").agg(
        role=("role", lambda s: "test" if (s == "test").any() else "train"),
        sources=("source", lambda s: "+".join(sorted(s.unique()))),
        names=("arch", lambda s: " | ".join(sorted(s.unique()))),
        files=("file_path", "size"),
        used_train=("role", lambda s: int((s == "train").sum())),
        used_dev=("role", lambda s: int((s == "dev").sum())),
        used_test=("role", lambda s: int((s == "test").sum()))).reset_index())
    fam.to_csv(RESULTS / "e4_system_families.csv", index=False, encoding="utf-8-sig")

    man = pd.DataFrame(summary)
    man.to_csv(RESULTS / "e4_manifests.csv", index=False, encoding="utf-8-sig")

    print("== 역할별 파일 수 ==")
    print(df.groupby(["pair", "source", "label", "role"]).size().unstack(fill_value=0).to_string())
    print("\n== 제외 사유 ==")
    print(df[df.role == "excluded"].groupby(["source", "reason"]).size().to_string())
    print("\n== 진짜 화자 수 ==")
    print(real.groupby(["source", "role"]).spk.nunique().unstack(fill_value=0).to_string())
    print("\n== M-AILABS 화자 ==")
    print(spk[spk.source == "mailabs"].to_string(index=False))
    print("\n== 합성기 계열 ==")
    print(fam.drop(columns="names").to_string(index=False))
    print("\n== manifest ==")
    print(man.to_string(index=False))


if __name__ == "__main__":
    main()
