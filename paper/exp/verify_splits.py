"""E4 검증기: v3 분할이 규칙을 지키는지 manifest 파일을 직접 읽어 확인한다.

검사 항목 (하나라도 어긋나면 종료 코드 1)
  A. manifest 안에 같은 파일이 두 번 없다. 모든 파일이 디스크에 있다.
  B. manifest 의 파일은 역할표(roles.parquet)의 역할과 맞는다(train.csv 는 train, dev.csv 는 dev ...).
  C. 화자 열(spk)을 파일 경로에서 다시 계산해 역할표와 비교한다(AI Hub 낭독자 번호, M-AILABS 폴더).
  D. 학습·검증·평가·probe 사이에
       같은 파일이 없다
       같은 목소리가 없다. 목소리 = 진짜 음성의 화자 + MLAAD 가짜의 원본 화자
       평가에 쓴 합성기 계열이 학습·검증에 없다
  E. 빼기로 한 것이 들어 있지 않다: 여러 사람이 읽은 책, CommonVoice 의 other·invalidated, probe 화자,
     변환 원본이 학습·검증에 있는 SeedVC.

기존 분할(C1, C2, C3, C_all, C_all_v2 대 T1, T2, T3)도 같은 기준으로 다시 센다.
1주차 문서의 겹침 표는 manifest 의 speaker_id 를 화자로 보고 센 것이라 AI Hub 에서 낮게 나왔다.

출력: paper/results/e4_verify.csv, paper/results/e4_old_split_overlap.csv
실행: python paper/exp/verify_splits.py [--skip-exists]
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from build_splits_v3 import COMBOS, OUT, RESULTS
from sources import PROBE_SPEAKER, ROOT, load_pool

TESTS = ("T1_S", "T2_K", "T3_M")
EXPECTED_ROLE = {"train": "train", "train_full": "train", "dev": "dev"}


def voices(d: pd.DataFrame) -> set[str]:
    """진짜 음성의 화자와, MLAAD 가짜를 만들 때 쓴 원본 화자."""
    return set(d.loc[(d.label == "real") | (d.source == "mlaad"), "spk"])


def systems(d: pd.DataFrame) -> set[str]:
    return set(d.loc[d.label == "fake", "system"])


def respk(d: pd.DataFrame) -> pd.Series:
    """파일 경로만으로 화자를 다시 계산한다(역할표의 spk 와 독립된 계산)."""
    out = pd.Series("", index=d.index)
    a = d.source == "aihub"   # processed/koaad/koaad_aihub_TS_구연체_001/F-A3-C-001-0101.wav
    out[a] = "aihub_" + d.loc[a, "file_path"].str.split("/").str[-2].str[-3:]
    m = d.source == "mailabs"  # processed/mailabs/mailabs_de_eva_k/....wav
    out[m] = d.loc[m, "file_path"].str.split("/").str[-2]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-exists", action="store_true", help="파일 존재 검사를 건너뛴다")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)

    roles = pd.read_parquet(OUT / "roles.parquet").set_index("file_path")
    man: dict[str, pd.DataFrame] = {}
    for c in COMBOS:
        for part in ("train", "train_full", "dev"):
            man[f"{c}/{part}"] = pd.read_csv(OUT / c / f"{part}.csv")
    for t in (*TESTS, "P_natural_sr"):
        man[t] = pd.read_csv(OUT / f"{t}.csv")
    for d in man.values():
        d["spk"] = d.spk.fillna("")
        d["system"] = d.system.fillna("")

    checks: list[dict] = []

    def check(group: str, name: str, value, ok: bool) -> None:
        checks.append({"check": group, "item": name, "value": value, "ok": bool(ok)})

    # A, B, C, E: manifest 하나씩
    for name, d in man.items():
        check("A duplicate files", name, int(d.file_path.duplicated().sum()), not d.file_path.duplicated().any())
        if not args.skip_exists and not name.endswith("train_full"):
            missing = int((~d.file_path.map(lambda p: (ROOT / p).exists())).sum())
            check("A missing on disk", name, missing, missing == 0)
        want = EXPECTED_ROLE.get(name.split("/")[-1], "probe" if name.startswith("P_") else "test")
        r = roles.role.reindex(d.file_path)
        bad = int((r.values != want).sum())
        check(f"B role is {want}", name, bad, bad == 0)
        sp = d.source.isin(["aihub", "mailabs"])
        diff = int((respk(d)[sp] != d.spk[sp]).sum())
        check("C speaker recomputed from path", name, diff, diff == 0)
        info = roles.loc[d.file_path]
        banned = ((info.spk_cat.values == "mix") & (d.source.values == "mailabs")).sum()
        banned += ((d.source.values == "cv") & ~info.grp.isin(["train", "dev", "test"]).values).sum()
        if not name.startswith("P_"):
            banned += (d.spk.values == PROBE_SPEAKER).sum()
        check("E excluded material", name, int(banned), banned == 0)

    # D: 학습·검증 대 평가·probe, 학습 대 검증
    held = {t: man[t] for t in (*TESTS, "P_natural_sr")}
    for c in COMBOS:
        for part in ("train", "train_full", "dev"):
            a = man[f"{c}/{part}"]
            others = dict(held)
            if part != "dev":
                others[f"{c}/dev"] = man[f"{c}/dev"]
            for oname, b in others.items():
                pair = f"{c}/{part} vs {oname}"
                n = len(set(a.file_path) & set(b.file_path))
                check("D shared files", pair, n, n == 0)
                n = len(voices(a) & voices(b))
                check("D shared voices", pair, n, n == 0)
                if oname in TESTS:  # 검증은 학습과 같은 계열을 쓴다. 평가 계열만 따로 떼어 둔다
                    n = len(systems(a) & systems(b))
                    check("D shared systems", pair, n, n == 0)
    # 모든 조합의 학습·검증을 합쳐도 평가와 겹치지 않는다(역할표 수준)
    r = roles.reset_index()
    tr, te = r[r.role.isin(["train", "dev"])], r[r.role.isin(["test", "probe"])]
    check("D shared voices", "all train+dev roles vs all test+probe roles", len(voices(tr) & voices(te)),
          not (voices(tr) & voices(te)))
    check("D shared systems", "all train+dev roles vs all test roles", len(systems(tr) & systems(r[r.role == "test"])),
          not (systems(tr) & systems(r[r.role == "test"])))
    # E: SeedVC 의 변환 원본
    cv = r[r.source == "cv"].assign(stem=lambda x: x.file_path.str.split("/").str[-1].str[:-4]).set_index("stem").role
    vc = r[(r.system == "seedvc") & (r.role == "test")]
    n = int(vc.grp.map(cv).isin(["train", "dev"]).sum())
    check("E SeedVC converted from train/dev speech", "test role", n, n == 0)

    out = pd.DataFrame(checks)
    out.to_csv(RESULTS / "e4_verify.csv", index=False, encoding="utf-8-sig")
    summary = out.groupby("check").agg(items=("ok", "size"), failed=("ok", lambda s: int((~s).sum())),
                                       worst=("value", "max"))
    print("== v3 검증 ==")
    print(summary.to_string())
    failed = out[~out.ok]
    if len(failed):
        print("\n실패한 항목:")
        print(failed.to_string(index=False))

    # ── 기존 분할을 같은 기준으로 다시 센다 ──
    pool = load_pool().set_index("file_path")
    rows = []
    old_tests = {"T1": "T1_speechfake_ko_test.csv", "T2": "T2_koaad_holdout.csv", "T3": "T3_mlaad_test.csv"}
    tests = {}
    for t, fname in old_tests.items():
        d = pd.read_csv(ROOT / "manifests" / fname, usecols=["file_path", "label"])
        d["file_path"] = d.file_path.str.replace(chr(92), "/", regex=False)
        tests[t] = d.join(pool[["source", "spk", "system", "grp"]], on="file_path")
    for c in ("C1", "C2", "C3", "C_all", "C_all_v2"):
        tr = pd.read_csv(ROOT / "manifests" / c / "train.csv", usecols=["file_path", "label"])
        tr["file_path"] = tr.file_path.str.replace(chr(92), "/", regex=False)
        tr = tr.join(pool[["source", "spk", "system"]], on="file_path")
        tv, ts = voices(tr), systems(tr)
        tr_real = set(tr.loc[tr.label == "real", "spk"])  # 학습에 진짜 음성으로 들어 있는 화자
        for t, d in tests.items():
            real, fake = d[d.label == "real"], d[d.label == "fake"]
            known = real[real.source != "cv"]  # CommonVoice 는 화자 정보가 없어 셀 수 없다
            rows.append({
                "train": c, "test": t,
                "real_files": len(real),
                "real_speakers": known.spk.nunique(),
                "real_speakers_in_train": len(set(known.spk) & tr_real),
                "real_files_speaker_in_train_pct": (
                    round(100 * known.spk.isin(tr_real).mean(), 1) if len(known) else None),
                # 학습의 MLAAD 가짜가 그 화자의 음성으로 합성된 경우까지 포함
                "real_files_voice_in_train_pct": round(100 * known.spk.isin(tv).mean(), 1) if len(known) else None,
                "fake_files": len(fake),
                "fake_systems": fake.system.nunique(),
                "fake_systems_in_train": len(set(fake.system) & ts),
                "fake_files_system_in_train_pct": round(100 * fake.system.isin(ts).mean(), 1),
                "fake_files_source_voice_in_train_pct": (
                    round(100 * fake[fake.source == "mlaad"].spk.isin(tv).mean(), 1)
                    if (fake.source == "mlaad").any() else None),
            })
    old = pd.DataFrame(rows)
    old.to_csv(RESULTS / "e4_old_split_overlap.csv", index=False, encoding="utf-8-sig")
    print("\n== 기존 분할의 겹침 (실제 화자, 합성기 계열 기준) ==")
    print(old.to_string(index=False))

    print(f"\n{'통과' if not len(failed) else '실패'}: 검사 {len(out)}개 중 {len(failed)}개 어긋남")
    return 1 if len(failed) else 0


if __name__ == "__main__":
    sys.exit(main())
