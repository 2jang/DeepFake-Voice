"""E7. 반사실 실험: 같은 음성을 다른 출처의 규격 경로로 통과시키면 판정이 바뀌는가.

원본 파일에서 16 kHz 파일을 다시 만든다. 화자·문장·녹음(또는 합성 결과)은 그대로이고, 달라지는 것은
16 kHz 파일이 되기까지의 경로뿐이다. 그래서 정답은 경로와 상관없이 같다.

세 묶음을 본다.

  aihub_real    AI Hub 의 진짜 음성(원본 44.1 kHz WAV, 평가 화자 18명). 정답은 "진짜"
      std         44.1k → 16k                         전처리와 같은 경로
      via24k      44.1k → 24k → 16k                   KoAAD 합성(Google, XTTS)의 경로: 원본이 24 kHz WAV
      mp3_24k     44.1k → 24k → MP3 32 kbit/s → 16k   KoAAD 네이버 뉴스의 경로: 원본이 24 kHz, 32 kbit/s MP3
      via22k      44.1k → 22.05k → 16k                MLAAD 의 경로: 원본이 22.05 kHz
      sharp       44.1k → 16k, 8 kHz 아래를 그대로 둠  원래 16 kHz 인 출처(M-AILABS, SpeechFake)처럼 대역 끝이 차 있다
      loud        std 의 음량을 RMS −16.6 dBFS 로      SpeechFake 합성(MeloTTS, OpenVoice)의 음량
      sharp_loud  sharp 의 음량을 RMS −16.6 dBFS 로    SpeechFake 합성의 규격(대역 끝과 음량)

  mlaad_fake    MLAAD 의 가짜 음성(원본 22.05 kHz WAV, 평가 계열 16개). 정답은 "가짜"
      std         22.05k → 16k                        전처리와 같은 경로
      sharp       22.05k → 16k, 8 kHz 아래를 그대로 둠 진짜 쪽(M-AILABS, 원래 16 kHz)처럼 대역 끝이 차 있다

  mailabs_real  M-AILABS 의 진짜 음성(원본 16 kHz WAV, 평가 화자 8명). 정답은 "진짜"
      std         그대로                               원래 16 kHz 라 변환이 없다
      rt22k       16k → 22.05k → 16k                  가짜 쪽(MLAAD)처럼 16 kHz 로 내린 흔적이 생긴다
      rt44k       16k → 44.1k → 16k                   AI Hub 처럼

중간 단계와 마지막 단계는 실제 파일처럼 16비트로 저장한 것으로 본다(전처리와 같은 내림 규칙).
리샘플러는 전처리와 같은 soxr HQ 다.
sharp 만 FFT 로 8 kHz 위를 잘라낸다(8 kHz 아래의 감쇠가 없다).

단계
  prepare  원본을 읽어 경로별 4초 클립을 만든다(CPU).  experiments/paper_cache/e7_clips_{묶음}.npz, .csv
  score    모델별로 로짓 차(진짜 − 가짜)를 낸다(GPU).   experiments/paper_cache/e7_scores.npz
  report   표를 만든다.                                paper/results/e7_counterfactual.csv, e7_by_group.csv

모델은 두 종류다.
  기존 체크포인트(1주차 E3 의 이름: lcnn, specrnet, rawnet2, aasist, lcnn_c1 …)
  E5 모델(experiments/e5/results/{이름}.json). 규격 통일 조건의 모델에는 같은 전처리를 건 뒤에 넣는다.

실행 예
  python paper/exp/e7_counterfactual.py prepare
  python paper/exp/e7_counterfactual.py score --old lcnn specrnet lcnn_c1 lcnn_c3 --e5 "lcnn_*"
  python paper/exp/e7_counterfactual.py report
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_train"))
sys.path.insert(0, str(ROOT / "paper" / "diag"))

CACHE = ROOT / "experiments" / "paper_cache"
RESULTS = ROOT / "paper" / "results"
E5 = ROOT / "experiments" / "e5"
SR, N = 16_000, 64_000
LOUD_DBFS = -16.6
EVAL_SEED = 20261127  # dataset.AudioDataset 의 평가용 난수와 같은 값
SETS = {  # 묶음: manifest, 라벨, 고르게 뽑을 단위, 단위당 개수, 경로
    "aihub_real": dict(manifest="manifests/v3/T2_K.csv", label="real", group="spk", per_group=100,
                       paths=["std", "via24k", "mp3_24k", "via22k", "sharp", "loud", "sharp_loud"]),
    "mlaad_fake": dict(manifest="manifests/v3/T3_M.csv", label="fake", group="system", per_group=100,
                       paths=["std", "sharp"]),
    "mailabs_real": dict(manifest="manifests/v3/T3_M.csv", label="real", group="spk", per_group=200,
                         paths=["std", "rt22k", "rt44k"]),
}
LEVEL_OF = {"loud": "std", "sharp_loud": "sharp"}  # 음량만 바꾸는 경로 → 바탕이 되는 경로


# ── 변환 ────────────────────────────────────────────────────────────────
def rs(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """전처리(librosa.load)와 같은 리샘플러. 샘플레이트가 같으면 그대로 둔다(전처리도 그렇다)."""
    import librosa

    return x if sr_in == sr_out else librosa.resample(x, orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq")


def q16(x: np.ndarray) -> np.ndarray:
    """16비트 WAV 로 저장할 때의 값.

    전처리(sf.write)가 쓴 처리본은 반올림이 아니라 내림이다: floor(x * 32768). 처리본과 표본 단위로 맞춰 보고 확인했다.
    같은 규칙을 써야 std 경로가 처리본과 같아진다.
    """
    return np.clip(np.floor(x.astype(np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def as_file(x: np.ndarray) -> np.ndarray:
    """16비트로 저장했다가 다시 읽은 것."""
    return q16(x).astype(np.float32) / 32768.0


def sharp16(x: np.ndarray, sr_in: int) -> np.ndarray:
    """8 kHz 위만 잘라내고 16 kHz 로 내린다. 8 kHz 아래는 그대로다."""
    from scipy.signal import resample

    return resample(x.astype(np.float64), int(np.ceil(len(x) * SR / sr_in))).astype(np.float32)


def full_path(name: str, x: np.ndarray, sr: int, std: np.ndarray) -> np.ndarray:
    """경로 하나를 거친 16 kHz 신호(자르기 전)."""
    from augment import apply_codec

    if name == "std":
        return std
    if name == "via24k":
        return rs(as_file(rs(x, sr, 24_000)), 24_000, SR)
    if name == "mp3_24k":
        return rs(apply_codec(as_file(rs(x, sr, 24_000)), sr=24_000, codec="mp3", bitrate="32k"), 24_000, SR)
    if name == "via22k":
        return rs(as_file(rs(x, sr, 22_050)), 22_050, SR)
    if name == "sharp":
        return sharp16(x, sr)
    if name == "rt22k":
        return rs(as_file(rs(std, SR, 22_050)), 22_050, SR)
    if name == "rt44k":
        return rs(as_file(rs(std, SR, 44_100)), 44_100, SR)
    raise KeyError(name)


def crop(y: np.ndarray, n16: int) -> tuple[np.ndarray, int]:
    """모델 입력과 같은 가운데 4초. 짧으면 뒤를 0 으로 채운다. 길이는 std 의 길이(n16)에 맞춘다."""
    y = y[:n16] if len(y) >= n16 else np.pad(y, (0, n16 - len(y)))
    valid = min(n16, N)
    if n16 > N:
        s = (n16 - N) // 2
        y = y[s:s + N]
    elif n16 < N:
        y = np.pad(y, (0, N - n16))
    return y.astype(np.float32), valid


def set_rms(y: np.ndarray, valid: int, dbfs: float) -> tuple[np.ndarray, bool]:
    """채우기 전 구간의 RMS 를 목표값으로. 잘리지 않게 최댓값을 0.999 로 묶는다(묶였으면 True)."""
    rms = float(np.sqrt(np.mean(y[:valid].astype(np.float64) ** 2)))
    if rms <= 0:
        return y, False
    g = 10 ** (dbfs / 20) / rms
    peak = float(np.abs(y).max()) * g
    limited = peak > 0.999
    if limited:
        g *= 0.999 / peak
    return (y * g).astype(np.float32), limited


def make_paths(raw_path: str, paths: list[str]) -> dict:
    x, sr = sf.read(str(ROOT / raw_path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    std = rs(x, sr, SR)
    n16 = len(std)
    out, info, cropped = {}, {"native_sr": sr, "len16k": n16}, {}
    for k in paths:
        if k in LEVEL_OF:
            continue
        cropped[k], info["valid_len"] = crop(full_path(k, x, sr, std), n16)
        out[k] = q16(cropped[k])
    for k in paths:
        if k in LEVEL_OF:
            y, info[f"{k}_limited"] = set_rms(cropped[LEVEL_OF[k]], info["valid_len"], LOUD_DBFS)
            out[k] = q16(y)
    v = info["valid_len"]
    for k in paths:
        a = out[k][:v].astype(np.float64) / 32768.0
        info[f"rms_{k}"] = float(10 * np.log10(np.mean(a ** 2) + 1e-20))
    return {"clips": out, "info": info, "std_full": q16(std)}


def prepare(args: argparse.Namespace) -> None:
    roles = pd.read_parquet(ROOT / "manifests/v3/roles.parquet", columns=["file_path", "raw_path"])
    CACHE.mkdir(parents=True, exist_ok=True)
    f = np.fft.rfftfreq(N, 1 / SR)
    for name in args.sets:
        spec = SETS[name]
        d = pd.read_csv(ROOT / spec["manifest"])
        d = d[d.label == spec["label"]]
        pick = d.groupby(spec["group"], group_keys=False).sample(n=spec["per_group"], random_state=0).reset_index(drop=True)
        pick = pick.merge(roles, on="file_path", how="left", validate="one_to_one")
        assert pick.raw_path.notna().all()
        paths = spec["paths"]
        print(f"[{name}] {len(pick)}개 ({spec['group']} {pick[spec['group']].nunique()}개 × {spec['per_group']}개). 경로 {paths}", flush=True)
        with ThreadPoolExecutor(args.threads) as ex:
            res = list(ex.map(partial(make_paths, paths=paths), pick.raw_path))

        # std 가 처리본과 같은가
        diffs = []
        for r, fp in zip(res, pick.file_path):
            ref, _ = sf.read(str(ROOT / fp), dtype="int16")
            n = min(len(ref), len(r["std_full"]))
            e = np.abs(ref[:n].astype(np.int32) - r["std_full"][:n].astype(np.int32))
            diffs.append((int(e.max()), abs(len(ref) - len(r["std_full"])), float((e > 0).mean())))
        dd = np.array(diffs)
        print(f"  std 와 처리본의 차이: 값의 최대 차 {int(dd[:, 0].max())} LSB, 값이 다른 표본 {100 * dd[:, 2].mean():.3f}%, "
              f"길이 차 최대 {int(dd[:, 1].max())}", flush=True)

        info = pd.DataFrame([r["info"] for r in res])
        clips = pd.concat([pick[["file_path", "raw_path", spec["group"]]].rename(columns={spec["group"]: "group"}), info], axis=1)
        clips["std_max_diff_lsb"] = dd[:, 0].astype(int)
        arrays = {k: np.stack([r["clips"][k] for r in res]) for k in paths}
        # 경로가 뜻한 대로 됐는지: 대역 끝의 낙차(7.6~7.9 kHz 대 6~7 kHz)
        for k in paths:
            X = np.abs(np.fft.rfft(arrays[k].astype(np.float64) / 32768.0, axis=1)) ** 2
            drop = 10 * np.log10(X[:, (f >= 7600) & (f < 7900)].mean(axis=1) + 1e-30) - 10 * np.log10(X[:, (f >= 6000) & (f < 7000)].mean(axis=1) + 1e-30)
            clips[f"edge_drop_{k}"] = drop
        clips.to_csv(CACHE / f"e7_clips_{name}.csv", index=False, encoding="utf-8-sig")
        np.savez(CACHE / f"e7_clips_{name}.npz", valid_len=info.valid_len.to_numpy(), **arrays)
        print("  음량(RMS, dBFS) 중앙값:", {k: round(float(info[f"rms_{k}"].median()), 1) for k in paths})
        print("  대역 끝 낙차(dB) 중앙값:", {k: round(float(clips[f"edge_drop_{k}"].median()), 1) for k in paths})
        lim = {k: int(info[f"{k}_limited"].sum()) for k in paths if k in LEVEL_OF}
        if lim:
            print("  최댓값에 묶여 덜 키운 클립:", lim)


# ── 채점 ────────────────────────────────────────────────────────────────
def score(args: argparse.Namespace) -> None:
    import torch

    import e3_sensitivity as e3
    import eval_e5
    from audio_conditions import harmonize

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {name: np.load(CACHE / f"e7_clips_{name}.npz") for name in args.sets}
    out_path = CACHE / "e7_scores.npz"
    store = dict(np.load(out_path)) if out_path.exists() else {}

    @torch.inference_mode()
    def logits(m, x: np.ndarray, bs: int) -> np.ndarray:
        out = []
        for i in range(0, len(x), bs):
            b = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                zz = m(b).float()
            out.append((zz[:, 1] - zz[:, 0]).double().cpu().numpy())
        return np.concatenate(out)

    def run(tag: str, m, bs: int, cond: dict | None) -> None:
        for name, z in data.items():
            valid = z["valid_len"]
            for p in SETS[name]["paths"]:
                key = f"{tag}|{name}|{p}"
                if key in store and not args.force:
                    continue
                x = z[p].astype(np.float32) / 32768.0
                if cond is not None:  # 규격 통일 조건의 모델: 학습·평가 때와 같은 전처리
                    x = np.stack([harmonize(x[i], cond, np.random.default_rng([EVAL_SEED, i]), int(valid[i])) for i in range(len(x))])
                store[key] = logits(m, x, bs)
            print(f"  {tag:34s} {name:13s} " + "  ".join(f"{p} {100 * (store[f'{tag}|{name}|{p}'] >= 0).mean():5.1f}" for p in SETS[name]["paths"]), flush=True)
        np.savez(out_path, **store)

    print("진짜로 판정한 비율(%, 문턱값 0.5)")
    for tag in args.old:
        m = e3.load_model(tag)
        run(f"old:{tag}", m, e3.ALL_MODELS[tag][2], None)
        del m
        torch.cuda.empty_cache()
    names = sorted(p.stem for p in (E5 / "results").glob("*.json"))
    for name in [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in args.e5)]:
        summary = json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))
        m = eval_e5.load_model(summary)
        run(f"e5:{name}", m, eval_e5.BATCH[summary["config"]["model"]["name"]], summary["config"].get("condition"))
        del m
        torch.cuda.empty_cache()


# ── 표 ──────────────────────────────────────────────────────────────────
def report(args: argparse.Namespace) -> None:
    import eval_e5

    store = np.load(CACHE / "e7_scores.npz")
    tags = list(dict.fromkeys(k.split("|")[0] for k in store.files))
    rows, by_group = [], []
    for tag in tags:
        kind, model = tag.split(":", 1)
        thr = np.nan
        if kind == "e5":  # 검증셋에서 정한 문턱값(표준 점검의 점수 파일에서 다시 구한다)
            if (E5 / "scores" / f"{model}__dev__clean.npz").exists():
                summary = json.loads((E5 / "results" / f"{model}.json").read_text(encoding="utf-8"))
                dev_y = (pd.read_csv(ROOT / summary["config"]["data"]["dev_manifest"], usecols=["label"]).label == "real").to_numpy().astype(int)
                thr = eval_e5.eer_threshold(dev_y, eval_e5.load_scores(f"{model}__dev__clean"))
        for name, spec in SETS.items():
            if f"{tag}|{name}|std" not in store.files:
                continue
            clips = pd.read_csv(CACHE / f"e7_clips_{name}.csv")
            for p in spec["paths"]:
                s = store[f"{tag}|{name}|{p}"]
                rows.append({"kind": kind, "model": model, "set": name, "truth": spec["label"], "path": p, "n": len(s),
                             "judged_real@0.5": 100 * float((s >= 0).mean()),
                             "judged_real@dev": 100 * float((s >= thr).mean()) if np.isfinite(thr) else np.nan,
                             "median_logit": float(np.median(s)), "dev_thr_logit": thr})
                for g, idx in clips.groupby("group").indices.items():
                    by_group.append({"kind": kind, "model": model, "set": name, "path": p, "group": g, "n": len(idx),
                                     "judged_real@0.5": 100 * float((s[idx] >= 0).mean())})
    d = pd.DataFrame(rows)
    d.round(3).to_csv(RESULTS / "e7_counterfactual.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_group).round(3).to_csv(RESULTS / "e7_by_group.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_rows", 300)
    for name, spec in SETS.items():
        part = d[d.set == name]
        if part.empty:
            continue
        print(f"\n== {name} (정답: {spec['label']}) — 진짜로 판정한 비율 %, 문턱값 0.5 ==")
        print(part.pivot_table(index=["kind", "model"], columns="path", values="judged_real@0.5", sort=False)[spec["paths"]].round(1).to_string())
    (RESULTS / "e7_tables.md").write_text(markdown(d), encoding="utf-8")
    print(f"\nwrote {RESULTS / 'e7_tables.md'}")


OLD_LABEL = {"lcnn": "LCNN, C_all", "specrnet": "SpecRNet, C_all", "rawnet2": "RawNet2, C_all", "aasist": "AASIST, C_all",
             "lcnn_c1": "LCNN, C1 (M)", "lcnn_c2": "LCNN, C2 (M+S)", "lcnn_c3": "LCNN, C3 (K+S)"}
COND_LABEL = {"raw": "그대로", "harm": "규격 통일", "aug": "증강(확률)", "aug_all": "증강(모든 표본)"}
PATH_LABEL = {
    "aihub_real": {"std": "전처리대로 (44.1k→16k)", "via24k": "24k 거침", "mp3_24k": "24k MP3 32k 거침", "via22k": "22.05k 거침",
                   "sharp": "대역 끝 채움", "loud": "음량 −16.6 dBFS", "sharp_loud": "대역 끝 채움 + 음량"},
    "mlaad_fake": {"std": "전처리대로 (22.05k→16k)", "sharp": "대역 끝 채움"},
    "mailabs_real": {"std": "그대로 (원래 16k)", "rt22k": "22.05k 왕복", "rt44k": "44.1k 왕복"},
}
SET_TITLE = {"aihub_real": "AI Hub 진짜 음성 (정답: 진짜, 100이 정답)", "mlaad_fake": "MLAAD 가짜 음성 (정답: 가짜, 0이 정답)",
             "mailabs_real": "M-AILABS 진짜 음성 (정답: 진짜, 100이 정답)"}


def model_label(kind: str, model: str) -> tuple[tuple, str]:
    """(정렬 키, 표에 적을 이름)."""
    import re

    if kind == "old":
        return (0, list(OLD_LABEL).index(model) if model in OLD_LABEL else 99, model), f"기존 {OLD_LABEL.get(model, model)}"
    m = re.match(r"^(?P<arch>[a-z0-9]+)_(?P<combo>[A-Z]+)_(?P<cond>raw|harm|aug_all|aug)_s(?P<seed>\d+)", model)
    if not m:
        return (2, 0, model), model
    combos, conds = ["MKS", "MK", "MS", "KS", "M", "K"], list(COND_LABEL)
    key = (1, m["arch"], combos.index(m["combo"]) if m["combo"] in combos else 99, conds.index(m["cond"]), int(m["seed"]))
    return key, f"{m['arch'].upper()} {m['combo']} {COND_LABEL[m['cond']]}" + (f" (시드 {m['seed']})" if m["seed"] != "0" else "")


def markdown(d: pd.DataFrame) -> str:
    """문서에 넣을 표. 묶음마다 모델 × 경로, 값은 진짜로 판정한 비율(%, 문턱값 0.5)."""
    md = ["# E7 반사실 실험: 진짜로 판정한 비율 (%), 문턱값 0.5\n",
          "같은 클립을 경로만 바꿔 다시 만든 것이다. 정답은 경로와 상관없이 같다.\n"]
    models = sorted({(r.kind, r.model) for r in d.itertuples()}, key=lambda km: model_label(*km)[0])
    for name, spec in SETS.items():
        part = d[d.set == name]
        if part.empty:
            continue
        paths = spec["paths"]
        md += [f"\n## {SET_TITLE[name]}, 클립 {int(part.n.iloc[0]):,}개\n",
               "| 모델 | " + " | ".join(PATH_LABEL[name][p] for p in paths) + " |", "|---|" + "---:|" * len(paths)]
        for kind, model in models:
            row = part[(part.kind == kind) & (part.model == model)].set_index("path")["judged_real@0.5"]
            if row.empty:
                continue
            md.append(f"| {model_label(kind, model)[1]} | " + " | ".join(f"{row[p]:.1f}" for p in paths) + " |")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    a.add_argument("--threads", type=int, default=4)
    b = sub.add_parser("score")
    b.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    b.add_argument("--old", nargs="*", default=["lcnn", "specrnet", "rawnet2", "aasist", "lcnn_c1", "lcnn_c2", "lcnn_c3"])
    b.add_argument("--e5", nargs="*", default=["*"], help="E5 실험 이름 패턴")
    b.add_argument("--force", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"prepare": prepare, "score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
