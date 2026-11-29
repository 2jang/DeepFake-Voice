"""E8 보조 점검: 입력을 한 가지만 바꿔 다시 채점한다.

  repeat  4초보다 짧은 클립을 0 으로 채우지 않고 처음부터 되풀이해 4초를 만든다(ASVspoof 기준선들이 쓰는 방식).
          대상: 4초보다 짧은 클립 전부 (T1_S, T2_K, T3_M, In-the-Wild, ASVspoof 2019 LA)
          질문: 0 으로 채우는 방식이 수치를 얼마나 바꾸는가. 짧은 클립과 긴 클립의 EER 이 다른 것이 채움 때문인가
  edge1   전처리가 16kHz 로 내릴 때 남기는 대역 끝 감쇠를 한 번 건다(audio_conditions.one_pass, 표준 점검의 섭동과 같다).
  rt22k   16k → 22.05k → 16k 왕복(E7 의 rt22k 와 같은 처리). 감쇠가 두 번 걸려 더 깊다.
          대상: ASVspoof 2019 LA 의 진짜 음성 전부
          질문: 진짜 음성에 그 흔적만 넣어도 판정이 바뀌는가(e8_tables.md 표 5 의 관찰을 직접 확인)
  zero    지금 방식(0 채움)을 이 스크립트의 경로로 다시 채점한다. 기존 점수와 같은지 보는 점검용이다(--limit 과 함께)

  score   experiments/e5/scores_variants/{이름}__{셋}__{변형}.npz (idx: manifest 의 행 번호, logit: 진짜 − 가짜)   GPU
          --limit 을 주면 표본만 채점해 experiments/paper_cache/e8_variants_test/ 에 쓴다
  check   zero 변형의 표본 점수를 기존 점수와 견준다
  report  paper/results/e8_variants.csv, e8_variants.md                                                        CPU

모델은 E5 의 LCNN 16개(검증 EER 로 고른 가중치)다. 규격 통일 조건의 모델에는 같은 전처리를 건 뒤에 넣는다.
되풀이로 채우면 0 인 구간이 없으므로 음량 정규화는 4초 전체로 한다.

실행
  python paper/exp/e8_variants.py score --variants zero --limit 300      # 경로 점검
  python paper/exp/e8_variants.py check
  python paper/exp/e8_variants.py score                                  # repeat, edge1, rt22k
  python paper/exp/e8_variants.py report
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "03_train"))
sys.path.insert(0, str(ROOT / "paper" / "diag"))

E5 = ROOT / "experiments" / "e5"
OUT = E5 / "scores_variants"
TEST_OUT = ROOT / "experiments" / "paper_cache" / "e8_variants_test"
RESULTS = ROOT / "paper" / "results"
SR, N = 16000, 64000
EVAL_SEED = 20261127  # dataset.AudioDataset 의 평가용 난수와 같은 값
MANIFEST = {"T1": "manifests/v3/T1_S.csv", "T2": "manifests/v3/T2_K.csv", "T3": "manifests/v3/T3_M.csv",
            "ITW": "manifests/e8/ITW.csv", "ASV19": "manifests/e8/ASV19.csv"}
TITLE = {"T1": "T1_S", "T2": "T2_K", "T3": "T3_M", "ITW": "In-the-Wild", "ASV19": "ASVspoof 2019 LA"}
VARIANTS = ["repeat", "edge1", "rt22k", "zero"]
EDGE_TITLE = {"edge1": "감쇠 1회", "rt22k": "22.05k 왕복"}
E5_DEFAULT = ["lcnn_*_s0", "lcnn_*_s0_pilot"]


def e5_names(patterns: list[str]) -> list[str]:
    names = sorted(p.stem for p in (E5 / "results").glob("*.json"))
    return [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in patterns)]


def summary_of(name: str) -> dict:
    return json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))


def manifests(sets: list[str]) -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(ROOT / MANIFEST[s]) for s in sets if (ROOT / MANIFEST[s]).exists()}


def targets(variant: str, s: str, m: pd.DataFrame) -> np.ndarray:
    """그 변형으로 다시 채점할 행 번호."""
    if variant in ("repeat", "zero"):
        return np.flatnonzero((m.duration_sec < N / SR).to_numpy())
    if variant in EDGE_TITLE:
        return np.flatnonzero((m.label == "real").to_numpy()) if s == "ASV19" else np.array([], dtype=int)
    raise KeyError(variant)


def path(name: str, s: str, variant: str, test: bool = False) -> Path:
    return (TEST_OUT if test else OUT) / f"{name}__{s}__{variant}.npz"


class Variant(Dataset):
    """dataset.AudioDataset 의 평가 경로와 같고, 변형 하나만 다르다."""

    def __init__(self, variant: str, idx: np.ndarray, files: np.ndarray, condition: dict | None):
        self.variant, self.idx, self.files, self.condition = variant, idx, files[idx], condition

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> torch.Tensor:
        import soundfile as sf

        from audio_conditions import harmonize, one_pass, quantize16, roundtrip

        wav, sr = sf.read(str(ROOT / str(self.files[i]).replace("\\", "/")), dtype="float32")
        assert sr == SR, (self.files[i], sr)
        if wav.ndim > 1:
            wav = wav[:, 0]
        if self.variant in EDGE_TITLE:  # 파일 전체에 건 뒤에 자른다. 파일로 저장한 것처럼 16비트로 내린다
            wav = quantize16(one_pass(wav) if self.variant == "edge1" else roundtrip(wav, 22050))
        valid = min(len(wav), N)  # 0 으로 채우기 전의 길이
        if len(wav) > N:
            start = (len(wav) - N) // 2
            wav = wav[start:start + N]
        elif len(wav) < N:
            if self.variant == "repeat" and len(wav):
                wav, valid = np.tile(wav, N // len(wav) + 1)[:N], N
            else:
                wav = np.pad(wav, (0, N - len(wav)))
        if self.condition is not None:
            wav = harmonize(wav, self.condition, np.random.default_rng([EVAL_SEED, int(self.idx[i])]), valid)
        return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))


def score(args: argparse.Namespace) -> None:
    import eval_e5 as ev

    test = bool(args.limit)
    (TEST_OUT if test else OUT).mkdir(parents=True, exist_ok=True)
    man = manifests(args.sets)
    jobs = []
    for s, m in man.items():
        for v in args.variants:
            idx = targets(v, s, m)
            if args.limit and len(idx) > args.limit:
                idx = np.sort(np.random.default_rng(0).choice(idx, args.limit, replace=False))
            if len(idx):
                jobs.append((s, v, idx))
    if any(v == "zero" for _, v, _ in jobs) and not test:
        raise SystemExit("zero 는 점검용이다. --limit 과 함께 쓴다")

    groups: dict[str, list[tuple[str, dict | None]]] = {}  # 전처리가 같은 모델끼리 묶는다
    for name in e5_names(args.e5):
        cond = summary_of(name)["config"].get("condition")
        groups.setdefault(json.dumps(cond, sort_keys=True), []).append((name, cond))

    for key, members in groups.items():
        todo = [j for j in jobs if args.force or any(not path(n, j[0], j[1], test).exists() for n, _ in members)]
        if not todo:
            continue
        cond = members[0][1]
        models = [(n, ev.load_model(summary_of(n))) for n, _ in members
                  if args.force or not all(path(n, s, v, test).exists() for s, v, _ in todo)]
        ds = ConcatDataset([Variant(v, idx, man[s].file_path.to_numpy(), cond) for s, v, idx in todo])
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
        print(f"묶음(전처리 {key}): 모델 {len(models)}개, " + ", ".join(f"{s}/{v} {len(idx):,}개" for s, v, idx in todo), flush=True)
        out = {n: [] for n, _ in models}
        done = 0
        with torch.inference_mode():
            for wav in dl:
                wav = wav.to(ev.dev)
                for n, m in models:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(ev.dev.type == "cuda")):
                        z = m(wav)
                    z = z.float()
                    out[n].append((z[:, 1] - z[:, 0]).double().cpu().numpy())
                done += len(wav)
                if done % (args.batch * 40) == 0:
                    print(f"  {done:,} / {len(ds):,}", flush=True)
        ends = np.cumsum([len(idx) for _, _, idx in todo])
        for n, chunks in out.items():
            logit = np.concatenate(chunks)
            for (s, v, idx), lo, hi in zip(todo, np.r_[0, ends[:-1]], ends):
                np.savez_compressed(path(n, s, v, test), idx=idx, logit=logit[lo:hi])
        del models
        torch.cuda.empty_cache()


def check(args: argparse.Namespace) -> None:
    import eval_e5 as ev

    worst = 0.0
    for name in e5_names(args.e5):
        for s in args.sets:
            p = path(name, s, "zero", test=True)
            if not p.exists():
                continue
            with np.load(p) as z:
                d = np.abs(z["logit"] - ev.load_scores(f"{name}__{s}__clean")[z["idx"]])
            worst = max(worst, float(d.max()))
            print(f"{name:28s} {s:6s} n={len(d):4d}  최대 차 {d.max():.4f}  평균 차 {d.mean():.4f}")
    print(f"\n가장 큰 차(로짓): {worst:.4f}")


def report(args: argparse.Namespace) -> None:
    from scipy.stats import spearmanr

    import e7_counterfactual as e7
    import eval_e5 as ev

    man = manifests(args.sets)
    y = {s: (m.label == "real").to_numpy().astype(int) for s, m in man.items()}
    short = {s: (m.duration_sec < N / SR).to_numpy() for s, m in man.items()}
    dur = {s: m.duration_sec.to_numpy() for s, m in man.items()}

    def eer(yy: np.ndarray, sc: np.ndarray) -> float:
        return 100 * ev.eer_fast(yy, sc) if 0 < yy.sum() < len(yy) else np.nan

    rows, edge, within, attack = [], [], [], []
    for name in e5_names(args.e5):
        summary = summary_of(name)
        dev_y = (pd.read_csv(ROOT / summary["config"]["data"]["dev_manifest"], usecols=["label"]).label == "real").to_numpy().astype(int)
        thr = ev.eer_threshold(dev_y, ev.load_scores(f"{name}__dev__clean"))  # 0 채움으로 정한 검증 문턱값
        for s in man:
            base = ev.load_scores(f"{name}__{s}__clean")
            assert len(base) == len(y[s]), (name, s)
            sh, yy = short[s], y[s]
            row = {"model": name, "set": s, "n_short_real": int((sh & (yy == 1)).sum()), "n_short_fake": int((sh & (yy == 0)).sum()),
                   "eer_zero": eer(yy, base), "eer_full": eer(yy[~sh], base[~sh]), "eer_short_zero": eer(yy[sh], base[sh])}
            scores = {"zero": base}
            p = path(name, s, "repeat")
            if p.exists():
                with np.load(p) as z:
                    assert np.array_equal(z["idx"], np.flatnonzero(sh)), (name, s)
                    rep = base.copy()
                    rep[z["idx"]] = z["logit"]
                scores["repeat"] = rep
                row.update({"eer_repeat": eer(yy, rep), "eer_short_repeat": eer(yy[sh], rep[sh])})
            for tag, sc in scores.items():
                for lab, k in (("real", 1), ("fake", 0)):
                    a = sh & (yy == k)
                    hit = (sc[a] >= thr) if k == 1 else (sc[a] < thr)
                    hit05 = (sc[a] >= 0) if k == 1 else (sc[a] < 0)
                    row[f"short_{lab}_kept@dev_{tag}"] = 100 * float(hit.mean()) if a.any() else np.nan
                    row[f"short_{lab}_kept@0.5_{tag}"] = 100 * float(hit05.mean()) if a.any() else np.nan
                    # 채워진 클립 안에서 길이(= 채운 양)와 점수의 순위 상관
                    row[f"rho_dur_{lab}_{tag}"] = float(spearmanr(dur[s][a], sc[a])[0]) if a.sum() > 10 else np.nan
            rows.append(row)
            # 구성의 차이를 빼고 본다: 같은 합성기 계열(가짜) / 같은 화자(진짜) 안에서 긴 클립과 짧은 클립의 판정
            if s == "T3" and "repeat" in scores:
                for lab, col in (("fake", "system"), ("real", "spk")):
                    pos = np.flatnonzero((man[s].label == lab).to_numpy())
                    keys = man[s][col].to_numpy()[pos]
                    for key in pd.unique(keys):
                        ii = pos[keys == key]
                        s_, f_ = ii[sh[ii]], ii[~sh[ii]]
                        if len(s_) >= 15 and len(f_) >= 15:
                            within.append({"model": name, "set": s, "label": lab, "group": key, "n_full": len(f_), "n_short": len(s_),
                                           "judged_real_full": 100 * float((base[f_] >= thr).mean()),
                                           "judged_real_short_zero": 100 * float((base[s_] >= thr).mean()),
                                           "judged_real_short_repeat": 100 * float((scores["repeat"][s_] >= thr).mean())})
            # ASVspoof 의 공격별 판정이 채우는 방식에 달려 있는지 본다(e8_tables.md 표 5 와 같은 모양)
            if s == "ASV19" and "repeat" in scores:
                grp = man[s].group.to_numpy()
                real_idx = np.flatnonzero(yy == 1)
                for key in pd.unique(grp):
                    ii = np.flatnonzero(grp == key)
                    item = {"model": name, "group": key, "label": man[s].label.iloc[ii[0]], "n": len(ii),
                            "judged_real@0.5_zero": 100 * float((base[ii] >= 0).mean()),
                            "judged_real@0.5_repeat": 100 * float((scores["repeat"][ii] >= 0).mean()),
                            "median_logit_zero": float(np.median(base[ii])),
                            "median_logit_repeat": float(np.median(scores["repeat"][ii]))}
                    if item["label"] == "fake":  # 공격 하나 대 진짜 전체
                        yv = np.r_[np.ones(len(real_idx), int), np.zeros(len(ii), int)]
                        for tag, sc in scores.items():
                            item[f"eer_vs_real_{tag}"] = 100 * ev.eer_fast(yv, np.r_[sc[real_idx], sc[ii]])
                    attack.append(item)
            for v in EDGE_TITLE:
                p = path(name, s, v)
                if not p.exists():
                    continue
                with np.load(p) as z:
                    idx, new = z["idx"], z["logit"]
                old = base[idx]
                edge.append({"model": name, "set": s, "variant": v, "n": len(idx),
                             "judged_real@0.5_std": 100 * float((old >= 0).mean()), "judged_real@0.5_new": 100 * float((new >= 0).mean()),
                             "judged_real@dev_std": 100 * float((old >= thr).mean()), "judged_real@dev_new": 100 * float((new >= thr).mean()),
                             "median_logit_std": float(np.median(old)), "median_logit_new": float(np.median(new)),
                             "moved_down_%": 100 * float((new < old).mean())})
    # 표도 CSV 와 같은 반올림 값으로 만든다
    d, e, w, at = (pd.DataFrame(x).round(3) for x in (rows, edge, within, attack))
    if d.empty:
        print("점수가 없다")
        return
    d.to_csv(RESULTS / "e8_variants.csv", index=False, encoding="utf-8-sig")
    if len(e):
        e.to_csv(RESULTS / "e8_variants_edge.csv", index=False, encoding="utf-8-sig")
    if len(w):
        w.to_csv(RESULTS / "e8_variants_within.csv", index=False, encoding="utf-8-sig")
    if len(at):
        at.to_csv(RESULTS / "e8_variants_attack.csv", index=False, encoding="utf-8-sig")

    order = sorted(d.model.unique(), key=lambda n: e7.model_label("e5", n)[0])
    label = {n: e7.model_label("e5", n)[1] for n in order}
    sets = [s for s in MANIFEST if s in man]
    have = "eer_repeat" in d.columns
    cell = d.set_index(["model", "set"])

    def arrow(a: float, b: float, digits: int = 1) -> str:
        return "—" if pd.isna(a) or pd.isna(b) else f"{a:.{digits}f} → {b:.{digits}f}"

    md = ["# E8 보조 점검: 짧은 클립을 채우는 방식, 대역 끝 왕복\n",
          "모델 입력은 가운데 4초다. 4초보다 짧은 클립은 지금까지 뒤를 0 으로 채웠다('0 채움').",
          "'되풀이'는 같은 클립을 처음부터 되풀이해 4초를 만든 것이다. 4초 이상인 클립의 입력은 두 방식에서 같다.",
          "칸의 'a → b'는 0 채움 → 되풀이다. 모델은 E5 의 LCNN 16개(검증 EER 로 고른 가중치)다.\n",
          "\n## 표 1. 4초보다 짧은 클립의 수\n", "| 셋 | 진짜 | 가짜 | 진짜 가운데 | 가짜 가운데 |", "|---|---:|---:|---:|---:|"]
    for s in sets:
        r = cell.loc[(order[0], s)]
        md.append(f"| {TITLE[s]} | {int(r.n_short_real):,} | {int(r.n_short_fake):,} | "
                  f"{100 * r.n_short_real / y[s].sum():.0f}% | {100 * r.n_short_fake / (1 - y[s]).sum():.0f}% |")
    if have:
        md += ["\n## 표 2. 전체 EER (%): 0 채움 → 되풀이\n", "| 모델 | " + " | ".join(TITLE[s] for s in sets) + " |", "|---|" + "---:|" * len(sets)]
        for n in order:
            md.append(f"| {label[n]} | " + " | ".join(arrow(cell.loc[(n, s)].eer_zero, cell.loc[(n, s)].eer_repeat) for s in sets) + " |")
        md += ["\n## 표 3. 길이로 나눈 EER (%)\n", "'4초 미만'은 0 채움 → 되풀이다.\n",
               "| 모델 | " + " | ".join(f"{TITLE[s]} 4초 이상 | 4초 미만" for s in sets) + " |", "|---|" + "---:|---:|" * len(sets)]
        for n in order:
            md.append(f"| {label[n]} | " + " | ".join(
                f"{cell.loc[(n, s)].eer_full:.1f} | {arrow(cell.loc[(n, s)].eer_short_zero, cell.loc[(n, s)].eer_short_repeat)}" for s in sets) + " |")
        md += ["\n## 표 4. 4초보다 짧은 클립의 판정 (%): 0 채움 → 되풀이\n",
               "검증 문턱값(0 채움으로 정한 값)에서 진짜를 진짜로 / 가짜를 가짜로 판정한 비율이다.\n",
               "| 모델 | " + " | ".join(f"{TITLE[s]} 진짜 | 가짜" for s in sets) + " |", "|---|" + "---:|---:|" * len(sets)]
        for n in order:
            md.append(f"| {label[n]} | " + " | ".join(
                f"{arrow(cell.loc[(n, s)]['short_real_kept@dev_zero'], cell.loc[(n, s)]['short_real_kept@dev_repeat'], 0)} | "
                f"{arrow(cell.loc[(n, s)]['short_fake_kept@dev_zero'], cell.loc[(n, s)]['short_fake_kept@dev_repeat'], 0)}" for s in sets) + " |")
        md += ["\n## 표 5. 짧은 클립 안에서 길이와 점수의 순위 상관: 0 채움 → 되풀이\n",
               "같은 라벨의 4초 미만 클립만으로 냈다. 양수면 길수록(0 채움에서는 채운 양이 적을수록) 진짜 쪽 점수다.\n",
               "| 모델 | " + " | ".join(f"{TITLE[s]} 진짜 | 가짜" for s in sets) + " |", "|---|" + "---:|---:|" * len(sets)]
        for n in order:
            md.append(f"| {label[n]} | " + " | ".join(
                f"{arrow(cell.loc[(n, s)].rho_dur_real_zero, cell.loc[(n, s)].rho_dur_real_repeat, 2)} | "
                f"{arrow(cell.loc[(n, s)].rho_dur_fake_zero, cell.loc[(n, s)].rho_dur_fake_repeat, 2)}" for s in sets) + " |")
    if len(e):
        vs = [v for v in EDGE_TITLE if (e.variant == v).any()]
        q = e.set_index(["model", "variant"])
        md += ["\n## 표 6. ASVspoof 2019 LA 의 진짜 음성에 대역 끝 흔적을 넣었을 때\n",
               f"진짜 음성 {int(e.n.iloc[0]):,}개에 대역 끝 감쇠만 넣었다. 말소리와 화자는 그대로다.",
               "'감쇠 1회'는 전처리가 16kHz 로 내릴 때 남기는 감쇠를 한 번 건 것이고, '22.05k 왕복'은 16k → 22.05k → 16k 로 두 번 걸린 것이다.",
               "칸은 검증 문턱값에서 진짜로 판정한 비율(%)과 점수(로짓 차)의 중앙값이고, '그대로 → 바꾼 뒤'다. 괄호 안은 문턱값 0.5 의 비율이다.\n",
               "| 모델 | " + " | ".join(f"{EDGE_TITLE[v]}: 진짜 판정 | 점수의 중앙값" for v in vs) + " |", "|---|" + "---:|---:|" * len(vs)]
        for n in order:
            if (n, vs[0]) not in q.index:
                continue
            cells = []
            for v in vs:
                r = q.loc[(n, v)]
                cells.append(f"{arrow(r['judged_real@dev_std'], r['judged_real@dev_new'])} ({arrow(r['judged_real@0.5_std'], r['judged_real@0.5_new'])}) | "
                             f"{r.median_logit_std:+.1f} → {r.median_logit_new:+.1f}")
            md.append(f"| {label[n]} | " + " | ".join(cells) + " |")
    if len(w):
        md += ["\n## 표 7. T3_M: 같은 묶음 안에서 긴 클립과 짧은 클립\n",
               "가짜는 같은 합성기 계열 안에서, 진짜는 같은 화자 안에서 견줬다. 긴 클립과 짧은 클립이 각각 15개 이상인 묶음만 썼다.",
               "칸은 검증 문턱값에서 진짜로 판정한 비율(%)이고 '4초 이상 → 4초 미만(0 채움) → 4초 미만(되풀이)'다. 묶음마다 낸 값을 짧은 클립의 수로 가중해 평균했다.",
               "괄호 안은 0 채움에서 짧은 클립이 긴 클립보다 정답 쪽으로 판정된 묶음의 수다(가짜는 덜 진짜로, 진짜는 더 진짜로).\n",
               "| 모델 | 가짜 (0이 정답) | 진짜 (100이 정답) |", "|---|---:|---:|"]
        for n in order:
            cells = []
            for lab in ("fake", "real"):
                q = w[(w.model == n) & (w.label == lab)]
                if q.empty:
                    cells.append("—")
                    continue
                avg = [np.average(q[c], weights=q.n_short) for c in ("judged_real_full", "judged_real_short_zero", "judged_real_short_repeat")]
                better = (q.judged_real_short_zero < q.judged_real_full) if lab == "fake" else (q.judged_real_short_zero > q.judged_real_full)
                cells.append(f"{avg[0]:.1f} → {avg[1]:.1f} → {avg[2]:.1f} ({int(better.sum())}/{len(q)})")
            md.append(f"| {label[n]} | " + " | ".join(cells) + " |")
    gf_path = RESULTS / "e8_group_format.csv"
    if len(at) and gf_path.exists():
        gf = pd.read_csv(gf_path)
        gf = gf[(gf.set == "ASV19") & (gf.label == "fake")].set_index("group").edge_drop_db_median.sort_values()
        attacks = list(gf.index)
        md += ["\n## 표 8. ASVspoof 2019 LA: 되풀이로 채웠을 때의 공격별 판정\n",
               "e8_tables.md 표 5 를 되풀이 채움으로 다시 낸 것이다. 공격을 대역 끝 낙차가 깊은 순서로 놓았다(괄호 안이 낙차, dB).",
               "칸은 진짜로 판정한 비율(%, 문턱값 0.5)이다. 마지막 열은 낙차와 점수(로짓 차의 중앙값)의 순위 상관이고 '0 채움 → 되풀이'다.\n",
               "| 모델 | 진짜 음성 | " + " | ".join(f"{k} ({gf[k]:.1f})" for k in attacks) + " | 순위 상관 |",
               "|---|" + "---:|" * (len(attacks) + 2)]
        for n in order:
            q = at[at.model == n].set_index("group")
            if not set(attacks) <= set(q.index):
                continue
            rho = [spearmanr(gf[attacks], q[c][attacks])[0] for c in ("median_logit_zero", "median_logit_repeat")]
            md.append(f"| {label[n]} | {q['judged_real@0.5_repeat']['bonafide']:.0f} | "
                      + " | ".join(f"{q['judged_real@0.5_repeat'][k]:.0f}" for k in attacks) + f" | {rho[0]:+.2f} → {rho[1]:+.2f} |")
        names = sorted(attacks)
        md += ["\n## 표 9. ASVspoof 2019 LA: 되풀이로 채웠을 때의 공격별 EER (%)\n",
               "공격 하나의 가짜와 진짜 전체로 낸 EER 이다. 0 채움의 값은 e8_tables.md 표 3 에 있다.\n",
               "| 모델 | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for n in order:
            q = at[at.model == n].set_index("group")
            if set(names) <= set(q.index):
                md.append(f"| {label[n]} | " + " | ".join(f"{q.eer_vs_real_repeat[k]:.1f}" for k in names) + " |")
    out = RESULTS / "e8_variants.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("score", "check", "report"):
        a = sub.add_parser(cmd)
        a.add_argument("--sets", nargs="+", default=list(MANIFEST), choices=list(MANIFEST))
        a.add_argument("--e5", nargs="*", default=E5_DEFAULT, help="E5 실험 이름 패턴")
        if cmd == "score":
            a.add_argument("--variants", nargs="+", default=["repeat", "edge1", "rt22k"], choices=VARIANTS)
            a.add_argument("--limit", type=int, default=0, help="셋·변형마다 이 개수만 뽑아 시험한다")
            a.add_argument("--batch", type=int, default=256)
            a.add_argument("--workers", type=int, default=6)
            a.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"score": score, "check": check, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
