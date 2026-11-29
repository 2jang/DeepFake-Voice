"""E5 모델의 표준 점검: 평가셋 × 섭동, 자연 실험, 출처별 분해.

학습이 끝난 실험(experiments/e5/results/{이름}.json 이 있는 것)을 받아 다음을 잰다.
  1. 평가셋(T1_S, T2_K, T3_M) × 섭동(perturb.SUITE). 모델이 쓰는 전처리(condition)는 섭동 뒤에 그대로 건다.
       EER, 그리고 고정 문턱값(0.5, 검증셋에서 정한 값)에서 진짜·가짜를 각각 맞힌 비율
  2. 자연 실험(P_natural_sr): 같은 화자의 진짜 음성을 원본 샘플레이트별로 얼마나 진짜로 판정하는가
  3. 섭동 없는 조건에서 합성기별·화자별 정답률

점수는 두 로짓의 차(진짜 − 가짜)를 그대로 쓴다. P(real) = sigmoid(차) 이므로 순위는 같다.
확률로 바꾸면 값이 1 에 몰려 동점이 된다. bf16 softmax 는 평가셋 점수의 31~99% 가 정확히 1.0 이었고,
64비트 시그모이드로도 차가 37 을 넘으면 1.0 이 된다(시험 학습에서 평가셋에 따라 0~24%).
동점이 많으면 EER 이 50% 쪽으로 쏠린다. 그래서 차를 저장하고, 문턱값도 차로 둔다.
  문턱값 0.5  = 차 0
  검증 문턱값 = 검증셋의 EER 지점의 차 (여기서 다시 구한다. 표에는 확률로 바꾼 값도 적는다)

점수는 experiments/e5/scores/ 에 쌓이고 이어 돌릴 수 있다.
출력: paper/results/e5_eval.csv, e5_natural_sr.csv, e5_by_group.csv (실험 이름이 행에 들어간다)

실행 예
  python paper/exp/eval_e5.py --exp lcnn_KS_raw_s0_pilot lcnn_KS_harm_s0_pilot lcnn_KS_aug_s0_pilot
  python paper/exp/eval_e5.py --all --conds clean soxr_1pass_q16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import ConcatDataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_train"))
sys.path.insert(0, str(ROOT / "paper" / "diag"))

import perturb  # noqa: E402
from common import bootstrap_ci, eer_fast  # noqa: E402  (paper/diag)
from dataset import AudioDataset  # noqa: E402
from metrics import class_rates  # noqa: E402
from models import get_model  # noqa: E402

E5 = ROOT / "experiments" / "e5"
RESULTS = ROOT / "paper" / "results"
TESTS = {"T1": "manifests/v3/T1_S.csv", "T2": "manifests/v3/T2_K.csv", "T3": "manifests/v3/T3_M.csv"}
PROBE = "manifests/v3/P_natural_sr.csv"
PROBE_PER_SR = 1000
BATCH = {"lcnn": 256, "specrnet": 256, "rawnet2": 64, "aasist": 24}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(summary: dict) -> torch.nn.Module:
    cfg = summary["config"]
    m = get_model(cfg["model"]["name"], num_samples=cfg["data"]["num_samples"])
    st = torch.load(E5 / "checkpoints" / f"{summary['experiment']}_best.pt", map_location="cpu", weights_only=True)
    consume_prefix_in_state_dict_if_present(st, "_orig_mod.")
    m.load_state_dict(st)
    return m.eval().to(dev)


@torch.no_grad()
def score_all(model, summary: dict, jobs: dict[str, tuple[Path, str]], workers: int) -> None:
    """jobs: 저장 이름 → (manifest, 섭동). 아직 저장되지 않은 것만 계산한다.

    평가셋 × 섭동을 하나의 데이터 로더로 이어 붙여 돌린다. Windows 에서는 로더를 만들 때마다
    워커를 새로 띄우는 데 수십 초가 들기 때문에, 조합마다 로더를 따로 만들면 대부분의 시간이 거기에 든다.
    """
    cfg = summary["config"]
    todo = {k: v for k, v in jobs.items() if not has_logits(k)}
    if not todo:
        return
    parts = [AudioDataset(m, cfg["data"]["num_samples"], is_train=False, condition=cfg.get("condition"),
                          pre_transform=perturb.get(c), pad_mode=cfg["data"].get("pad_mode", "zero"))
             for m, c in todo.values()]
    dl = DataLoader(ConcatDataset(parts), batch_size=BATCH[cfg["model"]["name"]], shuffle=False, num_workers=workers)
    out = []
    for wav, _ in dl:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits = model(wav.to(dev))
        z = logits.float()
        out.append((z[:, 1] - z[:, 0]).double().cpu().numpy())  # sigmoid 를 씌우면 softmax 의 P(real)
    logit = np.concatenate(out)
    ends = np.cumsum([len(p) for p in parts])
    for key, lo, hi in zip(todo, np.r_[0, ends[:-1]], ends):
        np.savez_compressed(E5 / "scores" / f"{key}.npz", logit=logit[lo:hi])


def has_logits(key: str) -> bool:
    """로짓 차로 저장된 점수 파일이 있는가. 예전 형식(확률, 'scores')은 없는 것으로 보고 다시 계산한다."""
    path = E5 / "scores" / f"{key}.npz"
    if not path.exists():
        return False
    with np.load(path) as f:
        return "logit" in f.files


def load_scores(key: str) -> np.ndarray:
    """로짓 차(진짜 − 가짜). 0 이상이면 P(real) >= 0.5."""
    with np.load(E5 / "scores" / f"{key}.npz") as f:
        return f["logit"]


def to_prob(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def eer_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """FNR 과 FPR 이 가장 가까워지는 문턱값(점수 >= 문턱값이면 진짜). 동점은 한 묶음으로 본다.

    점수와 같은 단위(로짓 차)로 돌려준다.
    """
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    last = np.r_[ss[1:] != ss[:-1], True]
    fnr = 1 - np.cumsum(ys)[last] / ys.sum()
    fpr = np.cumsum(1 - ys)[last] / (len(ys) - ys.sum())
    return float(ss[last][int(np.argmin(np.abs(fnr - fpr)))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=[])
    ap.add_argument("--all", action="store_true", help="results/ 에 있는 실험 전부")
    ap.add_argument("--conds", nargs="+", default=perturb.SUITE)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out-tag", default="", help="출력 파일 이름에 붙일 표시(예: pilot)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)

    names = sorted(p.stem for p in (E5 / "results").glob("*.json")) if args.all else args.exp
    tests = {t: pd.read_csv(ROOT / f) for t, f in TESTS.items()}
    probe = pd.read_csv(ROOT / PROBE)
    probe = pd.concat([g.sample(n=min(PROBE_PER_SR, len(g)), random_state=0) for _, g in probe.groupby("original_sr")])
    probe_path = E5 / "scores" / "P_natural_sr_sample.csv"
    probe.to_csv(probe_path, index=False)

    rows, nat, grp = [], [], []
    for name in names:
        summary = json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))
        model = load_model(summary)
        dev_manifest = ROOT / summary["config"]["data"]["dev_manifest"]
        dev_y = (pd.read_csv(dev_manifest, usecols=["label"]).label == "real").to_numpy().astype(int)
        jobs = {f"{name}__dev__clean": (dev_manifest, "clean"), f"{name}__P__clean": (probe_path, "clean")}
        jobs.update({f"{name}__{t}__{c}": (ROOT / TESTS[t], c) for t in TESTS for c in args.conds})
        score_all(model, summary, jobs, args.workers)
        dev_s = load_scores(f"{name}__dev__clean")
        thr = eer_threshold(dev_y, dev_s)
        meta = {"experiment": name, "model": summary["model"], "combo": summary["data_combo"],
                "condition": "harm" if summary["config"].get("condition") is not None
                else "raw" if summary["config"].get("format_aug") is None
                else "aug_all" if summary["config"]["format_aug"].get("band", {}).get("prob") == 1.0 else "aug",
                "seed": summary["seed"]}
        for t, d in tests.items():
            y = (d.label == "real").to_numpy().astype(int)
            for cond in args.conds:
                s = load_scores(f"{name}__{t}__{cond}")
                lo, hi = bootstrap_ci(y, s, args.boot) if args.boot else (np.nan, np.nan)
                r05, rdv = class_rates(y, s, 0.0), class_rates(y, s, thr)  # 차 0 = 확률 0.5
                rows.append({**meta, "dev_eer": 100 * eer_fast(dev_y, dev_s), "dev_thr": to_prob(thr),
                             "dev_thr_logit": thr,
                             "test": t, "cond": cond, "n": len(y),
                             "eer": 100 * eer_fast(y, s), "eer_lo": 100 * lo, "eer_hi": 100 * hi,
                             "real_kept@0.5": 100 * r05["real_acc"], "fake_kept@0.5": 100 * r05["fake_acc"],
                             "real_kept@dev": 100 * rdv["real_acc"], "fake_kept@dev": 100 * rdv["fake_acc"]})
                print(f"{name:32s} {t} {cond:16s} EER {rows[-1]['eer']:6.2f}  "
                      f"real/fake kept @0.5 {rows[-1]['real_kept@0.5']:5.1f}/{rows[-1]['fake_kept@0.5']:5.1f}", flush=True)
                if cond == "clean":  # 출처별 분해
                    # CommonVoice 는 화자 정보가 없어 파일 하나가 화자 하나로 적혀 있다. 한 묶음으로 본다.
                    spk = d.spk.fillna("").where(d.source != "cv", "*")
                    key = np.where(d.label == "real", d.source + ":" + spk, d.source + ":" + d.system.fillna(""))
                    for k in sorted(set(key)):
                        mk = key == k
                        grp.append({**meta, "test": t, "label": d.label[mk].iloc[0], "group": k, "n": int(mk.sum()),
                                    "judged_real@0.5": 100 * float((s[mk] >= 0.0).mean()),
                                    "judged_real@dev": 100 * float((s[mk] >= thr).mean()),
                                    "median_logit": float(np.median(s[mk]))})
        # 자연 실험: 같은 화자의 진짜 음성, 원본 샘플레이트만 다름
        s = load_scores(f"{name}__P__clean")
        for sr, idx in probe.reset_index(drop=True).groupby("original_sr").indices.items():
            nat.append({**meta, "native_sr": int(sr), "n": len(idx),
                        "judged_real@0.5": 100 * float((s[idx] >= 0.0).mean()),
                        "judged_real@dev": 100 * float((s[idx] >= thr).mean()),
                        "median_logit": float(np.median(s[idx]))})
        del model
        torch.cuda.empty_cache()

    tag = f"_{args.out_tag}" if args.out_tag else ""
    out = pd.DataFrame(rows)
    out.round(3).to_csv(RESULTS / f"e5_eval{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(nat).round(3).to_csv(RESULTS / f"e5_natural_sr{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(grp).round(3).to_csv(RESULTS / f"e5_by_group{tag}.csv", index=False, encoding="utf-8-sig")

    print("\n== EER (%) ==")
    print(out.pivot_table(index=["experiment", "test"], columns="cond", values="eer", sort=False).round(2).to_string())
    print("\n== 자연 실험: 진짜로 판정한 비율 (%, 문턱값 0.5) ==")
    print(pd.DataFrame(nat).pivot_table(index="experiment", columns="native_sr", values="judged_real@0.5",
                                        sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
