"""에포크마다 저장된 가중치를 검증셋과 평가셋에서 채점한다. 에포크 수를 정할 때 쓴다.

학습은 검증 EER 이 가장 낮은 에포크의 가중치만 평가셋에서 잰다. 여기서는 에포크마다 저장된 가중치
(experiments/e5/checkpoints/{이름}_ep{NNN}.pt)를 모두 잰다(섭동 없음). 알고 싶은 것은 셋이다.
  - 더 오래 학습하면 평가셋의 수치가 나아지는가
  - 에포크 사이의 흔들림이 얼마나 큰가. 같은 설정을 두 번 돌린 실험이 있으면 같은 에포크끼리도 견준다
  - 검증 EER 로 고른 에포크가 평가셋에서도 좋은가

체크포인트를 한꺼번에 GPU 에 올리고 데이터는 한 번만 읽는다. 규격 통일 조건의 전처리가 CPU 에서 돌고
채점 시간의 대부분이라, 체크포인트마다 다시 읽지 않는다(LCNN 은 작아서 수십 개가 함께 올라간다).

점수: experiments/e5/scores_epochs/{이름}__ep{NNN}__{dev|T1|T2|T3}.npz (로짓 차, 진짜 − 가짜). 있는 것은 건너뛴다.
출력: paper/results/e5_epoch_curve.csv. 점수 폴더에 있는 실험을 모두 다시 요약한다.

실행: python paper/exp/e5_epoch_curve.py --exp lcnn_MKS_harm_s0 lcnn_MKS_harm_s0_e20
      python paper/exp/e5_epoch_curve.py            # 채점 없이 요약만 다시
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_e5 as ev  # noqa: E402  (경로 설정, 데이터셋, 지표를 그대로 쓴다)

ROOT, E5 = ev.ROOT, ev.E5
OUT = E5 / "scores_epochs"
SETS = ["dev", "T1", "T2", "T3"]


def summary_of(name: str) -> dict:
    return json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))


def manifest_of(summary: dict, part: str) -> Path:
    return ROOT / (summary["config"]["data"]["dev_manifest"] if part == "dev" else ev.TESTS[part])


def epochs_of(name: str) -> list[int]:
    found = [re.fullmatch(rf"{re.escape(name)}_ep(\d+)\.pt", p.name) for p in (E5 / "checkpoints").glob(f"{name}_ep*.pt")]
    return sorted(int(m.group(1)) for m in found if m)


def load_ckpt(cfg: dict, path: Path) -> torch.nn.Module:
    m = ev.get_model(cfg["model"]["name"], num_samples=cfg["data"]["num_samples"])
    st = torch.load(path, map_location="cpu", weights_only=True)
    consume_prefix_in_state_dict_if_present(st, "_orig_mod.")
    m.load_state_dict(st)
    return m.eval().to(ev.dev)


@torch.no_grad()
def score(name: str, sets: list[str], workers: int, max_models: int) -> None:
    summary = summary_of(name)
    cfg = summary["config"]
    todo = [(e, s) for e in epochs_of(name) for s in sets if not (OUT / f"{name}__ep{e:03d}__{s}.npz").exists()]
    if not todo:
        print(f"{name}: 채점할 것이 없다(모두 있음)", flush=True)
        return
    need_sets = [s for s in sets if any(t[1] == s for t in todo)]
    need_epochs = sorted({e for e, _ in todo})
    parts = [ev.AudioDataset(manifest_of(summary, s), cfg["data"]["num_samples"], is_train=False,
                             condition=cfg.get("condition"), pre_transform=ev.perturb.get("clean")) for s in need_sets]
    ends = np.cumsum([len(p) for p in parts])
    batch = ev.BATCH[cfg["model"]["name"]]
    for i in range(0, len(need_epochs), max_models):  # 한 번에 올릴 수 있는 만큼씩. 묶음마다 데이터를 한 번 읽는다
        chunk = need_epochs[i:i + max_models]
        models = {e: load_ckpt(cfg, E5 / "checkpoints" / f"{name}_ep{e:03d}.pt") for e in chunk}
        out: dict[int, list[np.ndarray]] = {e: [] for e in chunk}
        dl = DataLoader(ConcatDataset(parts), batch_size=batch, shuffle=False, num_workers=workers)
        for wav, _ in dl:
            wav = wav.to(ev.dev)
            for e, m in models.items():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(ev.dev.type == "cuda")):
                    logits = m(wav)
                z = logits.float()
                out[e].append((z[:, 1] - z[:, 0]).double().cpu().numpy())
        for e in chunk:
            logit = np.concatenate(out[e])
            for s, lo, hi in zip(need_sets, np.r_[0, ends[:-1]], ends):
                np.savez_compressed(OUT / f"{name}__ep{e:03d}__{s}.npz", logit=logit[lo:hi])
        del models
        torch.cuda.empty_cache()
        print(f"{name}: 에포크 {chunk[0]}~{chunk[-1]} 채점 ({', '.join(need_sets)}, {int(ends[-1]):,}개)", flush=True)


def summarize() -> pd.DataFrame:
    """점수 폴더에 있는 실험을 모두 요약한다."""
    files = sorted(OUT.glob("*__ep*__*.npz"))
    labels: dict[Path, np.ndarray] = {}
    rows = []
    for name in sorted({f.name.split("__ep")[0] for f in files}):
        if not (E5 / "results" / f"{name}.json").exists():
            continue
        summary = summary_of(name)
        logf = E5 / "logs" / f"{name}.jsonl"
        train = {}
        if logf.exists():
            train = {e["epoch"]: e for e in (json.loads(line) for line in logf.read_text(encoding="utf-8").splitlines() if line.strip())}
        for f in files:
            m = re.fullmatch(rf"{re.escape(name)}__ep(\d+)__(\w+)\.npz", f.name)
            if not m:
                continue
            epoch, part = int(m.group(1)), m.group(2)
            path = manifest_of(summary, part)
            if path not in labels:
                labels[path] = (pd.read_csv(path, usecols=["label"]).label == "real").to_numpy().astype(int)
            y = labels[path]
            with np.load(f) as z:
                s = z["logit"]
            assert len(s) == len(y), (f.name, len(s), len(y))
            r = ev.class_rates(y, s, 0.0)
            rows.append({"experiment": name, "combo": summary["data_combo"], "epoch": epoch, "set": part, "n": len(y),
                         "eer": 100 * ev.eer_fast(y, s), "real_kept@0.5": 100 * r["real_acc"], "fake_kept@0.5": 100 * r["fake_acc"],
                         "median_logit_real": float(np.median(s[y == 1])), "median_logit_fake": float(np.median(s[y == 0])),
                         "train_loss": train.get(epoch, {}).get("train_loss", np.nan),
                         "dev_eer_at_train": 100 * train[epoch]["eer"] if epoch in train else np.nan,
                         "is_best_epoch": epoch == summary["best_epoch"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=[], help="채점할 실험 이름. 비우면 요약만 다시 한다")
    ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-models", type=int, default=32, help="GPU 에 한꺼번에 올릴 체크포인트 수")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in args.exp:
        score(name, args.sets, args.workers, args.max_models)

    d = summarize()
    if d.empty:
        print("요약할 점수가 없다")
        return
    d.round(4).to_csv(ev.RESULTS / "e5_epoch_curve.csv", index=False, encoding="utf-8-sig")
    for name, g in d.groupby("experiment", sort=False):
        print(f"\n== {name}: 에포크별 EER(%)과 문턱값 0.5 에서 진짜 / 가짜를 맞힌 비율(%). * 는 검증 EER 로 고른 에포크 ==")
        wide = g.pivot_table(index="epoch", columns="set", values=["eer", "real_kept@0.5", "fake_kept@0.5"])
        best = int(g[g.is_best_epoch].epoch.iloc[0]) if g.is_best_epoch.any() else -1
        for epoch in wide.index:
            cells = [f"{s} {wide.loc[epoch, ('eer', s)]:5.1f} ({wide.loc[epoch, ('real_kept@0.5', s)]:5.1f}/{wide.loc[epoch, ('fake_kept@0.5', s)]:5.1f})"
                     for s in SETS if ("eer", s) in wide.columns]
            print(f"  {'*' if epoch == best else ' '}{epoch:3d}  " + "   ".join(cells))
        dv = g[g.set == "dev"]
        if len(dv) and dv.dev_eer_at_train.notna().any():
            print(f"  학습 때 잰 검증 EER 과의 차(절댓값의 최대): {(dv.eer - dv.dev_eer_at_train).abs().max():.3f}%p")
    print(f"\nwrote {ev.RESULTS / 'e5_epoch_curve.csv'}")


if __name__ == "__main__":
    main()
