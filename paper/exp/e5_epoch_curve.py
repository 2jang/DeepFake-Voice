"""에포크마다 저장된 가중치를 검증셋과 평가셋에서 채점한다. 에포크 수를 정할 때 쓴다.

학습은 검증 EER 이 가장 낮은 에포크의 가중치만 평가셋에서 잰다. 여기서는 에포크마다 저장된 가중치
(experiments/e5/checkpoints/{이름}_ep{NNN}.pt)를 모두 잰다(섭동 없음). 알고 싶은 것은 셋이다.
  - 더 오래 학습하면 평가셋의 수치가 나아지는가
  - 에포크 사이의 흔들림이 얼마나 큰가. 같은 설정을 두 번 돌린 실험이 있으면 같은 에포크끼리도 견준다
  - 검증 EER 로 고른 에포크가 평가셋에서도 좋은가

체크포인트를 한꺼번에 GPU 에 올리고 데이터는 한 번만 읽는다. 규격 통일 조건의 전처리가 CPU 에서 돌고
채점 시간의 대부분이라, 체크포인트마다 다시 읽지 않는다(LCNN 은 작아서 수십 개가 함께 올라간다).

점수: experiments/e5/scores_epochs/{이름}__ep{NNN}__{dev|T1|T2|T3}.npz (로짓 차, 진짜 − 가짜). 있는 것은 건너뛴다.
      짧은 클립은 그 모델을 학습할 때와 같은 방식으로 채운다(설정의 data.pad_mode). --pad zero|repeat 로 다른 방식을
      주면 experiments/e5/scores_epochs_pad_{방식}/ 에 따로 쓴다(요약에는 아직 넣지 않는다).
출력: paper/results/e5_epoch_curve.csv (에포크별), e5_epoch_tables.md (마지막 5에포크의 평균과 흔들림).
      점수 폴더에 있는 실험을 모두 다시 요약한다.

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
EXTERNAL = {"ITW": "manifests/e8/ITW.csv", "ASV19": "manifests/e8/ASV19.csv"}  # e8_external.py prepare 가 만든다


def summary_of(name: str) -> dict:
    return json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))


def manifest_of(summary: dict, part: str) -> Path:
    if part in EXTERNAL:
        return ROOT / EXTERNAL[part]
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
def score(name: str, sets: list[str], workers: int, max_models: int, last: int = 0, pad: str = "model") -> None:
    summary = summary_of(name)
    cfg = summary["config"]
    own = cfg["data"].get("pad_mode", "zero")  # 학습할 때 짧은 클립을 채운 방식
    use = own if pad == "model" else pad
    out_dir = OUT if use == own else E5 / f"scores_epochs_pad_{use}"
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = epochs_of(name)[-last:] if last else epochs_of(name)
    todo = [(e, s) for e in epochs for s in sets if not (out_dir / f"{name}__ep{e:03d}__{s}.npz").exists()]
    if not todo:
        print(f"{name}: 채점할 것이 없다(모두 있음, 채움 {use})", flush=True)
        return
    need_sets = [s for s in sets if any(t[1] == s for t in todo)]
    need_epochs = sorted({e for e, _ in todo})
    parts = [ev.AudioDataset(manifest_of(summary, s), cfg["data"]["num_samples"], is_train=False,
                             condition=cfg.get("condition"), pre_transform=ev.perturb.get("clean"), pad_mode=use)
             for s in need_sets]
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
                np.savez_compressed(out_dir / f"{name}__ep{e:03d}__{s}.npz", logit=logit[lo:hi])
        del models
        torch.cuda.empty_cache()
        print(f"{name}: 에포크 {chunk[0]}~{chunk[-1]} 채점 ({', '.join(need_sets)}, {int(ends[-1]):,}개, 채움 {use})", flush=True)


def summarize() -> pd.DataFrame:
    """점수 폴더에 있는 실험을 모두 요약한다. 문턱값은 둘이다: 0.5(로짓 차 0)와, 그 에포크의 검증셋에서 정한 값."""
    files = sorted(OUT.glob("*__ep*__*.npz"))
    labels: dict[Path, np.ndarray] = {}

    def y_of(path: Path) -> np.ndarray:
        if path not in labels:
            labels[path] = (pd.read_csv(path, usecols=["label"]).label == "real").to_numpy().astype(int)
        return labels[path]

    rows = []
    for name in sorted({f.name.split("__ep")[0] for f in files}):
        if not (E5 / "results" / f"{name}.json").exists():
            continue
        summary = summary_of(name)
        logf = E5 / "logs" / f"{name}.jsonl"
        train = {}
        if logf.exists():
            train = {e["epoch"]: e for e in (json.loads(line) for line in logf.read_text(encoding="utf-8").splitlines() if line.strip())}
        by_epoch: dict[int, dict[str, Path]] = {}
        for f in files:
            m = re.fullmatch(rf"{re.escape(name)}__ep(\d+)__(\w+)\.npz", f.name)
            if m:
                by_epoch.setdefault(int(m.group(1)), {})[m.group(2)] = f
        for epoch in sorted(by_epoch):
            thr = np.nan
            if "dev" in by_epoch[epoch]:  # 에포크마다 검증셋의 EER 지점을 다시 구한다
                with np.load(by_epoch[epoch]["dev"]) as z:
                    thr = ev.eer_threshold(y_of(manifest_of(summary, "dev")), z["logit"])
            for part, f in by_epoch[epoch].items():
                y = y_of(manifest_of(summary, part))
                with np.load(f) as z:
                    s = z["logit"]
                assert len(s) == len(y), (f.name, len(s), len(y))
                r = ev.class_rates(y, s, 0.0)
                rd = ev.class_rates(y, s, thr) if not np.isnan(thr) else {"real_acc": np.nan, "fake_acc": np.nan}
                rows.append({"experiment": name, "combo": summary["data_combo"], "epoch": epoch, "set": part, "n": len(y),
                             "eer": 100 * ev.eer_fast(y, s), "real_kept@0.5": 100 * r["real_acc"], "fake_kept@0.5": 100 * r["fake_acc"],
                             "dev_thr_logit": thr, "real_kept@dev": 100 * rd["real_acc"], "fake_kept@dev": 100 * rd["fake_acc"],
                             "median_logit_real": float(np.median(s[y == 1])), "median_logit_fake": float(np.median(s[y == 0])),
                             "train_loss": train.get(epoch, {}).get("train_loss", np.nan),
                             "dev_eer_at_train": 100 * train[epoch]["eer"] if epoch in train else np.nan,
                             "is_best_epoch": epoch == summary["best_epoch"]})
    return pd.DataFrame(rows)


LAST = 5  # 표에서 평균을 내는 마지막 에포크 수
PAIR_OF = {"T1": "S", "T2": "K", "T3": "M"}


def label_of(name: str) -> tuple[tuple, str]:
    """(정렬 키, 표에 적을 이름). 에포크 수가 다른 실험은 이름 뒤에 적는다."""
    import e7_counterfactual as e7

    key, text = e7.model_label("e5", name)
    m = re.search(r"_e(\d+)(?:_|$)", name)
    rp = bool(re.search(r"_rp(?:_|$)", name))  # 되풀이 채움으로 학습한 실험
    return (key, int(m.group(1)) if m else 0, int(rp)), text + (f" ({m.group(1)}에포크)" if m else "") + (" (되풀이 채움)" if rp else "")


def tables(d: pd.DataFrame) -> None:
    """마지막 LAST 에포크의 평균과 흔들림을 문서용 표로 쓴다(paper/results/e5_epoch_tables.md)."""
    names = sorted(d.experiment.unique(), key=lambda n: label_of(n)[0])

    def last(name: str) -> pd.DataFrame:
        g = d[d.experiment == name]
        return g[g.epoch.isin(sorted(g.epoch.unique())[-LAST:])]

    def ms(v: pd.Series, digits: int = 1) -> str:
        return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"

    def span(v: pd.Series) -> str:
        return f"{v.min():.0f}~{v.max():.0f}"

    md = [f"# E5 에포크별 채점 표\n", f"실험 {len(names)}개. 에포크마다 저장된 가중치를 모두 잰 것이다. †는 출처 밖 평가다.",
          "'검증 문턱값'은 에포크마다 그 에포크의 검증셋에서 EER 이 되는 값으로 다시 정한다.\n",
          f"\n## 표 J. 마지막 {LAST}에포크의 평균 ± 표준편차\n",
          "EER(%)과, 검증 문턱값에서 진짜를 진짜로 / 가짜를 가짜로 판정한 비율(%)의 평균이다.\n",
          "| 모델 | 에포크 | 검증 EER | " + " | ".join(f"{t} EER | {t} 진짜 / 가짜" for t in PAIR_OF) + " |",
          "|---|---|---:|" + "---:|---:|" * len(PAIR_OF)]
    for name in names:
        g = last(name)
        eps = sorted(g.epoch.unique())
        combo = g.combo.iloc[0]
        cells = [ms(g[g.set == "dev"].eer, 2)]
        for t, pair in PAIR_OF.items():
            q = g[g.set == t]
            mark = "†" if pair not in combo.split("_")[0] else ""
            cells += [mark + ms(q.eer), f"{q['real_kept@dev'].mean():.0f} / {q['fake_kept@dev'].mean():.0f}"]
        md.append(f"| {label_of(name)[1]} | {eps[0]}~{eps[-1]} | " + " | ".join(cells) + " |")

    md += [f"\n## 표 K. 문턱값에 따른 흔들림: 마지막 {LAST}에포크에서 판정 비율의 범위 (%)\n",
           "칸은 최소~최대다. 같은 실험의 이웃한 에포크끼리 이만큼 다르다.\n",
           "| 모델 | 검증 문턱값 (로짓 차) | T3 진짜, 문턱값 0.5 | T3 진짜, 검증 문턱값 | T3 가짜, 문턱값 0.5 | T3 가짜, 검증 문턱값 | T2 가짜, 문턱값 0.5 | T2 가짜, 검증 문턱값 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        g = last(name)
        t3, t2, dv = g[g.set == "T3"], g[g.set == "T2"], g[g.set == "dev"]
        md.append(f"| {label_of(name)[1]} | {dv.dev_thr_logit.min():+.1f}~{dv.dev_thr_logit.max():+.1f} | {span(t3['real_kept@0.5'])} | {span(t3['real_kept@dev'])} | "
                  f"{span(t3['fake_kept@0.5'])} | {span(t3['fake_kept@dev'])} | {span(t2['fake_kept@0.5'])} | {span(t2['fake_kept@dev'])} |")

    md += ["\n## 표 L. 검증 EER 로 고른 에포크 대 마지막 5에포크의 평균: EER (%)\n",
           "고른 에포크 하나의 값이 평균에서 얼마나 떨어져 있는지 본다.\n",
           "| 모델 | 고른 에포크 | " + " | ".join(f"{t} 고른 것 | {t} 평균" for t in PAIR_OF) + " |", "|---|---:|" + "---:|---:|" * len(PAIR_OF)]
    for name in names:
        g, gl = d[d.experiment == name], last(name)
        b = g[g.is_best_epoch]
        if b.empty:
            continue
        cells = []
        for t in PAIR_OF:
            cells += [f"{b[b.set == t].eer.iloc[0]:.1f}", f"{gl[gl.set == t].eer.mean():.1f}"]
        md.append(f"| {label_of(name)[1]} | {int(b.epoch.iloc[0])} | " + " | ".join(cells) + " |")

    ext = [s for s in EXTERNAL if (d.set == s).any()]
    if ext:
        md += [f"\n## 표 M. 외부 평가셋: 마지막 {LAST}에포크의 평균 ± 표준편차\n",
               "EER(%)과, 검증 문턱값에서 진짜를 진짜로 / 가짜를 가짜로 판정한 비율(%)의 평균이다. 같은 에포크들의 T3_M EER 을 옆에 둔다.\n",
               "| 모델 | " + " | ".join(f"{s} EER | {s} 진짜 / 가짜" for s in ext) + " | T3_M EER |", "|---|" + "---:|---:|" * len(ext) + "---:|"]
        for name in names:
            g = d[d.experiment == name]
            if not g.set.isin(ext).any():
                continue
            eps = sorted(g[g.set.isin(ext)].epoch.unique())[-LAST:]  # 외부 셋을 잰 에포크 가운데 마지막 것들
            g = g[g.epoch.isin(eps)]
            cells = []
            for s in ext:
                q = g[g.set == s]
                cells += [ms(q.eer), f"{q['real_kept@dev'].mean():.0f} / {q['fake_kept@dev'].mean():.0f}"] if len(q) else ["—", "—"]
            md.append(f"| {label_of(name)[1]} | " + " | ".join(cells) + f" | {ms(g[g.set == 'T3'].eer)} |")
    out = ev.RESULTS / "e5_epoch_tables.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=[], help="채점할 실험 이름. 비우면 요약만 다시 한다")
    ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS + list(EXTERNAL),
                    help="외부 평가셋(ITW, ASV19)은 e8_external.py prepare 로 manifest 를 만든 뒤에 쓴다")
    ap.add_argument("--last", type=int, default=0, help="마지막 N 에포크만 채점한다. 0 이면 전부")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-models", type=int, default=32, help="GPU 에 한꺼번에 올릴 체크포인트 수")
    ap.add_argument("--pad", default="model", choices=["model", "zero", "repeat"],
                    help="짧은 클립을 채우는 방식. model 이면 학습할 때와 같은 방식(기본). 다른 방식이면 점수를 따로 쓴다")
    ap.add_argument("--no-summary", action="store_true", help="채점만 하고 요약 표는 만들지 않는다(임대 서버용)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in args.exp:
        score(name, args.sets, args.workers, args.max_models, args.last, args.pad)
    if args.no_summary:
        return

    d = summarize()
    if d.empty:
        print("요약할 점수가 없다")
        return
    d.round(4).to_csv(ev.RESULTS / "e5_epoch_curve.csv", index=False, encoding="utf-8-sig")
    tables(d)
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
