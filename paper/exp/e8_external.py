"""E8 외부 평가: 학습에 쓰지 않은 말뭉치에서 E5 모델과 기존 체크포인트를 잰다.

  ITW    In-the-Wild (Müller 외, Interspeech 2022). 유명인의 진짜 음성과 웹에서 모은 딥페이크. 16kHz WAV
  ASV19  ASVspoof 2019 LA 의 eval. VCTK 화자의 진짜 음성과 합성·변환 13종(A07~A19). 16kHz FLAC

질문: 규격을 통제한 모델이 M 짝 안에서 보인 능력이 다른 말뭉치에서도 나오는가(3주차 문서 2.7절의 2번).

  prepare  내려받은 폴더에서 manifest 를 만든다(manifests/e8/{셋}.csv, gitignore 대상). 파일마다 샘플레이트와
           길이를 확인하고, 표본을 뽑아 규격(대역 끝 낙차, 음량)을 잰다. CPU
  format   묶음(ASV19 의 공격)별 규격만 다시 잰다. prepare 가 끝에 함께 돌린다. CPU
  score    모델별 로짓 차(진짜 − 가짜)를 낸다. GPU
             E5 모델      experiments/e5/scores/{이름}__{셋}__clean.npz
             기존 체크포인트  experiments/paper_cache/e8_old_{이름}__{셋}.npz
           전처리가 같은 모델을 묶어 한꺼번에 GPU 에 올리고 데이터는 묶음마다 한 번만 읽는다. 있는 점수는 건너뛴다.
  report   EER(95% 구간), 검증셋에서 정한 문턱값과 0.5 에서 진짜·가짜를 맞힌 비율, ASV19 의 공격별·ITW 의 화자별 분해.
           paper/results/e8_external.csv, e8_by_group.csv, e8_data_summary.csv, e8_group_format.csv, e8_tables.md

데이터는 scripts/01_download/download_inthewild.py, download_asvspoof19.py 로 받는다(data/inthewild, data/asvspoof19).
둘 가운데 있는 것만 처리한다.

실행
  python paper/exp/e8_external.py prepare
  python paper/exp/e8_external.py score
  python paper/exp/e8_external.py report
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "03_train"))
sys.path.insert(0, str(ROOT / "paper" / "diag"))

E5 = ROOT / "experiments" / "e5"
CACHE = ROOT / "experiments" / "paper_cache"
RESULTS = ROOT / "paper" / "results"
MANIFESTS = ROOT / "manifests" / "e8"
SR, N = 16000, 64000
SETS = {
    "ITW": {"title": "In-the-Wild", "root": "data/inthewild/release_in_the_wild"},
    "ASV19": {"title": "ASVspoof 2019 LA eval", "root": "data/asvspoof19/LA"},
}
OLD_DEFAULT = ["lcnn", "specrnet", "rawnet2", "aasist", "lcnn_c1", "lcnn_c2", "lcnn_c3"]
E5_DEFAULT = ["lcnn_*_s0", "lcnn_*_s0_pilot"]


# ── manifest ────────────────────────────────────────────────────────────
def read_itw() -> pd.DataFrame | None:
    root = ROOT / SETS["ITW"]["root"]
    meta = root / "meta.csv"
    if not meta.exists():
        return None
    d = pd.read_csv(meta)
    d.columns = [c.strip().lower() for c in d.columns]
    lab = d["label"].str.strip().str.lower().map({"bona-fide": "real", "bonafide": "real", "spoof": "fake"})
    assert lab.notna().all(), f"모르는 라벨: {sorted(set(d['label'][lab.isna()]))}"
    return pd.DataFrame({"file_path": [f"{SETS['ITW']['root']}/{f}" for f in d["file"]], "label": lab,
                         "group": d["speaker"].str.strip(), "speaker": d["speaker"].str.strip()})


def read_asv19() -> pd.DataFrame | None:
    root = ROOT / SETS["ASV19"]["root"]
    proto = root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
    if not proto.exists():
        return None
    d = pd.read_csv(proto, sep=r"\s+", header=None, names=["speaker", "utt", "env", "attack", "key"])
    lab = d["key"].map({"bonafide": "real", "spoof": "fake"})
    assert lab.notna().all()
    return pd.DataFrame({"file_path": [f"{SETS['ASV19']['root']}/ASVspoof2019_LA_eval/flac/{u}.flac" for u in d["utt"]],
                         "label": lab, "group": np.where(d["key"] == "bonafide", "bonafide", d["attack"]), "speaker": d["speaker"]})


READERS = {"ITW": read_itw, "ASV19": read_asv19}


def header(path: str) -> tuple[int, int, int, str]:
    import soundfile as sf

    try:
        i = sf.info(str(ROOT / path))
        return i.samplerate, i.frames, i.channels, i.subtype
    except Exception:  # 없는 파일, 깨진 파일
        return 0, 0, 0, "ERROR"


def format_probe(d: pd.DataFrame, per_class: int, seed: int = 0, by: str = "label") -> pd.DataFrame:
    """표본의 가운데 4초로 음량과 대역 끝 낙차를 잰다.

    대역 끝 낙차: 7.6~7.9kHz 의 평균 파워에서 6~7kHz 의 평균 파워를 뺀 값(dB). 3주차 E7 과 같은 정의다.
    16kHz 로 내려 만든 파일은 −11~−12dB, 원래 16kHz 인 파일은 0 에 가깝다.
    """
    import soundfile as sf

    freqs = np.fft.rfftfreq(N, 1 / SR)
    hi, mid = (freqs >= 7600) & (freqs < 7900), (freqs >= 6000) & (freqs < 7000)
    rows = []
    for lab, g in d.groupby(by):
        for r in g.sample(n=min(per_class, len(g)), random_state=seed).itertuples():
            x, _ = sf.read(str(ROOT / r.file_path), dtype="float32")
            if x.ndim > 1:
                x = x[:, 0]
            if len(x) > N:
                s = (len(x) - N) // 2
                x = x[s:s + N]
            valid = len(x)
            rms = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)
            p = np.abs(np.fft.rfft(np.pad(x, (0, N - valid)).astype(np.float64))) ** 2
            rows.append({by: lab, "rms_dbfs": rms, "edge_drop_db": 10 * np.log10(p[hi].mean() + 1e-20) - 10 * np.log10(p[mid].mean() + 1e-20),
                         "peak": float(np.abs(x).max())})
    return pd.DataFrame(rows)


def prepare(args: argparse.Namespace) -> None:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in args.sets:
        d = READERS[name]()
        if d is None:
            print(f"{name}: 데이터가 없다({SETS[name]['root']}). 건너뛴다")
            continue
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            info = list(ex.map(header, d.file_path))
        d["sample_rate"], frames, d["channels"], d["subtype"] = zip(*info)
        d["duration_sec"] = np.array(frames) / np.maximum(d["sample_rate"].to_numpy(), 1)
        bad = d[d.subtype == "ERROR"]
        print(f"\n== {name} ({SETS[name]['title']}): {len(d):,}개, 못 읽은 파일 {len(bad):,}개")
        if len(bad):
            print("   예:", bad.file_path.head(3).tolist())
            d = d[d.subtype != "ERROR"].reset_index(drop=True)
        print("   샘플레이트:", d.sample_rate.value_counts().to_dict(), "| 채널:", d.channels.value_counts().to_dict(),
              "| 형식:", d.subtype.value_counts().to_dict())
        d.to_csv(MANIFESTS / f"{name}.csv", index=False)
        probe = format_probe(d, args.probe)
        for lab, g in d.groupby("label"):
            pr = probe[probe.label == lab]
            summary.append({"set": name, "label": lab, "n": len(g), "hours": g.duration_sec.sum() / 3600,
                            "groups": g.group.nunique(), "sr_16k_%": 100 * (g.sample_rate == SR).mean(),
                            "dur_median": g.duration_sec.median(), "dur_p05": g.duration_sec.quantile(0.05),
                            "dur_p95": g.duration_sec.quantile(0.95), "lt4s_%": 100 * (g.duration_sec < 4).mean(),
                            "probe_n": len(pr), "rms_dbfs_median": pr.rms_dbfs.median(), "edge_drop_db_median": pr.edge_drop_db.median(),
                            "edge_drop_db_p10": pr.edge_drop_db.quantile(0.1), "edge_drop_db_p90": pr.edge_drop_db.quantile(0.9)})
        print(pd.DataFrame(summary)[lambda s: s.set == name].round(2).to_string(index=False))
    if summary:
        out = RESULTS / "e8_data_summary.csv"
        old = pd.read_csv(out) if out.exists() else pd.DataFrame()
        new = pd.DataFrame(summary)
        if len(old):
            new = pd.concat([old[~old.set.isin(new.set.unique())], new], ignore_index=True)
        new.round(4).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\nwrote {out}")
    group_format(args)


def group_format(args: argparse.Namespace) -> None:
    """묶음(ASV19 의 공격)별 규격을 잰다. 화자가 묶음인 셋(ITW)은 묶음이 많아 건너뛴다. manifest 는 다시 쓰지 않는다."""
    parts = []
    for name in args.sets:
        path = MANIFESTS / f"{name}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path)
        if d.group.nunique() > 20:
            continue
        pr = format_probe(d, args.probe_group, by="group")
        g = pr.groupby("group").agg(probe_n=("rms_dbfs", "size"), rms_dbfs_median=("rms_dbfs", "median"),
                                    edge_drop_db_median=("edge_drop_db", "median")).reset_index()
        g.insert(0, "set", name)
        g["n"] = g.group.map(d.group.value_counts())
        g["label"] = g.group.map(d.drop_duplicates("group").set_index("group").label)
        parts.append(g)
        print(g.sort_values("edge_drop_db_median").round(2).to_string(index=False))
    if parts:
        out = RESULTS / "e8_group_format.csv"
        new = pd.concat(parts, ignore_index=True)
        if out.exists():
            old = pd.read_csv(out)
            new = pd.concat([old[~old.set.isin(new.set.unique())], new], ignore_index=True)
        new.round(4).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"wrote {out}")


def available(sets: list[str]) -> list[str]:
    out = []
    for name in sets:
        p = MANIFESTS / f"{name}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, usecols=["sample_rate"])
        if not (d.sample_rate == SR).all():
            raise SystemExit(f"{name}: 16kHz 가 아닌 파일이 있다. 변환한 뒤에 다시 돌린다 ({d.sample_rate.value_counts().to_dict()})")
        out.append(name)
    return out


# ── 채점 ───────────────────────────────────────────────────────────────
def e5_names(patterns: list[str]) -> list[str]:
    names = sorted(p.stem for p in (E5 / "results").glob("*.json"))
    return [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in patterns)]


def score_path(kind: str, name: str, part: str) -> Path:
    return E5 / "scores" / f"{name}__{part}__clean.npz" if kind == "e5" else CACHE / f"e8_old_{name}__{part}.npz"


def score(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    import e3_sensitivity as e3
    import eval_e5 as ev

    sets = available(args.sets)
    if not sets:
        raise SystemExit("manifest 가 없다. prepare 를 먼저 돌린다")
    lens = {s: len(pd.read_csv(MANIFESTS / f"{s}.csv", usecols=["label"])) for s in sets}

    # 전처리가 같은 모델끼리 묶는다. 기존 체크포인트와 raw·aug·aug_all 은 평가 때 전처리가 없다.
    # 짧은 클립을 채우는 방식(data.pad_mode)도 모델을 학습할 때와 같게 한다
    groups: dict[str, list[tuple[str, str, dict | None]]] = {}
    pads: dict[str, str] = {}
    for tag in args.old:
        groups.setdefault("null|zero", []).append(("old", tag, None))
        pads["null|zero"] = "zero"
    for name in e5_names(args.e5):
        config = json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))["config"]
        cond, pad = config.get("condition"), config["data"].get("pad_mode", "zero")
        key = f"{json.dumps(cond, sort_keys=True)}|{pad}"
        groups.setdefault(key, []).append(("e5", name, cond))
        pads[key] = pad

    for key, members in groups.items():
        todo_sets = [s for s in sets if any(not score_path(k, n, s).exists() or args.force for k, n, _ in members)]
        if not todo_sets:
            continue
        cond = members[0][2]
        models = []
        for kind, name, _ in members:
            if all(score_path(kind, name, s).exists() for s in todo_sets) and not args.force:
                continue
            if kind == "old":
                m, bs = e3.load_model(name), e3.ALL_MODELS[name][2]
            else:
                summary = json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))
                m, bs = ev.load_model(summary), ev.BATCH[summary["config"]["model"]["name"]]
            models.append((kind, name, m, bs))
        parts = [ev.AudioDataset(MANIFESTS / f"{s}.csv", N, is_train=False, condition=cond, pad_mode=pads[key])
                 for s in todo_sets]
        dl = DataLoader(ConcatDataset(parts), batch_size=args.batch, shuffle=False, num_workers=args.workers)
        out = {(k, n): [] for k, n, _, _ in models}
        print(f"묶음(전처리 {key}): 모델 {len(models)}개, {', '.join(f'{s} {lens[s]:,}개' for s in todo_sets)}", flush=True)
        done = 0
        with torch.inference_mode():
            for wav, _ in dl:
                wav = wav.to(ev.dev)
                for kind, name, m, bs in models:
                    zs = []
                    for i in range(0, len(wav), bs):  # 큰 모델은 작게 나눠 넣는다
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(ev.dev.type == "cuda")):
                            z = m(wav[i:i + bs])
                        z = z.float()
                        zs.append((z[:, 1] - z[:, 0]).double().cpu().numpy())
                    out[(kind, name)].append(np.concatenate(zs))
                done += len(wav)
                if done % (args.batch * 40) == 0:
                    print(f"  {done:,} / {sum(lens[s] for s in todo_sets):,}", flush=True)
        ends = np.cumsum([lens[s] for s in todo_sets])
        for (kind, name), chunks in out.items():
            logit = np.concatenate(chunks)
            for s, lo, hi in zip(todo_sets, np.r_[0, ends[:-1]], ends):
                p = score_path(kind, name, s)
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, logit=logit[lo:hi])
        del models
        torch.cuda.empty_cache()


# ── 표 ─────────────────────────────────────────────────────────────────
def report(args: argparse.Namespace) -> None:
    import e7_counterfactual as e7
    import eval_e5 as ev

    sets = available(args.sets)
    man = {s: pd.read_csv(MANIFESTS / f"{s}.csv") for s in sets}
    y = {s: (man[s].label == "real").to_numpy().astype(int) for s in sets}
    ref = pd.read_csv(RESULTS / "e5_eval.csv") if (RESULTS / "e5_eval.csv").exists() else None
    models = [("old", t) for t in args.old] + [("e5", n) for n in e5_names(args.e5)]
    rows, grp = [], []
    for kind, name in models:
        thr = None
        if kind == "e5":  # 검증셋에서 정한 문턱값(표준 점검과 같은 방법)
            summary = json.loads((E5 / "results" / f"{name}.json").read_text(encoding="utf-8"))
            dev_y = (pd.read_csv(ROOT / summary["config"]["data"]["dev_manifest"], usecols=["label"]).label == "real").to_numpy().astype(int)
            thr = ev.eer_threshold(dev_y, ev.load_scores(f"{name}__dev__clean"))
        for s in sets:
            p = score_path(kind, name, s)
            if not p.exists():
                continue
            with np.load(p) as z:
                sc = z["logit"]
            assert len(sc) == len(y[s]), (name, s, len(sc), len(y[s]))
            lo, hi = ev.bootstrap_ci(y[s], sc, args.boot) if args.boot else (np.nan, np.nan)
            r05 = ev.class_rates(y[s], sc, 0.0)
            row = {"kind": kind, "model": name, "set": s, "n_real": int(y[s].sum()), "n_fake": int((1 - y[s]).sum()),
                   "eer": 100 * ev.eer_fast(y[s], sc), "eer_lo": 100 * lo, "eer_hi": 100 * hi,
                   "real_kept@0.5": 100 * r05["real_acc"], "fake_kept@0.5": 100 * r05["fake_acc"],
                   "dev_thr_logit": thr if thr is not None else np.nan,
                   "median_logit_real": float(np.median(sc[y[s] == 1])), "median_logit_fake": float(np.median(sc[y[s] == 0]))}
            if thr is not None:
                rdv = ev.class_rates(y[s], sc, thr)
                row.update({"real_kept@dev": 100 * rdv["real_acc"], "fake_kept@dev": 100 * rdv["fake_acc"]})
            # 길이: 4초보다 짧은 클립은 0 으로 채워져 들어간다. 채워진 클립과 아닌 클립을 따로 본다
            full = (man[s].duration_sec >= N / SR).to_numpy()
            row.update({"n_full_real": int((full & (y[s] == 1)).sum()), "n_full_fake": int((full & (y[s] == 0)).sum()),
                        "eer_full": 100 * ev.eer_fast(y[s][full], sc[full]), "eer_padded": 100 * ev.eer_fast(y[s][~full], sc[~full])})
            # 화자 안에서: 진짜와 가짜가 각각 30개 이상인 화자마다 EER 을 내고 중앙값을 적는다
            per = [100 * ev.eer_fast(y[s][idx], sc[idx]) for idx in man[s].groupby("speaker").indices.values()
                   if y[s][idx].sum() >= 30 and (1 - y[s][idx]).sum() >= 30]
            row.update({"eer_within_speaker_median": float(np.median(per)) if per else np.nan, "speakers_used": len(per)})
            rows.append(row)
            real = sc[y[s] == 1]
            for g, idx in man[s].groupby("group").indices.items():
                lab = man[s].label.iloc[idx[0]]
                if s == "ITW" and len(idx) < 30:
                    continue
                item = {"kind": kind, "model": name, "set": s, "group": g, "label": lab, "n": len(idx),
                        "median_logit": float(np.median(sc[idx])),
                        "judged_real@0.5": 100 * float((sc[idx] >= 0).mean()),
                        "judged_real@dev": 100 * float((sc[idx] >= thr).mean()) if thr is not None else np.nan}
                if s == "ASV19" and lab == "fake":  # 공격 하나 대 진짜 전체
                    yy = np.r_[np.ones(len(real), int), np.zeros(len(idx), int)]
                    item["eer_vs_real"] = 100 * ev.eer_fast(yy, np.r_[real, sc[idx]])
                grp.append(item)
    d, g = pd.DataFrame(rows).round(3), pd.DataFrame(grp).round(3)  # 표도 CSV 와 같은 반올림 값으로 만든다
    if d.empty:
        print("점수가 없다. score 를 먼저 돌린다")
        return
    d.to_csv(RESULTS / "e8_external.csv", index=False, encoding="utf-8-sig")
    g.to_csv(RESULTS / "e8_by_group.csv", index=False, encoding="utf-8-sig")

    order = sorted({(r.kind, r.model) for r in d.itertuples()}, key=lambda km: e7.model_label(*km)[0])
    md = ["# E8 외부 평가 표\n",
          "점수는 두 로짓의 차(진짜 − 가짜)다. '검증 문턱값'은 그 모델의 검증셋에서 EER 이 되는 값이고, 기존 체크포인트에는 없다(—).",
          "칸의 '진짜 / 가짜'는 진짜를 진짜로 / 가짜를 가짜로 판정한 비율(%)이다.\n"]
    if (RESULTS / "e8_data_summary.csv").exists():
        ds = pd.read_csv(RESULTS / "e8_data_summary.csv")
        md += ["\n## 표 1. 데이터\n", "대역 끝 낙차는 7.6~7.9kHz 와 6~7kHz 의 평균 파워의 차(dB)다. 표본의 중앙값(10%~90%)이다.\n",
               "| 셋 | 라벨 | 개수 | 시간 | 묶음 수 | 길이 중앙값(초) | 4초 미만 | 음량 중앙값(dBFS) | 대역 끝 낙차(dB) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in ds.iterrows():
            md.append(f"| {SETS[r['set']]['title']} | {'진짜' if r['label'] == 'real' else '가짜'} | {int(r['n']):,} | {r['hours']:.1f} | {int(r['groups'])} | "
                      f"{r['dur_median']:.1f} | {r['lt4s_%']:.0f}% | {r['rms_dbfs_median']:.1f} | "
                      f"{r['edge_drop_db_median']:.1f} ({r['edge_drop_db_p10']:.1f}~{r['edge_drop_db_p90']:.1f}) |")
    md += ["\n## 표 2. 모델 × 외부 평가셋\n"]
    head = "| 모델 | " + " | ".join(f"{SETS[s]['title']} EER | 진짜 / 가짜 (검증 문턱값) | 진짜 / 가짜 (0.5)" for s in sets) + " | T3_M EER (참고) |"
    md += [head, "|---|" + "---:|---:|---:|" * len(sets) + "---:|"]
    for kind, name in order:
        cells = []
        for s in sets:
            r = d[(d.kind == kind) & (d.model == name) & (d.set == s)]
            if r.empty:
                cells += ["—", "—", "—"]
                continue
            r = r.iloc[0]
            ci = f" [{r.eer_lo:.1f}, {r.eer_hi:.1f}]" if not np.isnan(r.eer_lo) else ""
            dv = f"{r['real_kept@dev']:.1f} / {r['fake_kept@dev']:.1f}" if "real_kept@dev" in r and not pd.isna(r.get("real_kept@dev")) else "—"
            cells += [f"{r.eer:.1f}{ci}", dv, f"{r['real_kept@0.5']:.1f} / {r['fake_kept@0.5']:.1f}"]
        t3 = "—"
        if kind == "e5" and ref is not None:
            q = ref[(ref.experiment == name) & (ref.test == "T3") & (ref.cond == "clean")]
            t3 = f"{q.eer.iloc[0]:.1f}" if len(q) else "—"
        md.append(f"| {e7.model_label(kind, name)[1]} | " + " | ".join(cells) + f" | {t3} |")
    if "ASV19" in sets and not g.empty:
        a = g[(g.set == "ASV19") & (g.label == "fake")]
        attacks = sorted(a.group.unique())
        md += ["\n## 표 3. ASVspoof 2019 LA: 공격별 EER (%)\n", "공격 하나의 가짜와 진짜 전체로 낸 EER 이다.\n",
               "| 모델 | " + " | ".join(attacks) + " |", "|---|" + "---:|" * len(attacks)]
        for kind, name in order:
            q = a[(a.kind == kind) & (a.model == name)].set_index("group")
            if len(q):
                md.append(f"| {e7.model_label(kind, name)[1]} | " + " | ".join(f"{q.eer_vs_real.get(k, np.nan):.1f}" for k in attacks) + " |")
    md += ["\n## 표 4. 클립 길이와 화자로 나눈 EER (%)\n",
           "모델 입력은 가운데 4초다. 4초보다 짧은 클립은 뒤를 0 으로 채운다. '4초 이상'은 채워지지 않은 클립만, '4초 미만'은 채워진 클립만으로 낸 EER 이다.",
           "'화자 안'은 진짜와 가짜가 각각 30개 이상인 화자마다 낸 EER 의 중앙값이다.\n",
           "| 모델 | " + " | ".join(f"{SETS[s]['title']} 전체 | 4초 이상 | 4초 미만 | 화자 안" for s in sets) + " |",
           "|---|" + "---:|---:|---:|---:|" * len(sets)]
    for kind, name in order:
        cells = []
        for s in sets:
            r = d[(d.kind == kind) & (d.model == name) & (d.set == s)]
            if r.empty:
                cells += ["—"] * 4
                continue
            r = r.iloc[0]
            cells += [f"{r.eer:.1f}", f"{r.eer_full:.1f}", f"{r.eer_padded:.1f}",
                      f"{r.eer_within_speaker_median:.1f}" if not pd.isna(r.eer_within_speaker_median) else "—"]
        md.append(f"| {e7.model_label(kind, name)[1]} | " + " | ".join(cells) + " |")
    notes = []
    for s in sets:
        r = d[d.set == s].iloc[0]
        dur = man[s].duration_sec.to_numpy()
        up, down = 100 * ev.eer_fast(y[s], dur), 100 * ev.eer_fast(y[s], -dur)  # 길이를 점수로 썼을 때: 길수록 진짜 / 길수록 가짜
        notes.append(f"- {SETS[s]['title']}: 4초 이상 진짜 {int(r.n_full_real):,}개·가짜 {int(r.n_full_fake):,}개, 화자 {int(r.speakers_used)}명. "
                     f"모델 없이 길이만으로 가른 EER {min(up, down):.1f}%(길수록 {'진짜' if up < down else '가짜'})")
    md.append("\n" + "\n".join(notes))

    gf_path = RESULTS / "e8_group_format.csv"
    if "ASV19" in sets and gf_path.exists() and not g.empty:
        from scipy.stats import spearmanr

        gf_all = pd.read_csv(gf_path)
        gf_all = gf_all[gf_all.set == "ASV19"]
        gf = gf_all[gf_all.label == "fake"].set_index("group").sort_values("edge_drop_db_median")
        attacks = list(gf.index)
        real_drop = gf_all[gf_all.label == "real"].edge_drop_db_median
        a = g[(g.set == "ASV19") & (g.label == "fake")]
        md += ["\n## 표 5. ASVspoof 2019 LA: 공격의 대역 끝 낙차와 판정\n",
               "공격을 대역 끝 낙차가 깊은 순서로 놓았다(괄호 안이 낙차, dB)."
               + (f" 진짜 음성의 낙차는 {real_drop.iloc[0]:.1f}dB 다." if len(real_drop) else ""),
               "칸은 그 공격의 가짜를 진짜로 판정한 비율(%, 문턱값 0.5)이다. 마지막 두 열은 낙차와 점수(로짓 차의 중앙값) 사이의 순위 상관과 p 값이다.",
               "양수면 대역 끝이 깎인 공격일수록 가짜 쪽으로, 음수면 진짜 쪽으로 본다.\n",
               "| 모델 | " + " | ".join(f"{k} ({gf.edge_drop_db_median[k]:.1f})" for k in attacks) + " | 순위 상관 | p |",
               "|---|" + "---:|" * (len(attacks) + 2)]
        for kind, name in order:
            q = a[(a.kind == kind) & (a.model == name)].set_index("group")
            if not set(attacks) <= set(q.index):
                continue
            rho, pv = spearmanr(gf.edge_drop_db_median[attacks], q.median_logit[attacks])
            md.append(f"| {e7.model_label(kind, name)[1]} | " + " | ".join(f"{q['judged_real@0.5'][k]:.0f}" for k in attacks)
                      + f" | {rho:+.2f} | {pv:.3f} |")
    out = RESULTS / "e8_tables.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    a.add_argument("--threads", type=int, default=8)
    a.add_argument("--probe", type=int, default=400, help="규격을 잴 표본 수(라벨마다)")
    a.add_argument("--probe-group", type=int, default=150, help="묶음별 규격을 잴 표본 수(묶음마다)")
    f = sub.add_parser("format", help="묶음별 규격만 다시 잰다(manifest 는 그대로 둔다)")
    f.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    f.add_argument("--probe-group", type=int, default=150)
    b = sub.add_parser("score")
    b.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    b.add_argument("--old", nargs="*", default=OLD_DEFAULT)
    b.add_argument("--e5", nargs="*", default=E5_DEFAULT, help="E5 실험 이름 패턴")
    b.add_argument("--batch", type=int, default=256)
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("report")
    c.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    c.add_argument("--old", nargs="*", default=OLD_DEFAULT)
    c.add_argument("--e5", nargs="*", default=E5_DEFAULT)
    c.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    {"prepare": prepare, "format": group_format, "score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
