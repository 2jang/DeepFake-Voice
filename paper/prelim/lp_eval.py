"""논문 방향 확인용 예비 실험 (프로젝트 파일은 읽기만 한다).

A. Common low-pass on ALL eval clips (real and fake alike) -> EER of existing checkpoints.
   If EER jumps when only the band just below Nyquist is removed from both classes,
   the models rely on band-edge (processing-pipeline) cues rather than synthesis artifacts.
B. Trivial-feature baseline: logistic regression on band-energy ratios only (no model).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

P = Path(__file__).resolve().parents[2]  # 저장소 루트
sys.path.insert(0, str(P / "scripts" / "03_train"))
from metrics import compute_eer  # noqa: E402
from models import get_model  # noqa: E402

SR, N, PER_CLASS = 16_000, 64_000, 1500
SETS = {"T1": "T1_speechfake_ko_test.csv", "T2": "T2_koaad_holdout.csv", "T3": "T3_mlaad_test.csv"}
MODELS = {"lcnn": "lcnn_call", "specrnet": "specrnet_call", "lcnn+aug": "lcnn_call_aug_both"}
CUTS = [None, 7500, 7000, 6000, 4000]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clip(rel: str) -> np.ndarray:
    wav, sr = sf.read(P / rel.replace("\\", "/"), dtype="float32")
    assert sr == SR
    if wav.ndim > 1:
        wav = wav[:, 0]
    if len(wav) > N:  # same as AudioDataset eval: center crop
        s = (len(wav) - N) // 2
        wav = wav[s:s + N]
    elif len(wav) < N:
        wav = np.pad(wav, (0, N - len(wav)))
    return wav


def lowpass(x: np.ndarray, cut: int | None) -> np.ndarray:
    if cut is None:
        return x
    sos = butter(8, cut, fs=SR, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


@torch.inference_mode()
def scores(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, len(x), 128):
        b = torch.from_numpy(x[i:i + 128]).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(b)
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())  # P(real)
    return np.concatenate(out)


def band_features(x: np.ndarray) -> np.ndarray:
    spec = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    f = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    total = spec.sum(-1) + 1e-12
    bands = [(4000, 6000), (6000, 7000), (7000, 7500), (7500, 8000)]
    return np.stack([np.log10(spec[:, (f >= lo) & (f < hi)].sum(-1) / total + 1e-12) for lo, hi in bands], 1)


models = {}
for tag, name in MODELS.items():
    m = get_model(name.split("_")[0], num_classes=2, num_samples=N)
    st = torch.load(P / "experiments" / "checkpoints" / f"{name}_best.pt", map_location="cpu", weights_only=True)
    consume_prefix_in_state_dict_if_present(st, "_orig_mod.")
    m.load_state_dict(st)
    models[tag] = m.eval().to(dev)

rows, triv = [], []
for tset, csv in SETS.items():
    df = pd.read_csv(P / "manifests" / csv)
    parts = [d.sample(n=min(PER_CLASS, len(d)), random_state=0) for _, d in df.groupby("label")]
    df = pd.concat(parts)
    y = (df.label == "real").to_numpy().astype(int)
    x = np.stack([load_clip(p) for p in df.file_path])
    print(f"{tset}: {len(df)} clips (real {y.sum()}, fake {(1 - y).sum()})", flush=True)

    for cut in CUTS:
        xf = lowpass(x, cut)
        for tag, m in models.items():
            rows.append((tset, tag, "clean" if cut is None else f"LP {cut / 1000:g}k", 100 * compute_eer(y, scores(m, xf))))
        del xf

    feats = band_features(x)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    s = cross_val_predict(clf, feats, y, cv=cv, method="decision_function")
    e_all = 100 * compute_eer(y, s)
    e_top = 100 * compute_eer(y, feats[:, 3])
    triv.append((tset, e_all, min(e_top, 100 - e_top),
                 float(np.median(feats[y == 1, 3])), float(np.median(feats[y == 0, 3]))))
    del x

res = pd.DataFrame(rows, columns=["set", "model", "cond", "eer"])
print("\n== A. EER (%) with the SAME low-pass applied to every eval clip")
print(res.pivot_table(index=["set", "model"], columns="cond", values="eer")[["clean", "LP 7.5k", "LP 7k", "LP 6k", "LP 4k"]].round(2).to_string())
print("\n== B. Trivial baseline, no neural model (5-fold CV on the eval clips)")
print("set | EER using 4 band-energy ratios | EER using only the 7.5-8 kHz ratio | median log10 ratio 7.5-8k: real / fake")
for t in triv:
    print(f"{t[0]}  | {t[1]:6.2f}% | {t[2]:6.2f}% | {t[3]:.2f} / {t[4]:.2f}")
