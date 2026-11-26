"""E3. 기존 체크포인트의 섭동 민감도.

평가 클립(진짜·가짜 모두)에 **같은** 섭동을 걸고 점수를 다시 낸다. 합성 여부와 무관한 처리만으로
EER 이 크게 움직이면, 모델이 합성 흔적이 아닌 녹음·처리 경로의 단서에 기대고 있다는 뜻이다.

평가 방식은 train.py 와 같다: 가운데 4초(짧으면 뒤를 0으로 채움), bf16 autocast, 점수 = P(real).
섭동은 이 4초 클립에 건다. 점수는 experiments/paper_cache/e3_scores_<set>.npz 에 쌓인다(이어 돌리기 가능).

실행: python paper/diag/e3_sensitivity.py [--models lcnn specrnet ...] [--sets T1 T2 T3] [--conds ...]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch
from scipy.signal import butter, sosfilt, sosfiltfilt
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from common import CACHE, EVAL, N, ROOT, SR, norm

from augment import apply_codec  # noqa: E402  (scripts/03_train)
from models import get_model  # noqa: E402

MODELS = {  # 태그: (구조, 체크포인트, 배치)
    "lcnn": ("lcnn", "lcnn_call", 256),
    "specrnet": ("specrnet", "specrnet_call", 256),
    "lcnn_musan": ("lcnn", "lcnn_call_aug_musan", 256),
    "lcnn_codec": ("lcnn", "lcnn_call_aug_codec", 256),
    "lcnn_both": ("lcnn", "lcnn_call_aug_both", 256),
    "specrnet_musan": ("specrnet", "specrnet_call_aug_musan", 256),
    "specrnet_codec": ("specrnet", "specrnet_call_aug_codec", 256),
    "specrnet_both": ("specrnet", "specrnet_call_aug_both", 256),
    "rawnet2": ("rawnet2", "rawnet2_call", 64),
    "aasist": ("aasist", "aasist_call", 24),
}
PER_CLASS = {"T1": 10_000, "T2": 2_500, "T3": 2_500}  # T1 은 전체(982개)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── 섭동 ───────────────────────────────────────────────────────────────
def chunked(fn, x: np.ndarray, size: int = 500) -> np.ndarray:
    return np.concatenate([fn(x[i:i + size]) for i in range(0, len(x), size)]).astype(np.float32)


def lowpass(cut: float):
    sos = butter(8, cut, fs=SR, output="sos")
    return lambda x, ctx: chunked(lambda b: sosfiltfilt(sos, b, axis=-1), x)


def roundtrip(mid_sr: int):
    """16k -> mid -> 16k. 전처리와 같은 리샘플러(soxr HQ)."""
    def f(x, ctx):
        out = np.empty_like(x)
        for i, c in enumerate(x):
            y = soxr.resample(soxr.resample(c, SR, mid_sr, quality="HQ"), mid_sr, SR, quality="HQ")
            out[i] = y[:N] if len(y) >= N else np.pad(y, (0, N - len(y)))
        return out
    return f


def white(alpha: float, band: tuple[float, float] | None = None):
    """wav + alpha*N(0,1) (eval_noise.py 의 gaussian 과 같은 정의). band 를 주면 그 대역의 잡음만."""
    sos = None
    if band is not None:
        lo, hi = band
        if lo <= 0:
            sos = butter(8, hi, fs=SR, output="sos")
        elif hi >= SR / 2:
            sos = butter(8, lo, btype="highpass", fs=SR, output="sos")
        else:
            sos = butter(8, [lo, hi], btype="bandpass", fs=SR, output="sos")

    def f(x, ctx):
        out = np.empty_like(x)
        for i, c in enumerate(x):
            n = np.random.default_rng(1234 + int(ctx["gid"][i])).standard_normal(N).astype(np.float32)
            if sos is not None:
                n = sosfilt(sos, n).astype(np.float32)
            out[i] = c + alpha * n
        return out
    return f


def gain(db: float):
    return lambda x, ctx: x * np.float32(10 ** (db / 20))


def peak_norm(x, ctx):
    return x / (np.abs(x).max(axis=1, keepdims=True) + 1e-9) * np.float32(0.9)


def repeat_pad(x, ctx):
    """0으로 채우는 대신 음성을 반복해 4초를 채운다 (짧은 클립만 달라짐)."""
    return ctx["x_rep"]


def mp3(bitrate: str):
    def one(c):
        y = apply_codec(c, sr=SR, codec="mp3", bitrate=bitrate)
        return y[:N] if len(y) >= N else np.pad(y, (0, N - len(y)))

    def f(x, ctx):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:  # PyAV 인코딩·디코딩은 GIL 밖에서 돈다
            return np.stack(list(ex.map(one, x))).astype(np.float32)
    return f


def zeros_dither(x, ctx, alpha: float = 1e-4):
    """값이 정확히 0인 샘플(디지털 무음, 0 채움)에만 아주 작은 잡음을 넣는다. 음성 구간은 그대로."""
    out = x.copy()
    for i, c in enumerate(x):
        z = c == 0
        if z.any():
            n = np.random.default_rng(4321 + int(ctx["gid"][i])).standard_normal(int(z.sum())).astype(np.float32)
            out[i, z] = alpha * n
    return out


def gate_to_zero(x, ctx, thr_db: float = -50.0, frame: int = 320):
    """반대 방향: 모든 클립에서 조용한 20ms 프레임(-50 dBFS 미만)을 정확한 0으로 만든다."""
    fr = x.reshape(len(x), N // frame, frame)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=2)) + 1e-9)
    return (fr * (db >= thr_db)[:, :, None]).reshape(len(x), N).astype(np.float32)


CONDS = {
    "clean": lambda x, ctx: x,
    **{f"lp_{c}": lowpass(c) for c in (7750, 7500, 7250, 7000, 6500, 6000, 5000, 4000, 3000)},
    **{f"rt_down_{m}": roundtrip(m) for m in (15000, 14000, 12000, 8000)},   # 대역을 실제로 줄이는 왕복
    **{f"rt_up_{m}": roundtrip(m) for m in (24000, 44100)},                  # 내용은 같고 경로만 추가
    **{f"noise_{a:g}": white(a) for a in (3e-5, 1e-4, 3e-4, 1e-3)},          # 3e-5 ≈ 16비트 1 LSB
    "noise_1e-3_hi7k": white(1e-3, (7000, SR / 2)),                          # 7kHz 위에만
    "noise_1e-3_lo7k": white(1e-3, (0, 7000)),                               # 7kHz 아래에만
    "gain_-20dB": gain(-20), "gain_-6dB": gain(-6), "peak_norm": peak_norm,
    "repeat_pad": repeat_pad,
    "zeros_dither": zeros_dither,     # 디지털 무음만 없앤다
    "gate_to_zero": gate_to_zero,     # 모두에게 디지털 무음을 만든다
    "mp3_64k": mp3("64k"), "mp3_128k": mp3("128k"),
}


# ── 데이터·모델 ─────────────────────────────────────────────────────────
def load_set(tset: str, limit: int = 0):
    df = pd.read_csv(ROOT / "manifests" / EVAL[tset])
    k = limit or PER_CLASS[tset]
    df = pd.concat([d.sample(n=min(k, len(d)), random_state=0) for _, d in df.groupby("label")]).reset_index(drop=True)
    x = np.zeros((len(df), N), dtype=np.float32)
    x_rep = np.zeros_like(x)
    short = np.zeros(len(df), dtype=bool)
    for i, p in enumerate(df.file_path):
        w, sr = sf.read(str(ROOT / norm(p)), dtype="float32")
        assert sr == SR
        if w.ndim > 1:
            w = w[:, 0]
        if len(w) >= N:
            s = (len(w) - N) // 2
            x[i] = x_rep[i] = w[s:s + N]
        else:
            short[i] = True
            x[i, :len(w)] = w
            x_rep[i] = np.tile(w, N // len(w) + 1)[:N]
    y = (df.label == "real").to_numpy().astype(np.int8)
    return df, x, x_rep, y, short


def load_model(tag: str) -> torch.nn.Module:
    arch, ckpt, _ = MODELS[tag]
    m = get_model(arch, num_classes=2, num_samples=N)
    st = torch.load(ROOT / "experiments" / "checkpoints" / f"{ckpt}_best.pt", map_location="cpu", weights_only=True)
    consume_prefix_in_state_dict_if_present(st, "_orig_mod.")
    m.load_state_dict(st)
    return m.eval().to(dev)


@torch.inference_mode()
def score(m: torch.nn.Module, x: np.ndarray, bs: int) -> np.ndarray:
    out = []
    for i in range(0, len(x), bs):
        b = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = m(b)
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--sets", nargs="+", default=list(EVAL))
    ap.add_argument("--conds", nargs="+", default=list(CONDS))
    ap.add_argument("--limit", type=int, default=0, help="시험용: 라벨당 N개")
    args = ap.parse_args()

    models = {t: load_model(t) for t in args.models}
    print(f"device {dev} | models {list(models)} | {len(args.conds)} conditions", flush=True)
    for tset in args.sets:
        t0 = time.time()
        df, x, x_rep, y, short = load_set(tset, args.limit)
        ctx = {"x_rep": x_rep, "gid": np.arange(len(df))}
        cache = CACHE / (f"e3_scores_{tset}.npz" if not args.limit else f"e3_scores_{tset}_test.npz")
        store = dict(np.load(cache, allow_pickle=False)) if cache.exists() else {}
        if "y" in store and (len(store["y"]) != len(y) or not np.array_equal(store["y"], y)):
            store = {}
        store["y"], store["short"] = y, short
        print(f"[{tset}] {len(df)} clips (real {int(y.sum())}, fake {int((1 - y).sum())}, short {int(short.sum())})"
              f" loaded in {time.time() - t0:.0f}s", flush=True)
        for cname in args.conds:
            todo = [t for t in models if f"{t}|{cname}" not in store]
            if not todo:
                continue
            t1 = time.time()
            xp = CONDS[cname](x, ctx)
            t2 = time.time()
            for t in todo:
                store[f"{t}|{cname}"] = score(models[t], xp, MODELS[t][2])
            np.savez(cache, **store)
            print(f"  {cname:18s} perturb {t2 - t1:5.1f}s  score {time.time() - t2:6.1f}s", flush=True)
            del xp
        df[["file_path", "label", "tts_type"]].to_csv(CACHE / f"e3_clips_{tset}.csv", index=False)
        del x, x_rep
    print("done", flush=True)


if __name__ == "__main__":
    main()
