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
# 학습 분할별 모델. 기본 실행에는 넣지 않고 --models 로 골라 돌린다.
SPLIT_MODELS = {f"{a}_{c}": (a, f"{a}_{c}", bs) for a, bs in (("lcnn", 256), ("rawnet2", 64), ("aasist", 24))
                for c in ("c1", "c2", "c3")}
ALL_MODELS = {**MODELS, **SPLIT_MODELS}
PER_CLASS = {"T1": 10_000, "T2": 2_500, "T3": 2_500}  # T1 은 전체(982개)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── 섭동 ───────────────────────────────────────────────────────────────
def chunked(fn, x: np.ndarray, size: int = 500) -> np.ndarray:
    return np.concatenate([fn(x[i:i + size]) for i in range(0, len(x), size)]).astype(np.float32)


def lowpass(cut: float):
    sos = butter(8, cut, fs=SR, output="sos")
    return lambda x, ctx: chunked(lambda b: sosfiltfilt(sos, b, axis=-1), x)


def q16(x: np.ndarray) -> np.ndarray:
    """16비트 WAV 로 저장했다가 다시 읽은 것과 같은 양자화. 전처리(sf.write 기본값 PCM_16)가 남기는 것과 같다."""
    return (np.clip(np.round(x * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)


def with_q16(fn):
    """섭동 뒤에 16비트 양자화. 부동소수 그대로면 실제 파일에는 없는 깊이의 빈 대역이 생길 수 있어 그 대조군이다."""
    return lambda x, ctx: q16(fn(x, ctx))


def roundtrip(mid_sr: int, quantize: bool = False):
    """16k -> mid -> 16k. 전처리와 같은 리샘플러(soxr HQ).

    quantize=True 면 중간 파일과 최종 파일을 모두 16비트로 저장한 것처럼 만든다
    (원본이 mid_sr 로 배포됐다가 전처리로 16k 가 된 경로의 모사).
    """
    def f(x, ctx):
        out = np.empty_like(x)
        for i, c in enumerate(x):
            mid = soxr.resample(c, SR, mid_sr, quality="HQ")
            if quantize:
                mid = q16(mid)
            y = soxr.resample(mid, mid_sr, SR, quality="HQ")
            out[i] = y[:N] if len(y) >= N else np.pad(y, (0, N - len(y)))
        return q16(out) if quantize else out
    return f


def soxr_one_pass(x, ctx):
    """전처리가 남기는 것과 같은 대역 끝 감쇠를 **한 번만** 건다.

    16k→32k(soxr HQ)로 올린 뒤 짝수 표본만 취한다. 32k 신호에는 8kHz 위 성분이 없어 표본을 솎아도
    겹침(aliasing)이 생기지 않고, 시간도 어긋나지 않는다. 백색잡음으로 잰 응답은 전처리의
    22.05k/24k/44.1k→16k 와 같다(7.5kHz -0.4 dB, 7.75kHz -16 dB, 7.9kHz -51 dB).
    왕복(rt_up_*)은 같은 감쇠가 두 번 걸려 실제 전처리 파일보다 대역 끝이 더 깊게 빈다.
    """
    out = np.empty_like(x)
    for i, c in enumerate(x):
        out[i] = soxr.resample(c, SR, 2 * SR, quality="HQ")[::2][:N]
    return out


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


def trim_sil(x, ctx):
    """파일 앞뒤의 무음(-50 dBFS 미만 20ms 프레임)을 잘라낸 뒤 가운데 4초를 다시 잡는다."""
    return ctx["x_trim"]


def trim_edges(w: np.ndarray, thr_db: float = -50.0, frame: int = 320) -> np.ndarray:
    """앞뒤 무음 프레임 제거. features.py 의 무음 정의와 같다. 전부 무음이면 그대로 둔다."""
    n = len(w) // frame
    if n == 0:
        return w
    db = 20 * np.log10(np.sqrt((w[:n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-9)
    act = np.flatnonzero(db >= thr_db)
    if len(act) == 0:
        return w
    end = (act[-1] + 1) * frame if act[-1] < n - 1 else len(w)
    return w[act[0] * frame:end]


def center_crop(w: np.ndarray) -> np.ndarray:
    """train.py 의 평가 방식: 가운데 4초, 짧으면 뒤를 0으로 채움."""
    if len(w) >= N:
        s = (len(w) - N) // 2
        return w[s:s + N]
    return np.pad(w, (0, N - len(w)))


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
    "noise_1e-4_hi7k": white(1e-4, (7000, SR / 2)),                          # 같은 비교를 10배 약한 잡음으로
    "noise_1e-4_lo7k": white(1e-4, (0, 7000)),
    "gain_-20dB": gain(-20), "gain_-6dB": gain(-6), "peak_norm": peak_norm,
    "repeat_pad": repeat_pad,
    "trim_sil": trim_sil,             # 앞뒤 무음 길이 단서를 없앤다
    "zeros_dither": zeros_dither,     # 디지털 무음만 없앤다
    "gate_to_zero": gate_to_zero,     # 모두에게 디지털 무음을 만든다
    "mp3_64k": mp3("64k"), "mp3_128k": mp3("128k"),
    # 16비트 양자화 대조군: 섭동한 클립을 실제 파일처럼 16비트로 저장한 경우
    "q16": lambda x, ctx: q16(x),     # 원본은 이미 16비트라 clean 과 점수가 같아야 한다 (확인용)
    **{f"rt_up_{m}_q16": roundtrip(m, quantize=True) for m in (22050, 24000, 44100)},
    "lp_7750_q16": with_q16(lowpass(7750)), "lp_7000_q16": with_q16(lowpass(7000)),
    "soxr_1pass_q16": with_q16(soxr_one_pass),   # 전처리와 같은 감쇠를 한 번만: 가장 현실에 가까운 조건
}


# ── 데이터·모델 ─────────────────────────────────────────────────────────
def load_set(tset: str, limit: int = 0):
    df = pd.read_csv(ROOT / "manifests" / EVAL[tset])
    k = limit or PER_CLASS[tset]
    df = pd.concat([d.sample(n=min(k, len(d)), random_state=0) for _, d in df.groupby("label")]).reset_index(drop=True)
    x = np.zeros((len(df), N), dtype=np.float32)
    x_rep = np.zeros_like(x)
    x_trim = np.zeros_like(x)
    short = np.zeros(len(df), dtype=bool)
    trimmed_s = np.zeros(len(df), dtype=np.float32)   # 잘려 나간 앞뒤 무음 길이(초)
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
        wt = trim_edges(w)
        trimmed_s[i] = (len(w) - len(wt)) / SR
        x_trim[i] = center_crop(wt)
    y = (df.label == "real").to_numpy().astype(np.int8)
    return df, x, x_rep, x_trim, y, short, trimmed_s


def load_model(tag: str) -> torch.nn.Module:
    arch, ckpt, _ = ALL_MODELS[tag]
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
        df, x, x_rep, x_trim, y, short, trimmed_s = load_set(tset, args.limit)
        ctx = {"x_rep": x_rep, "x_trim": x_trim, "gid": np.arange(len(df))}
        cache = CACHE / (f"e3_scores_{tset}.npz" if not args.limit else f"e3_scores_{tset}_test.npz")
        store = dict(np.load(cache, allow_pickle=False)) if cache.exists() else {}
        if "y" in store and (len(store["y"]) != len(y) or not np.array_equal(store["y"], y)):
            store = {}
        store["y"], store["short"], store["trimmed_s"] = y, short, trimmed_s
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
                store[f"{t}|{cname}"] = score(models[t], xp, ALL_MODELS[t][2])
            np.savez(cache, **store)
            print(f"  {cname:18s} perturb {t2 - t1:5.1f}s  score {time.time() - t2:6.1f}s", flush=True)
            del xp
        df[["file_path", "label", "tts_type"]].to_csv(CACHE / f"e3_clips_{tset}.csv", index=False)
        del x, x_rep, x_trim
    print("done", flush=True)


if __name__ == "__main__":
    main()
