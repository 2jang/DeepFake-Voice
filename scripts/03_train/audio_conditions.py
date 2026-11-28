"""입력 규격을 다루는 두 가지 처리 (논문 실험 E5).

배경: 진짜와 가짜가 서로 다른 말뭉치에서 오면 녹음 규격(대역 끝, 디지털 무음, 음량)이 라벨과 같이 움직인다.
모델이 합성 여부 대신 규격을 배우지 못하게 하는 방법을 두 가지로 비교한다.

1. harmonize — 규격 통일. 학습·검증·평가의 **모든** 음성에 같은 처리를 건다.
       대역 통과(기본 60 Hz ~ 6.5 kHz) → 음량 정규화(RMS −23 dBFS) → 같은 수준의 백색 잡음(−60 dBFS)
   - 6.5 kHz 위는 리샘플러의 흔적이 남는 대역이라 잘라낸다. 그 자리는 잡음으로 똑같이 채워진다.
   - 잡음은 정확히 0 인 구간(디지털 무음, 짧은 음성 뒤의 0 채움)을 없애고, 출처별 소음 바닥 차이를 덮는다.
   - 음량 정규화 뒤에 잡음을 넣으므로 신호 대 잡음비가 모든 파일에서 같다.

2. FormatAugment — 무작위 규격 증강. 학습할 때만 건다. 평가는 원본 그대로 한다.
       저역 차단(선택) → 대역 모양(저역통과 / 리샘플 왕복 / 전처리와 같은 감쇠 1회) → 코덱
       → 음량 → 16비트 양자화 → 소음 바닥
   증강은 학습에서 본 종류만 막는다(1주차 결과). 그래서 규격이 달라지는 다섯 축을 모두 넣는다.

설정은 YAML 에서 넘긴다. train.py 와 dataset.py 가 쓴다.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 16_000

HARMONIZE_DEFAULTS = {"highpass_hz": 60, "lowpass_hz": 6500, "rms_dbfs": -23.0, "dither_dbfs": -60.0}

FORMAT_AUG_DEFAULTS = {
    "highpass": {"prob": 0.3, "hz": [20, 120]},
    "band": {
        "prob": 0.7,
        "lowpass_hz": [3500, 7900],
        "roundtrip_sr": [8000, 11025, 12000, 22050, 24000, 32000, 44100, 48000],
        "one_pass": True,
    },
    "codec": {"prob": 0.15, "bitrates": ["32k", "64k", "128k"]},
    "level": {"prob": 0.8, "rms_dbfs": [-45, -12]},
    "quantize": {"prob": 0.5},
    "floor": {"prob": 0.8, "dbfs": [-90, -50]},
}


@lru_cache(maxsize=256)
def _sos(kind: str, hz: int, order: int):
    return butter(order, hz, btype=kind, fs=SR, output="sos")


def lowpass(wav: np.ndarray, hz: float) -> np.ndarray:
    """8차 버터워스를 앞뒤로 건다(위상 지연 없음). 차단 주파수는 10 Hz 단위로 맞춘다."""
    return sosfiltfilt(_sos("lowpass", int(round(hz / 10) * 10), 8), wav).astype(np.float32)


def highpass(wav: np.ndarray, hz: float) -> np.ndarray:
    return sosfiltfilt(_sos("highpass", int(round(hz)), 4), wav).astype(np.float32)


def roundtrip(wav: np.ndarray, mid_sr: int) -> np.ndarray:
    """16 kHz → mid_sr → 16 kHz (전처리와 같은 soxr HQ). mid_sr 가 16 kHz 보다 낮으면 대역이 실제로 줄어든다."""
    import soxr

    n = len(wav)
    out = soxr.resample(soxr.resample(wav, SR, mid_sr, quality="HQ"), mid_sr, SR, quality="HQ")
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out[:n].astype(np.float32)


def one_pass(wav: np.ndarray) -> np.ndarray:
    """전처리가 남기는 대역 끝 감쇠를 한 번만 건다: 16 kHz → 32 kHz 로 올린 뒤 짝수 표본만 남긴다."""
    import soxr

    n = len(wav)
    return soxr.resample(wav, SR, 2 * SR, quality="HQ")[::2][:n].astype(np.float32)


def rms_dbfs(wav: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(wav, dtype=np.float64)) + 1e-12))


def set_level(wav: np.ndarray, target_dbfs: float, valid_len: int | None = None, max_gain_db: float = 40.0) -> np.ndarray:
    """RMS 를 target_dbfs 로 맞춘다. 0 으로 채운 뒷부분(valid_len 뒤)은 RMS 계산에서 뺀다."""
    ref = wav[:valid_len] if valid_len else wav
    gain_db = min(target_dbfs - rms_dbfs(ref), max_gain_db)  # 거의 무음인 입력을 끝없이 키우지 않는다
    return (wav * np.float32(10 ** (gain_db / 20))).astype(np.float32)


def add_floor(wav: np.ndarray, dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """RMS 가 dbfs 인 백색 잡음을 더한다."""
    return wav + np.float32(10 ** (dbfs / 20)) * rng.standard_normal(len(wav), dtype=np.float32)


def quantize16(wav: np.ndarray) -> np.ndarray:
    return (np.clip(np.round(wav * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)


def harmonize(wav: np.ndarray, cfg: dict, rng: np.random.Generator, valid_len: int | None = None) -> np.ndarray:
    """규격 통일. cfg 의 값이 None 이면 그 단계를 건너뛴다(단계별 기여를 볼 때 쓴다)."""
    c = {**HARMONIZE_DEFAULTS, **(cfg or {})}
    if c["highpass_hz"]:
        wav = highpass(wav, c["highpass_hz"])
    if c["lowpass_hz"]:
        wav = lowpass(wav, c["lowpass_hz"])
    if c["rms_dbfs"] is not None:
        wav = set_level(wav, c["rms_dbfs"], valid_len)
    if c["dither_dbfs"] is not None:
        wav = add_floor(wav, c["dither_dbfs"], rng)
    return wav.astype(np.float32)


class FormatAugment:
    """무작위 규격 증강. 설정에서 빠진 항목은 기본값을 쓰고, prob 를 0 으로 주면 그 축을 끈다."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.cfg = {k: {**v, **(cfg.get(k) or {})} for k, v in FORMAT_AUG_DEFAULTS.items()}

    def __call__(self, wav: np.ndarray, rng: np.random.Generator, valid_len: int | None = None) -> np.ndarray:
        c = self.cfg
        if rng.random() < c["highpass"]["prob"]:
            wav = highpass(wav, rng.uniform(*c["highpass"]["hz"]))

        if rng.random() < c["band"]["prob"]:
            kinds = ["lowpass", "roundtrip"] + (["one_pass"] if c["band"]["one_pass"] else [])
            kind = kinds[int(rng.integers(len(kinds)))]
            if kind == "lowpass":
                wav = lowpass(wav, rng.uniform(*c["band"]["lowpass_hz"]))
            elif kind == "roundtrip":
                rates = c["band"]["roundtrip_sr"]
                wav = roundtrip(wav, int(rates[int(rng.integers(len(rates)))]))
            else:
                wav = one_pass(wav)

        if rng.random() < c["codec"]["prob"]:
            from augment import apply_codec

            rates = c["codec"]["bitrates"]
            wav = apply_codec(wav, sr=SR, codec="mp3", bitrate=rates[int(rng.integers(len(rates)))])

        if rng.random() < c["level"]["prob"]:
            wav = np.clip(set_level(wav, rng.uniform(*c["level"]["rms_dbfs"]), valid_len), -1.0, 1.0)

        if rng.random() < c["quantize"]["prob"]:
            wav = quantize16(wav)

        if rng.random() < c["floor"]["prob"]:
            wav = add_floor(wav, rng.uniform(*c["floor"]["dbfs"]), rng)
        return wav.astype(np.float32)


if __name__ == "__main__":  # 간단한 확인: python scripts/03_train/audio_conditions.py
    import time

    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(64_000)).astype(np.float32)
    x[32_000:] = 0.0  # 뒤 절반은 디지털 무음

    y = harmonize(x, {}, rng)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    band = lambda lo, hi: 10 * np.log10(spec[(f >= lo) & (f < hi)].mean())  # noqa: E731
    print(f"harmonize: RMS {rms_dbfs(y):.1f} dBFS, 뒤 절반 RMS {rms_dbfs(y[32_000:]):.1f} dBFS, 0 인 표본 {(y == 0).sum()}")
    print(f"  대역 수준(1~6 kHz 대비): 7~7.5 kHz {band(7000, 7500) - band(1000, 6000):+.1f} dB, "
          f"7.5~8 kHz {band(7500, 8000) - band(1000, 6000):+.1f} dB")

    aug = FormatAugment()
    for name, fn in (("harmonize", lambda w: harmonize(w, {}, rng)), ("format_aug", lambda w: aug(w, rng))):
        t0 = time.perf_counter()
        for _ in range(200):
            fn(x)
        print(f"{name}: 4초 클립 하나에 {(time.perf_counter() - t0) / 200 * 1000:.1f} ms")
