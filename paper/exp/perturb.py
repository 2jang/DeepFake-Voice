"""평가용 섭동(클립 하나 단위). 1주차 E3(paper/diag/e3_sensitivity.py)의 조건과 같은 정의다.

새로 학습한 모델의 표준 점검에 쓴다. AudioDataset 의 pre_transform 으로 넘기므로
모델이 쓰는 전처리(condition)보다 먼저 걸린다. 진짜·가짜 모두에 같은 처리가 걸린다.

  clean            그대로
  soxr_1pass_q16   전처리와 같은 대역 끝 감쇠 1회, 16비트 저장
  lp_7000_q16      7 kHz 저역통과, 16비트 저장
  noise_-60dB      백색 잡음 −60 dBFS
  noise_hi7k       −60 dBFS 잡음에서 7 kHz 위만 남긴 것 (대역 안 −69 dBFS)
  gain_-20dB       음량 −20 dB
  mp3_64k          MP3 64 kbps 부호화 후 복원
  zeros_dither     값이 정확히 0 인 표본에만 −80 dBFS 잡음 (디지털 무음만 없앤다)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "03_train"))
from audio_conditions import SR, lowpass, one_pass, quantize16  # noqa: E402

_HI7K = butter(8, 7000, btype="highpass", fs=SR, output="sos")


class Perturb:
    """(wav, rng) -> wav. DataLoader 워커로 넘어가야 하므로 클래스로 둔다(Windows 는 워커를 새로 띄운다)."""

    def __init__(self, name: str):
        if name not in SUITE:
            raise KeyError(f"모르는 섭동: {name} (가능: {list(SUITE)})")
        self.name = name

    def __call__(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(wav)
        if self.name == "soxr_1pass_q16":
            return quantize16(one_pass(wav))
        if self.name == "lp_7000_q16":
            return quantize16(lowpass(wav, 7000))
        if self.name == "noise_-60dB":
            return wav + np.float32(1e-3) * rng.standard_normal(n, dtype=np.float32)
        if self.name == "noise_hi7k":
            return wav + np.float32(1e-3) * sosfilt(_HI7K, rng.standard_normal(n, dtype=np.float32)).astype(np.float32)
        if self.name == "gain_-20dB":
            return wav * np.float32(0.1)
        if self.name == "mp3_64k":
            from augment import apply_codec

            y = apply_codec(wav, sr=SR, codec="mp3", bitrate="64k")
            return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
        if self.name == "zeros_dither":
            out, z = wav.copy(), wav == 0
            out[z] = np.float32(1e-4) * rng.standard_normal(int(z.sum()), dtype=np.float32)
            return out
        return wav


SUITE = ["clean", "soxr_1pass_q16", "lp_7000_q16", "noise_-60dB", "noise_hi7k", "gain_-20dB", "mp3_64k", "zeros_dither"]


def get(name: str):
    return None if name == "clean" else Perturb(name)
