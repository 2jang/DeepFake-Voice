"""audio_conditions.py 와 metrics.class_rates 의 단위 테스트.

실행: cd scripts/03_train && python -m pytest test_audio_conditions.py -q
"""
from __future__ import annotations

import numpy as np

from audio_conditions import SR, FormatAugment, harmonize, one_pass, quantize16, rms_dbfs
from metrics import class_rates

N = 64_000


def _speechlike(seed: int = 0, level: float = 0.1, pad_from: int | None = None) -> np.ndarray:
    x = (level * np.random.default_rng(seed).standard_normal(N)).astype(np.float32)
    if pad_from is not None:
        x[pad_from:] = 0.0
    return x


def _band_db(x: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(10 * np.log10(spec[(f >= lo) & (f < hi)].mean() + 1e-30))


def test_harmonize_sets_level_and_removes_digital_silence():
    x = _speechlike(level=0.3, pad_from=40_000)
    y = harmonize(x, {}, np.random.default_rng(1), valid_len=40_000)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert abs(rms_dbfs(y[:40_000]) - (-23.0)) < 0.2       # 채우기 전 구간의 음량이 목표값
    assert (y == 0).sum() == 0                             # 정확한 0 이 남지 않는다
    assert abs(rms_dbfs(y[40_000:]) - (-60.0)) < 1.0       # 채운 구간은 잡음 수준


def test_harmonize_level_is_independent_of_input_gain():
    a = harmonize(_speechlike(level=0.3), {}, np.random.default_rng(1))
    b = harmonize(_speechlike(level=0.003), {}, np.random.default_rng(1))
    assert np.allclose(a, b, atol=1e-4)                    # 입력 음량이 100배 달라도 결과가 같다


def test_harmonize_top_band_is_the_same_with_or_without_resampler_notch():
    x = _speechlike()
    plain = harmonize(x, {}, np.random.default_rng(1))
    notched = harmonize(quantize16(one_pass(x)), {}, np.random.default_rng(1))
    # 7.5 kHz 위는 잡음만 남으므로 리샘플러를 거쳤는지와 무관하다
    assert abs(_band_db(plain, 7500, 8000) - _band_db(notched, 7500, 8000)) < 0.5
    # 처리하지 않으면 같은 대역이 크게 다르다(이 테스트가 의미 있는지 확인)
    assert _band_db(x, 7800, 8000) - _band_db(one_pass(x), 7800, 8000) > 20


def test_harmonize_steps_can_be_switched_off():
    x = _speechlike(level=0.3, pad_from=40_000)
    y = harmonize(x, {"rms_dbfs": None, "dither_dbfs": None}, np.random.default_rng(1))
    assert (np.abs(y[45_000:60_000]) < 1e-6).all()         # 잡음을 끄면 무음 구간이 그대로 남는다


def test_format_augment_keeps_shape_and_is_finite():
    aug = FormatAugment()
    rng = np.random.default_rng(0)
    x = _speechlike()
    outs = [aug(x, rng) for _ in range(40)]
    assert all(o.shape == x.shape and o.dtype == np.float32 and np.isfinite(o).all() for o in outs)
    assert len({round(rms_dbfs(o), 1) for o in outs}) > 5  # 음량이 실제로 흔들린다


def test_format_augment_can_be_disabled_per_axis():
    off = {k: {"prob": 0.0} for k in ("highpass", "band", "codec", "level", "quantize", "floor")}
    x = _speechlike()
    assert np.array_equal(FormatAugment(off)(x, np.random.default_rng(0)), x)


def test_class_rates():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.3, 0.2, 0.1])
    r = class_rates(labels, scores, 0.5)
    assert r["real_acc"] == 0.75 and r["fake_acc"] == 0.75
    # 문턱값을 올리면 진짜를 덜 받아들이고 가짜를 더 걸러낸다
    r = class_rates(labels, scores, 0.75)
    assert r["real_acc"] == 0.5 and r["fake_acc"] == 1.0
