"""dataset.AudioDataset 의 짧은 클립 채우기(pad_mode)와 make_configs 의 --pad 단위 테스트.

실행: cd scripts/03_train && python -m pytest test_dataset_padding.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from audio_conditions import rms_dbfs
from dataset import AudioDataset

N, SR = 64_000, 16_000
HARM = {"name": "harmonize", "highpass_hz": 60, "lowpass_hz": 6500, "rms_dbfs": -23.0, "dither_dbfs": -60.0}


@pytest.fixture()
def manifest(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for name, n in (("short", 20_000), ("exact", N), ("long", 100_000)):
        x = (0.1 * rng.standard_normal(n)).astype(np.float32)
        path = tmp_path / f"{name}.wav"
        sf.write(str(path), x, SR, subtype="FLOAT")
        rows.append({"file_path": str(path), "label": "real" if name != "long" else "fake"})
    out = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def _wav(ds: AudioDataset, i: int) -> np.ndarray:
    return ds[i][0].numpy()


def test_default_is_zero_padding(manifest: Path):
    a, b = AudioDataset(manifest, N, is_train=False), AudioDataset(manifest, N, is_train=False, pad_mode="zero")
    x = _wav(a, 0)
    assert x.shape == (N,) and np.array_equal(x, _wav(b, 0))
    assert np.all(x[20_000:] == 0) and np.any(x[:20_000] != 0)   # 뒤가 0 으로 채워진다


def test_repeat_padding_tiles_the_clip(manifest: Path):
    z, r = AudioDataset(manifest, N, is_train=False), AudioDataset(manifest, N, is_train=False, pad_mode="repeat")
    x, y = _wav(z, 0), _wav(r, 0)
    assert y.shape == (N,)
    assert np.array_equal(y[:20_000], x[:20_000])               # 앞부분은 원래 클립
    assert np.array_equal(y[20_000:40_000], x[:20_000])         # 이어서 처음부터 되풀이
    assert np.array_equal(y[60_000:], x[:4_000])                # 마지막 조각은 잘린다
    assert (y == 0).sum() < 10                                  # 0 인 꼬리가 없다


def test_clips_of_full_length_are_unchanged(manifest: Path):
    z, r = AudioDataset(manifest, N, is_train=False), AudioDataset(manifest, N, is_train=False, pad_mode="repeat")
    for i in (1, 2):                                            # 정확히 4초, 4초보다 긴 클립
        assert np.array_equal(_wav(z, i), _wav(r, i))


def test_repeat_padding_in_training_mode(manifest: Path):
    r = AudioDataset(manifest, N, is_train=True, seed=1, pad_mode="repeat")
    y = _wav(r, 0)
    assert y.shape == (N,) and (y == 0).sum() < 10
    assert _wav(r, 2).shape == (N,)                             # 긴 클립은 무작위로 잘린다


def test_harmonize_level_uses_whole_clip_when_repeated(manifest: Path):
    z = _wav(AudioDataset(manifest, N, is_train=False, condition=HARM), 0)
    r = _wav(AudioDataset(manifest, N, is_train=False, condition=HARM, pad_mode="repeat"), 0)
    assert abs(rms_dbfs(z[40_000:]) - (-60.0)) < 1.0            # 0 채움: 꼬리는 잡음 수준만 남는다
    assert abs(rms_dbfs(z[:20_000]) - (-23.0)) < 0.5
    assert abs(rms_dbfs(r) - (-23.0)) < 0.5                     # 되풀이: 4초 전체가 목표 음량
    assert abs(rms_dbfs(r[40_000:]) - (-23.0)) < 1.5            # 꼬리에도 말소리가 있다


def test_unknown_pad_mode_is_rejected(manifest: Path):
    with pytest.raises(ValueError):
        AudioDataset(manifest, N, is_train=False, pad_mode="reflect")


def test_make_configs_pad_option():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper" / "exp"))
    import make_configs as mc

    base = mc.make("lcnn", "MKS", "harm", 0, 10, 10, "", False, False)
    rp = mc.make("lcnn", "MKS", "harm", 0, 10, 10, "", False, False, 4, "repeat")
    assert base["experiment"] == "lcnn_MKS_harm_s0" and "pad_mode" not in base["data"]   # 기본값은 예전 설정과 같다
    assert rp["experiment"] == "lcnn_MKS_harm_s0_rp" and rp["data_combo"] == "MKS_rp"
    assert rp["data"]["pad_mode"] == "repeat"
    speed = mc.make("rawnet2", "MKS", "aug_all", 1, 1, 1, "speed", False, True, 16, "repeat")
    assert speed["experiment"] == "rawnet2_MKS_aug_all_s1_e1_rp_speed" and speed["data_combo"] == "MKS_e1_rp"
