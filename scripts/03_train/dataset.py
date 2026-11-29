"""Audio dataset for anti-spoofing training and evaluation.

증강 지원:
  augment_config dict를 전달하면 학습 시 on-the-fly 증강을 적용한다.
  augment_config 예시:
    {
      "musan_dir": "data/musan/musan",
      "musan_snr_range": [10, 20],
      "musan_prob": 0.5,
      "codec": "mp3",
      "codec_bitrate": "64k",
      "codec_prob": 0.3,
      "codec_cache_dir": "data/codec_cache/mp3_64k",  # 사전 계산 캐시
    }

  codec_cache_dir가 있으면 사전 계산된 파일을 로드한다 (precompute_codec.py로 생성).
  없으면 on-the-fly 인코딩 (느림: ~40 it/s → ~9 it/s).

입력 규격 조건 (audio_conditions.py, 논문 실험 E5):
  condition     규격 통일. 학습·검증·평가 모두에 건다. 예: {"name": "harmonize", "lowpass_hz": 6500}
  format_aug    무작위 규격 증강. 학습할 때만 건다. 예: {"band": {"prob": 0.7}}
  pre_transform 평가용 섭동. (wav, rng) -> wav 인 함수. condition 보다 먼저 건다
                (입력 규격이 바뀐 상황을 만든 뒤, 모델이 쓰는 전처리를 그대로 거치게 한다).
  셋 다 주지 않으면 이전과 똑같이 동작한다.
  처리 순서: 읽기 → 자르기·채우기 → (기존 증강) → pre_transform → format_aug → condition

짧은 클립을 채우는 방식 (pad_mode, 논문 4주차):
  "zero"    뒤를 0 으로 채운다(기본값, 이전과 같다).
  "repeat"  같은 클립을 처음부터 되풀이해 채운다(ASVspoof 기준선의 방식). 0 인 꼬리가 없으므로
            음량을 맞출 때 쓰는 유효 길이도 전체 길이가 된다.
  0 으로 채우면 꼬리가 가짜 쪽 증거로 쓰여서 클립의 길이가 점수에 섞인다(4주차 문서 3.4절).
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    """Loads waveform from manifest CSV, pads/crops to fixed length."""

    LABEL_MAP = {"real": 1, "fake": 0}

    def __init__(
        self,
        manifest_path: str | Path,
        num_samples: int = 64_000,
        is_train: bool = True,
        seed: int = 42,
        augment_config: dict | None = None,
        condition: dict | None = None,
        format_aug: dict | None = None,
        pre_transform=None,
        pad_mode: str = "zero",
    ):
        if pad_mode not in ("zero", "repeat"):
            raise ValueError(f"pad_mode 는 'zero' 또는 'repeat' 이어야 한다: {pad_mode!r}")
        self.pad_mode = pad_mode
        self.df = pd.read_csv(manifest_path)
        self.num_samples = num_samples
        self.is_train = is_train
        self.seed = seed
        self.rng = random.Random(seed)
        self.condition = condition  # None 이면 끔. 빈 dict 는 기본값으로 켬
        self.pre_transform = pre_transform
        self.format_aug = None
        if is_train and format_aug is not None:
            from audio_conditions import FormatAugment
            self.format_aug = FormatAugment(format_aug)
        self._np_rng = None  # 워커마다 따로 만든다 (_rng 참고)
        self.augment_config = augment_config if (is_train and augment_config) else None
        self.noise_pool = None
        self.codec_cache_dir = None

        if self.augment_config:
            if self.augment_config.get("musan_dir"):
                from augment import MUSANNoisePool
                self.noise_pool = MUSANNoisePool(
                    self.augment_config["musan_dir"],
                    category=self.augment_config.get("musan_category", "noise"),
                    seed=seed,
                )
            if self.augment_config.get("codec_cache_dir"):
                self.codec_cache_dir = Path(self.augment_config["codec_cache_dir"])
                if self.codec_cache_dir.exists():
                    print(f"  Codec cache: {self.codec_cache_dir}")
                else:
                    print(f"  Codec cache 없음: {self.codec_cache_dir} → on-the-fly 인코딩 (느림)")
                    self.codec_cache_dir = None

    def __len__(self) -> int:
        return len(self.df)

    def _rng(self, idx: int) -> np.random.Generator:
        """규격 처리에 쓰는 난수.

        학습: 워커마다 다른 흐름을 쓴다(워커가 데이터셋을 복사해 가므로 여기서 처음 쓸 때 만든다).
        평가: 표본 번호로만 정한다. 워커 수, 모델, 실행 순서와 무관하게 같은 잡음이 들어간다.
        """
        if not self.is_train:
            return np.random.default_rng([20261127, idx])
        if self._np_rng is None:
            from torch.utils.data import get_worker_info
            info = get_worker_info()
            self._np_rng = np.random.default_rng([self.seed, info.id + 1 if info else 0])
        return self._np_rng

    def _resolve_codec_path(self, file_path: str) -> Path | None:
        """캐시 디렉토리에서 codec 사전 계산 파일 경로를 반환. 없으면 None."""
        if self.codec_cache_dir is None:
            return None
        p = Path(file_path.replace("\\", "/"))
        rel = p.relative_to(Path.cwd()) if p.is_absolute() else p
        cached = self.codec_cache_dir / rel
        return cached if cached.exists() else None

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        label = self.LABEL_MAP[row["label"]]

        file_path = row["file_path"].replace("\\", "/")

        # codec 캐시: codec_cache_dir가 설정된 경우에만 여기서 codec 결정.
        # 캐시가 없으면 _apply_augmentation에서 on-the-fly 처리 (기존 동작 유지).
        codec_decided = False
        use_codec_cache = False
        if self.codec_cache_dir and self.augment_config and self.augment_config.get("codec"):
            codec_decided = True
            if self.rng.random() < self.augment_config.get("codec_prob", 0.3):
                cached = self._resolve_codec_path(file_path)
                if cached is not None:
                    wav, sr = sf.read(str(cached), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav[:, 0]
                    use_codec_cache = True

        if not use_codec_cache:
            wav, sr = sf.read(file_path, dtype="float32")
            if wav.ndim > 1:
                wav = wav[:, 0]

        valid_len = min(len(wav), self.num_samples)  # 0 으로 채우기 전의 길이
        if len(wav) > self.num_samples:
            if self.is_train:
                start = self.rng.randint(0, len(wav) - self.num_samples)
            else:
                start = (len(wav) - self.num_samples) // 2
            wav = wav[start : start + self.num_samples]
        elif len(wav) < self.num_samples:
            if self.pad_mode == "repeat" and len(wav):
                wav = np.tile(wav, self.num_samples // len(wav) + 1)[: self.num_samples]
                valid_len = self.num_samples  # 0 인 꼬리가 없다
            else:
                wav = np.pad(wav, (0, self.num_samples - len(wav)))

        if self.augment_config:
            wav = self._apply_augmentation(wav, skip_codec=codec_decided)

        if self.pre_transform is not None or self.format_aug is not None or self.condition is not None:
            rng = self._rng(idx)
            if self.pre_transform is not None:
                wav = self.pre_transform(wav, rng)
            if self.format_aug is not None:
                wav = self.format_aug(wav, rng, valid_len)
            if self.condition is not None:
                from audio_conditions import harmonize
                wav = harmonize(wav, self.condition, rng, valid_len)
            wav = np.ascontiguousarray(wav, dtype=np.float32)

        return torch.from_numpy(wav), label

    def _apply_augmentation(self, wav: np.ndarray, skip_codec: bool = False) -> np.ndarray:
        """설정에 따라 확률적으로 증강 적용."""
        cfg = self.augment_config

        # MUSAN noise
        if self.noise_pool and self.rng.random() < cfg.get("musan_prob", 0.5):
            from augment import add_noise_snr
            snr_lo, snr_hi = cfg.get("musan_snr_range", [10, 20])
            snr_db = self.rng.uniform(snr_lo, snr_hi)
            noise = self.noise_pool.sample(len(wav))
            wav = add_noise_snr(wav, noise, snr_db)

        # Codec compression (캐시에서 이미 로드한 경우 건너뜀)
        if not skip_codec and cfg.get("codec") and self.rng.random() < cfg.get("codec_prob", 0.3):
            from augment import apply_codec
            wav = apply_codec(
                wav,
                sr=16_000,
                codec=cfg["codec"],
                bitrate=cfg.get("codec_bitrate", "64k"),
            )

        return wav
