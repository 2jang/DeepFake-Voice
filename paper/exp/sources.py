"""분할(v3)에 쓰는 출처 정보: 진짜 음성의 실제 화자, 가짜 음성의 합성기 계열, 원본 규격.

기존 manifest 의 speaker_id 는 분할 기준으로 쓰기에 부족하다.
  - AI Hub: speaker_id 가 폴더 이름(TS_구연체_001, VS_구연체_001 ...)이라 706개지만, 라벨 파일의
    reciter.id 로 보면 화자는 89명이다. 같은 화자가 TS·VS 와 여러 발화 스타일 폴더에 나뉘어 있다.
  - M-AILABS: 'mix' 분류의 책은 여러 사람이 읽은 것이라 화자를 알 수 없다.
  - CommonVoice(SpeechFake 의 진짜): 화자 정보가 없다. 파일 하나가 화자 하나로 적혀 있다.
    CommonVoice 공식 분할(train/dev/test)은 화자가 겹치지 않으므로 그 폴더 이름을 쓴다.
  - MLAAD: speaker_id 가 '언어_모델'이다. meta.csv 에 모델 구조(architecture)와, 합성에 쓴
    M-AILABS 원본 파일(original_file)이 있다.
  - original_sr 열은 전부 16000 으로 잘못 적혀 있다(preprocess.py 가 변환한 뒤의 값을 적었다).

이 모듈은 처리된 파일 전체(품질 통과분)에 아래 열을 붙여 돌려준다.
  pair        출처 짝: M(M-AILABS + MLAAD), K(AI Hub + KoAAD), S(CommonVoice + SpeechFake)
  source      mailabs / mlaad / aihub / koaad / cv / sfmd
  spk         진짜: 실제 화자. MLAAD 가짜: 합성에 쓴 M-AILABS 원본의 화자. 그 외는 빈 문자열
  spk_cat     M-AILABS 분류(female / male / mix). MLAAD 는 원본 화자의 분류
  arch        합성기 이름(MLAAD 는 meta.csv 의 architecture)
  system      합성기 계열(여러 데이터셋에 걸쳐 같은 이름으로 맞춘 것)
  grp         화자 정보가 없는 출처에서 검증 분할을 나눌 때 쓰는 묶음
                cv: CommonVoice 공식 분할 폴더, koaad: 음성 이름 접두사 또는 기사,
                sfmd(SeedVC): 변환에 쓴 CommonVoice 파일
  native_sr / native_fmt   원본 파일의 샘플레이트와 형식

실행(확인용): python paper/exp/sources.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments" / "paper_cache"
BS = chr(92)

MAILABS_LANGS = ("de", "en", "es", "fr", "it", "pl", "ru", "uk")
PROBE_SPEAKER = "mailabs_de_rebecca_braunert_plunkett"  # 책마다 원본 샘플레이트가 다른 화자(자연 실험용)

# 합성기 계열. 이름이 다르지만 같은 구조이거나 한쪽이 다른 쪽을 바탕으로 만든 것을 하나로 묶는다.
# 묶음은 분할을 더 엄격하게 만드는 방향으로만 작용한다(같은 계열은 학습과 평가에 나뉘지 않는다).
# 일부 관계는 공개 설명을 기억에 의존해 적었다(표시: *). 틀렸더라도 서로 다른 계열을 한쪽에 몰 뿐이다.
FAMILY = {
    # Bark
    "bark": "bark", "suno/bark": "bark", "suno/bark-small": "bark",
    # VITS 구조 (MMS-TTS 는 VITS, Coqui 의 jenny 도 VITS)
    "vits": "vits", "vits-neon": "vits", "vits--neon": "vits", "vits-male": "vits", "vits-female": "vits",
    "jenny": "vits",
    # XTTS (viXTTS 는 XTTS-v2 를 미세조정한 모델 *)
    "xtts_v2": "xtts", "xtts_v1.1": "xtts", "vixtts": "xtts", "xtts2": "xtts",
    # Tacotron 계열 (Capacitron 은 Tacotron 2 기반)
    "tacotron2": "tacotron", "tacotron2-ddc": "tacotron", "tacotron2-dca": "tacotron",
    "tacotron2-ddc_ph": "tacotron", "tacotron2-ddc-gst": "tacotron", "tacotron-ddc": "tacotron",
    "capacitron-t2-c50": "tacotron",
    # MeloTTS 와 OpenVoice (OpenVoice V2 는 MeloTTS 를 기본 화자 합성기로 쓴다)
    "melotts": "melo_openvoice", "openvoicev2": "melo_openvoice", "openvoice": "melo_openvoice",
    # Edge-TTS
    "edge-tts": "edge_tts", "edgetts": "edge_tts",
    # Resemble (Chatterbox 는 Resemble AI 의 공개 모델)
    "chatterbox": "resemble", "resemble.ai (april 12th, 2025)": "resemble",
    # StyleTTS 2 계열 (Kokoro 는 StyleTTS 2 구조. Kitten-TTS 도 같은 계열 *)
    "styletts 2": "styletts2", "kokoro": "styletts2", "kitten-tts": "styletts2",
    # F5-TTS / E2-TTS (같은 코드에서 나온 흐름 정합 모델. IndicF5 는 F5-TTS 미세조정)
    "f5-tts": "f5_tts", "indicf5": "f5_tts", "e2-tts": "f5_tts",
    # Llama + SNAC 코덱 (Orpheus 방식. Veena, Maya1 *)
    "orpheus-tts-0.1-finetune": "orpheus_snac", "veena": "orpheus_snac", "maya1 tts": "orpheus_snac",
    # OuteTTS (YarnGPT 는 OuteTTS 방식을 따른 모델 *)
    "outetts": "outetts", "yarngpt": "outetts",
    # Fish Speech (OpenAudio S1 은 Fish Audio 의 후속 모델)
    "fishtts": "fish_speech", "openaudio-s1-mini": "fish_speech",
    # NeuTTS (VieNeu-TTS 는 NeuTTS-Air 미세조정 *)
    "neutts-air": "neutts", "vieneu-tts": "neutts",
    "llasa": "llasa", "llasa-1b-multilingual": "llasa",
    "voxcpm": "voxcpm", "voxcpm-1.5": "voxcpm",
    "nari dia2": "dia", "nari dia-1.6b": "dia",
    "sesame_csm": "sesame_csm", "sesame csm-1b": "sesame_csm",
    "overflow": "neural_hmm", "neural_hmm": "neural_hmm",  # OverFlow 는 Neural HMM 에 흐름을 더한 것
    "parler_tts_mini_v1": "parler_tts", "parler_tts_mini_v0.1": "parler_tts", "parler_tts_large_v1": "parler_tts",
    # SpeechFake, KoAAD 에만 있는 것
    "cosyvoice": "cosyvoice", "seedvc": "seedvc",
    "google_cloud_tts": "google_cloud_tts", "naver_news": "naver_news",
}


def family(arch: str) -> str:
    """합성기 이름 → 계열 이름."""
    a = str(arch).strip().lower()
    if a in FAMILY:
        return FAMILY[a]
    if a.startswith("facebook/mms-tts"):
        return "vits"
    return re.sub(r"[^a-z0-9]+", "_", a).strip("_")


def _norm(s: pd.Series) -> pd.Series:
    return s.str.replace(BS, "/", regex=False)


def _stem(s: pd.Series) -> pd.Series:
    return _norm(s).str.split("/").str[-1].str.replace(r"\.[A-Za-z0-9]+$", "", regex=True)


def load_mlaad_meta() -> pd.DataFrame:
    """MLAAD 의 (언어, 모델 폴더)별 meta.csv 를 모두 읽는다. 구분자는 '|' 이고 마지막 열(대본)에 '|' 가 있을 수 있다."""
    rows = []
    for f in sorted((ROOT / "data" / "mlaad" / "fake").glob("*/*/meta.csv")):
        lang, mdir = f.parts[-3], f.parts[-2]
        with open(f, encoding="utf-8", errors="replace") as fh:
            fh.readline()
            for line in fh:
                p = line.rstrip("\n").split("|", 8)
                if len(p) >= 8:
                    rows.append((lang, mdir, Path(p[0]).stem, p[1], p[7]))
    m = pd.DataFrame(rows, columns=["language", "tts_type", "stem", "original_file", "arch"])
    parts = m.original_file.str.split("/")
    by_book = parts.str[1] == "by_book"  # fr_FR 은 by_book 단계가 없다: fr_FR/{female|male|mix}/{화자 또는 책}/...
    name = parts.str[3].where(by_book, parts.str[2])
    m["spk"] = "mailabs_" + parts.str[0].str.split("_").str[0] + "_" + name
    return m.drop(columns="original_file")


def load_pool(refresh: bool = False) -> pd.DataFrame:
    """처리된 파일 전체에 화자·합성기·원본 규격을 붙인 표. experiments/paper_cache/pool_v3.parquet 에 저장해 둔다."""
    cache = CACHE / "pool_v3.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    df = pd.read_csv(ROOT / "metadata" / "processed_metadata.csv", low_memory=False)
    df = df[df.quality_ok.astype(str) == "True"].drop(columns=["quality_ok", "quality_reason", "original_sr"])
    df["file_path"] = _norm(df.file_path)
    df["stem"] = _stem(df.file_path)
    assert not df.duplicated(["dataset", "speaker_id", "stem"]).any()

    # 원본 파일과 그 헤더: (dataset, speaker_id, 파일 이름)으로 1:1 대응한다
    raw = pd.read_csv(ROOT / "metadata" / "raw_metadata.csv", usecols=["file_path", "dataset", "speaker_id"])
    raw = raw.rename(columns={"file_path": "raw_path"})
    raw["stem"] = _stem(raw.raw_path)
    assert not raw.duplicated(["dataset", "speaker_id", "stem"]).any()
    hdr = pd.read_parquet(CACHE / "raw_headers.parquet", columns=["file_path", "sr", "format"])
    raw = raw.merge(hdr.rename(columns={"file_path": "raw_path", "sr": "native_sr", "format": "native_fmt"}),
                    on="raw_path", how="left")
    df = df.merge(raw, on=["dataset", "speaker_id", "stem"], how="left", validate="1:1")
    assert df.raw_path.notna().all(), "원본 경로를 찾지 못한 처리 파일이 있다"
    df["raw_path"] = _norm(df.raw_path)
    assert df.native_sr.notna().all(), "원본 헤더가 없는 파일이 있다(e1_headers.py 를 먼저 실행)"
    df["native_sr"] = df.native_sr.astype(int)

    df["pair"] = df.dataset.map({"mailabs": "M", "mlaad": "M", "koaad": "K",
                                 "speechfake-md": "S", "speechfake-real": "S"})
    df["source"] = df.dataset.map({"mailabs": "mailabs", "mlaad": "mlaad", "speechfake-md": "sfmd",
                                   "speechfake-real": "cv"})
    k = df.dataset == "koaad"
    df.loc[k, "source"] = df.loc[k, "label"].map({"real": "aihub", "fake": "koaad"})
    for c in ("spk", "spk_cat", "arch", "system", "grp"):
        df[c] = ""

    # AI Hub: 폴더 이름 끝의 세 자리 숫자가 낭독자 번호(라벨 파일의 reciter.id)다
    a = df.source == "aihub"
    rid = df.loc[a, "speaker_id"].str.extract(r"^koaad_aihub_(?:TS|VS)_.+_(\d{3})$")[0]
    assert rid.notna().all()
    df.loc[a, "spk"] = "aihub_" + rid

    # M-AILABS: 폴더 이름이 화자. 분류(female/male/mix)는 원본 경로에서 읽는다
    m = df.source == "mailabs"
    df.loc[m, "spk"] = df.loc[m, "speaker_id"]
    df.loc[m, "spk_cat"] = df.loc[m, "raw_path"].str.extract(r"/(female|male|mix)/")[0]
    assert (df.loc[m, "spk_cat"] != "").all() and df.loc[m, "spk_cat"].notna().all()
    cat = df[m].groupby("spk").spk_cat.first()

    # CommonVoice: 공식 분할 폴더
    c = df.source == "cv"
    df.loc[c, "spk"] = df.loc[c, "speaker_id"]
    df.loc[c, "grp"] = df.loc[c, "raw_path"].str.extract(r"/CommonVoice/ko/([^/]+)/")[0]
    assert df.loc[c, "grp"].notna().all()

    # MLAAD: meta.csv 의 구조와 원본 화자
    meta = load_mlaad_meta()
    assert not meta.duplicated(["language", "tts_type", "stem"]).any()
    f = df.source == "mlaad"
    mm = df.loc[f, ["language", "tts_type", "stem"]].merge(meta, on=["language", "tts_type", "stem"], how="left")
    assert mm.arch.notna().all(), "meta.csv 에 없는 MLAAD 파일이 있다"
    df.loc[f, "arch"] = mm.arch.values
    df.loc[f, "spk"] = mm.spk.values
    df.loc[f, "spk_cat"] = mm.spk.map(cat).values
    assert df.loc[f, "spk_cat"].notna().all(), "MLAAD 원본 화자가 M-AILABS 에 없다"

    # SpeechFake 가짜, KoAAD 가짜
    s = df.source == "sfmd"
    df.loc[s, "arch"] = df.loc[s, "tts_type"]
    vc = s & (df.tts_type == "SeedVC")  # CommonVoice 음성을 변환한 것. 이름 끝이 원본 CommonVoice 파일
    df.loc[vc, "grp"] = df.loc[vc, "stem"].str.extract(r"(common_voice_ko_\d+)$")[0]
    assert df.loc[vc, "grp"].notna().all()
    kf = df.source == "koaad"
    df.loc[kf, "arch"] = df.loc[kf, "tts_type"]
    g = kf & (df.tts_type == "google_cloud_tts")  # 'GoogleTTS12 034' → GoogleTTS12
    df.loc[g, "grp"] = df.loc[g, "stem"].str.extract(r"^(.*?)\s*\d+$")[0]
    n = kf & (df.tts_type == "naver_news")        # 'ttsChunkPlay (3)_part2' → 기사 하나
    df.loc[n, "grp"] = df.loc[n, "stem"].str.replace(r"_part\d+$", "", regex=True)
    assert df.loc[g | n, "grp"].notna().all()

    fake = df.label == "fake"
    df.loc[fake, "system"] = df.loc[fake, "arch"].map(family)
    assert (df.loc[fake, "system"] != "").all() and (df.loc[~fake, "spk"] != "").all()

    df = df.drop(columns=["stem"]).reset_index(drop=True)
    df.to_parquet(cache)
    return df


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    p = load_pool(refresh=True)
    print(p.groupby(["pair", "source", "label"]).agg(
        files=("file_path", "size"), speakers=("spk", "nunique"), systems=("system", "nunique"),
        hours=("duration_sec", lambda s: round(s.sum() / 3600, 1))).to_string())
    print()
    print(p.groupby(["source", "native_sr", "native_fmt"]).size().to_string())
