# 웹 데모(webapp/) 실행용 이미지. GPU 없이 CPU 로 추론한다.
#
# 체크포인트는 이미지에 넣지 않는다. 실행할 때 /app/experiments/checkpoints 에 붙인다
# (compose.homeserver.yml 참고).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# PyTorch 는 CPU 전용 휠로 설치한다. PyPI 의 기본 휠은 CUDA 라이브러리를 함께 받아
# 이미지가 몇 GB 더 커진다.
ARG TORCH_VERSION=2.11.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

# 웹 데모가 쓰는 패키지만 설치한다(학습·분석·다운로드용 패키지는 뺀다).
# libsndfile 은 soundfile 휠에, ffmpeg 는 av 휠에 들어 있어 apt 로 설치할 것이 없다.
COPY homeserver/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# 웹앱과, 웹앱이 불러오는 모델 정의(scripts/03_train/models)만 넣는다.
COPY scripts/03_train/models scripts/03_train/models
COPY webapp webapp

# 업로드한 파일을 디코딩하는 서버라 root 로 돌리지 않는다.
# librosa(numba)와 matplotlib 이 캐시를 쓸 수 있는 폴더를 정해 준다.
RUN useradd --create-home --uid 10001 app
USER app
ENV NUMBA_CACHE_DIR=/tmp/numba-cache \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 8000

# 프로세스는 하나만 띄운다. 여러 개로 늘리면 프로세스마다 모델을 따로 올린다(webapp/README.md).
CMD ["python", "webapp/app.py", "--host", "0.0.0.0", "--port", "8000"]
