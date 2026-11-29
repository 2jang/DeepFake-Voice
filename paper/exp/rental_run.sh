#!/usr/bin/env bash
# 임대 GPU 서버에서 E5 묶음을 명령 하나로 돌린다.
#
#   export RCLONE_CONF_B64='...'      # 구글 드라이브 접근용 rclone 설정(base64). 비밀값이다
#   curl -fsSL https://raw.githubusercontent.com/2jang/DeepFake-Voice/refs/heads/paper/week4-epochs-e8/paper/exp/rental_run.sh | bash
#
# 하는 일 (끊겼으면 같은 명령을 다시 실행한다. 끝난 단계와 끝난 실험은 건너뛴다)
#   1. 저장소를 받고(REPO_URL, REPO_REF) 그 안의 이 스크립트를 백그라운드로 다시 띄운다. SSH 가 끊겨도 계속 돈다.
#   2. 설치: zstd, gcc, rclone, 파이썬 패키지(requirements_rental.txt). GPU 와 단위 테스트를 확인한다.
#   3. 데이터: 드라이브의 REMOTE/data 에서 묶음(*.tar.zst)을 받아 체크섬을 확인하고 저장소 루트에 푼다.
#   4. 묶음(BUNDLES)을 차례로 돌린다.
#        speed          모델마다 1에포크(MKS, 증강(모든 표본)). 속도를 재고, 안 도는 모델을 뒤에서 뺀다
#        {모델}_s{시드}   그 모델·시드의 조합 4 × 조건 4 = 16회: 학습 → 표준 점검 → 에포크별 채점 → (외부 평가)
#   5. 결과: 묶음 하나가 끝날 때마다 중간 압축 파일을, 다 끝나면 최종 압축 파일 하나를 REMOTE/outputs 에 올린다.
#
# 환경 변수 (모두 선택)
#   REMOTE            rclone 경로. 기본 gdrive:DeepFake-Voice-E5 (로컬 폴더를 줘도 된다)
#   RCLONE_CONF_B64   rclone 설정 파일의 base64. 없으면 ~/.config/rclone/rclone.conf 를 쓴다
#   BUNDLES           기본 "speed lcnn_s0 lcnn_s1 lcnn_s2 specrnet_s0 specrnet_s1 specrnet_s2 rawnet2_s0 rawnet2_s1 rawnet2_s2 aasist_s0"
#   PAD               짧은 클립을 채우는 방식. 기본 repeat (zero 도 된다)
#   EPOCHS            기본 10
#   COMPILE           torch.compile. 기본 1 (속도 재기에서 실패하면 0 으로 내린다)
#   NUM_WORKERS       데이터 로더 워커 수. 기본은 CPU 코어 수 − 2 (2~32)
#   BUDGET_HOURS      이 시간이 지나면 새 묶음을 시작하지 않는다. 기본 0 (제한 없음)
#   SCORE_ALT         다른 채움 방식으로도 에포크별 채점: last5(기본) | all | off
#   SCORE_EXT         외부 평가셋(ITW, ASV19) 에포크별 채점: last5(기본) | off. 데이터가 없으면 건너뛴다
#   KEEP_EPOCH_CKPT   1 이면 에포크별 가중치를 지우지 않는다. 기본 0 (채점이 끝난 묶음의 것은 지운다)
#   KEEP_RCLONE_CONF        1 이면 끝난 뒤에도 서버의 rclone 설정을 남긴다. 기본 0
#   AUTO_STOP_CMD     다 끝난 뒤 실행할 명령(예: 인스턴스를 멈추는 명령)
#   WORKDIR, REPO_URL, REPO_REF, PYTHON, RENTAL_FG=1(백그라운드로 띄우지 않음)
set -u
set -o pipefail

REPO_URL=${REPO_URL:-https://github.com/2jang/DeepFake-Voice.git}
REPO_REF=${REPO_REF:-paper/week4-epochs-e8}
REMOTE=${REMOTE:-gdrive:DeepFake-Voice-E5}
BUNDLES=${BUNDLES:-speed lcnn_s0 lcnn_s1 lcnn_s2 specrnet_s0 specrnet_s1 specrnet_s2 rawnet2_s0 rawnet2_s1 rawnet2_s2 aasist_s0}
PAD=${PAD:-repeat}
EPOCHS=${EPOCHS:-10}
COMPILE=${COMPILE:-1}
BUDGET_HOURS=${BUDGET_HOURS:-0}
SCORE_ALT=${SCORE_ALT:-last5}
SCORE_EXT=${SCORE_EXT:-last5}
KEEP_EPOCH_CKPT=${KEEP_EPOCH_CKPT:-0}
KEEP_RCLONE_CONF=${KEEP_RCLONE_CONF:-0}
PY=${PYTHON:-python3}
RCLONE_VERSION=v1.76.0
RCLONE_SHA256=b00f00b3266c3764413afe599d3ec316f6f43b3e0ea8a0bc1d186d2133e46df7  # rclone-v1.76.0-linux-amd64.zip
SPEED_MODELS=${SPEED_MODELS:-lcnn specrnet rawnet2 aasist}

ts() { date '+%m-%d %H:%M:%S'; }
say() { echo "[$(ts)] $*"; }
note() { say "$*"; [ -n "${STATE:-}" ] && echo "$(ts) $*" >> "$LOGDIR/status.log"; return 0; }
die() { note "중단: $*"; exit 1; }

# ── 1. 저장소 받기, 백그라운드로 다시 띄우기 ─────────────────────────────
bootstrap() {
  local self="${BASH_SOURCE[0]:-}"
  command -v git >/dev/null 2>&1 && git config --global --add safe.directory '*' 2>/dev/null
  if [ -f "$self" ] && git -C "$(dirname "$self")" rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT=$(git -C "$(dirname "$self")" rev-parse --show-toplevel)
    SELF="$ROOT/paper/exp/rental_run.sh"
    return 0
  fi
  # curl | bash 로 들어왔거나 저장소 밖에서 실행됐다: 저장소를 받고 그 안의 스크립트를 실행한다
  if ! command -v git >/dev/null 2>&1; then
    say "git 설치"
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git >/dev/null || { echo "git 을 설치하지 못했다"; exit 1; }
  fi
  git config --global --add safe.directory '*' 2>/dev/null
  local work=${WORKDIR:-}
  if [ -z "$work" ]; then
    if [ -d /workspace ]; then work=/workspace/DeepFake-Voice; else work="$HOME/DeepFake-Voice"; fi
  fi
  if [ -d "$work/.git" ]; then
    say "저장소가 이미 있다: $work"
    git -C "$work" fetch -q origin "$REPO_REF" 2>/dev/null && git -C "$work" merge -q --ff-only FETCH_HEAD 2>/dev/null || say "저장소를 새로 맞추지 못했다. 있는 것을 그대로 쓴다"
  else
    say "저장소 받기: $REPO_URL ($REPO_REF) → $work"
    git clone -q --branch "$REPO_REF" "$REPO_URL" "$work" || { echo "저장소를 받지 못했다"; exit 1; }
  fi
  exec bash "$work/paper/exp/rental_run.sh" "$@"
}

daemonize() {
  LOGDIR="$ROOT/rental_logs"; STATE="$ROOT/rental_state"
  mkdir -p "$LOGDIR" "$STATE"
  if [ -n "${RENTAL_FG:-}" ] || [ -n "${RENTAL_CHILD:-}" ]; then
    echo $$ > "$STATE/pid"   # 실제로 일하는 프로세스가 자기 번호를 적는다
    return 0
  fi
  if [ -f "$STATE/pid" ] && kill -0 "$(cat "$STATE/pid")" 2>/dev/null; then
    say "이미 돌고 있다(PID $(cat "$STATE/pid")). 기록을 보여 준다. Ctrl-C 로 나가도 작업은 계속된다"
  else
    rm -f "$STATE/pid"
    RENTAL_CHILD=1 nohup setsid bash "$SELF" "$@" >> "$LOGDIR/run.log" 2>&1 < /dev/null &
    local i
    for i in 1 2 3 4 5 6 7 8 9 10; do [ -f "$STATE/pid" ] && break; sleep 1; done
    [ -f "$STATE/pid" ] || { say "백그라운드 작업이 뜨지 않았다. 기록: $LOGDIR/run.log"; tail -n 20 "$LOGDIR/run.log"; exit 1; }
    say "백그라운드로 시작했다(PID $(cat "$STATE/pid")). 기록: $LOGDIR/run.log. Ctrl-C 로 나가도 작업은 계속된다"
  fi
  tail --pid="$(cat "$STATE/pid")" -n 50 -f "$LOGDIR/run.log"
  exit 0
}

# ── 2. 설치와 확인 ──────────────────────────────────────────────────────
apt_get() {
  command -v apt-get >/dev/null 2>&1 || return 1
  [ -f "$STATE/apt_updated" ] || { apt-get update -qq && touch "$STATE/apt_updated"; }
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$@" >/dev/null
}

is_remote() { case "$REMOTE" in /*|./*|../*) return 1 ;; *:*) return 0 ;; *) return 1 ;; esac; }

setup() {
  note "설치와 확인"
  local need=()
  command -v zstd >/dev/null 2>&1 || need+=(zstd)
  command -v curl >/dev/null 2>&1 || need+=(curl)
  command -v unzip >/dev/null 2>&1 || need+=(unzip)
  command -v gcc >/dev/null 2>&1 || need+=(build-essential)   # torch.compile 이 C 컴파일러를 쓴다
  if [ ${#need[@]} -gt 0 ]; then
    say "apt 설치: ${need[*]}"
    apt_get "${need[@]}" || die "apt 설치 실패: ${need[*]}"
  fi
  if ! command -v rclone >/dev/null 2>&1; then
    say "rclone $RCLONE_VERSION 설치"
    local tmp; tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/rclone.zip" "https://downloads.rclone.org/$RCLONE_VERSION/rclone-$RCLONE_VERSION-linux-amd64.zip" || die "rclone 을 받지 못했다"
    echo "$RCLONE_SHA256  $tmp/rclone.zip" | sha256sum -c --status || die "rclone 체크섬이 다르다"
    unzip -q -j "$tmp/rclone.zip" "*/rclone" -d "$tmp" && install -m 755 "$tmp/rclone" /usr/local/bin/rclone || die "rclone 설치 실패"
    rm -rf "$tmp"
  fi
  if [ -n "${RCLONE_CONF_B64:-}" ]; then
    mkdir -p "$HOME/.config/rclone"
    ( umask 077; printf '%s' "$RCLONE_CONF_B64" | base64 -d > "$HOME/.config/rclone/rclone.conf" ) || die "RCLONE_CONF_B64 를 풀지 못했다"
  fi
  if is_remote; then
    rclone lsf "$REMOTE/data/" --max-depth 1 >/dev/null 2>&1 || die "드라이브에 접근하지 못했다($REMOTE/data). RCLONE_CONF_B64 를 확인한다(승인은 7일 동안 유효하다)"
  else
    [ -d "$REMOTE/data" ] || die "$REMOTE/data 폴더가 없다"
  fi

  "$PY" - <<'PYEOF' || die "파이썬 3.11 이상과 CUDA 가 되는 torch 2.5 이상이 필요하다(PyTorch 이미지를 쓴다)"
import sys
assert sys.version_info >= (3, 11), f"python {sys.version.split()[0]}"
import torch
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert v >= (2, 5), f"torch {torch.__version__}"
assert torch.cuda.is_available(), "CUDA 를 쓸 수 없다"
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")
PYEOF
  if [ ! -f "$STATE/pip_done" ]; then
    say "파이썬 패키지 설치"
    "$PY" -m pip install -q --root-user-action=ignore -r "$ROOT/paper/exp/requirements_rental.txt" || die "pip 설치 실패"
    touch "$STATE/pip_done"
  fi
  local shm; shm=$(df -m /dev/shm 2>/dev/null | awk 'NR==2 {print $2}')
  say "CPU $(nproc)코어, 메모리 $(free -g | awk '/^Mem/ {print $2}') GB, /dev/shm ${shm:-?} MB, 디스크 여유 $(df -BG "$ROOT" | awk 'NR==2 {print $4}')"
  if [ -n "$shm" ] && [ "$shm" -lt 1000 ]; then
    die "/dev/shm 이 ${shm}MB 뿐이다. 데이터 로더 워커가 죽는다. 컨테이너의 shm 크기를 늘린다(docker --shm-size=8g)"
  fi
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
  if [ ! -f "$STATE/tests_ok" ]; then
    say "단위 테스트"
    ( cd "$ROOT/scripts/03_train" && "$PY" -m pytest -q test_audio_conditions.py test_metrics.py test_dataset_padding.py ) || die "단위 테스트 실패"
    touch "$STATE/tests_ok"
  fi
  local n; n=$(nproc)
  NW=${NUM_WORKERS:-$(( n - 2 ))}
  [ "$NW" -lt 2 ] && NW=2
  [ "$NW" -gt 32 ] && NW=32
  VARIANT=""
  [ "$EPOCHS" != "10" ] && VARIANT="_e${EPOCHS}"
  [ "$PAD" = "repeat" ] && VARIANT="${VARIANT}_rp"
  if [ "$PAD" = "repeat" ]; then ALT_PAD=zero; else ALT_PAD=repeat; fi
  [ -f "$STATE/compile" ] && COMPILE=$(cat "$STATE/compile")
  [ -f "$STATE/run_id" ] || echo "$(hostname | cut -c1-12)_$(date '+%Y%m%d-%H%M')" > "$STATE/run_id"
  RUN_ID=$(cat "$STATE/run_id")
  [ -f "$STATE/start_epoch" ] || date +%s > "$STATE/start_epoch"
  note "설정: 묶음 [$BUNDLES], 채움 $PAD, 에포크 $EPOCHS, 워커 $NW, compile $COMPILE, 실행 이름 $RUN_ID, 커밋 $(git -C "$ROOT" rev-parse --short HEAD)"
}

# ── 3. 데이터 ───────────────────────────────────────────────────────────
remote_get() {  # remote_get <원격 경로(REMOTE 기준)> <받을 폴더>
  if is_remote; then   # 진행 상황은 rental_logs/rclone.log 에 남는다
    rclone copy "$REMOTE/$1" "$2" --multi-thread-streams 8 --retries 5 --low-level-retries 20       --stats 60s --stats-one-line -v >> "$LOGDIR/rclone.log" 2>&1
  else
    cp "$REMOTE/$1" "$2/"
  fi
}

remote_sizes() {  # REMOTE/data 에 있는 파일의 "바이트 이름" 목록
  if is_remote; then
    rclone lsf --format "sp" --separator " " "$REMOTE/data/" 2>/dev/null
  else
    ( cd "$REMOTE/data" && stat -c '%s %n' -- * 2>/dev/null )
  fi
}

remote_put() {  # remote_put <파일> <원격 폴더(REMOTE 기준)>
  if is_remote; then
    rclone copy "$1" "$REMOTE/$2" --drive-chunk-size 128M --retries 5 --low-level-retries 20 --stats-one-line -q
  else
    mkdir -p "$REMOTE/$2" && cp "$1" "$REMOTE/$2/"
  fi
}

fetch_data() {
  local tmp="$ROOT/rental_tmp"
  mkdir -p "$tmp"
  remote_get "data/SHA256SUMS" "$tmp" >/dev/null || die "SHA256SUMS 를 받지 못했다"
  [ -f "$tmp/SHA256SUMS" ] || die "SHA256SUMS 가 없다"
  # 디스크: 아직 받지 않은 묶음을 풀 자리가 있는지 먼저 본다(풀면 약 1.4배이고, 받는 동안 가장 큰 묶음만큼 더 든다)
  local total=0 largest=0 size fname need free
  while read -r size fname; do
    case "$fname" in
      *.tar.zst) if [ ! -f "$STATE/data_$fname.done" ]; then total=$(( total + size )); [ "$size" -gt "$largest" ] && largest=$size; fi ;;
    esac
  done < <(remote_sizes)
  if [ "$total" -gt 0 ]; then
    need=$(( (total * 145 / 100 + largest) / 1048576 ))
    free=$(df -m "$ROOT" | awk 'NR==2 {print $4}')
    say "받을 묶음 $(( total / 1048576 )) MB. 풀 자리까지 약 $(( need / 1024 )) GB 가 필요하고 디스크 여유는 $(( free / 1024 )) GB 다"
    [ "$free" -ge "$need" ] || die "디스크가 모자란다(필요 약 $(( need / 1024 )) GB, 여유 $(( free / 1024 )) GB). 디스크가 더 큰 서버를 쓴다"
  fi
  local sum name
  while read -r sum name; do
    name=${name#\*}
    [ -n "$name" ] || continue
    if [ -f "$STATE/data_$name.done" ]; then continue; fi
    note "받기: $name"
    rm -f "$tmp/$name"
    remote_get "data/$name" "$tmp"
    [ -f "$tmp/$name" ] || die "$name 을 받지 못했다"
    echo "$sum  $tmp/$name" | sha256sum -c --status || die "$name 의 체크섬이 다르다. 다시 실행하면 다시 받는다"
    say "풀기: $name"
    zstd -dc "$tmp/$name" | tar -x -C "$ROOT" || die "$name 을 풀지 못했다"
    rm -f "$tmp/$name"
    touch "$STATE/data_$name.done"
  done < "$tmp/SHA256SUMS"
  [ -f "$ROOT/manifests/v3/T3_M.csv" ] || die "manifests/v3 가 없다(manifests_v3.tar.zst 가 올라가 있는지 확인한다)"
  "$PY" - "$ROOT" <<'PYEOF' || die "분할에 적힌 파일 가운데 없는 것이 있다"
import sys
from pathlib import Path
import pandas as pd
root = Path(sys.argv[1])
bad = 0
for f in ["T1_S.csv", "T2_K.csv", "T3_M.csv", "P_natural_sr.csv", "MKS/train.csv", "MKS/dev.csv", "MK/train.csv", "MS/train.csv",
          "KS/train.csv", "MK/dev.csv", "MS/dev.csv", "KS/dev.csv"]:
    p = pd.read_csv(root / "manifests" / "v3" / f, usecols=["file_path"]).file_path.str.replace("\\", "/", regex=False)
    miss = [x for x in p if not (root / x).exists()]
    bad += len(miss)
    print(f"  {f:20s} {len(p):7d}개, 없는 파일 {len(miss)}" + (f" (예: {miss[0]})" if miss else ""))
sys.exit(1 if bad else 0)
PYEOF
  note "데이터 준비 끝 (디스크 여유 $(df -BG "$ROOT" | awk 'NR==2 {print $4}'))"
}

# ── 4. 묶음 ─────────────────────────────────────────────────────────────
elapsed_hours() { echo $(( ( $(date +%s) - $(cat "$STATE/start_epoch") ) / 3600 )); }

compile_flag() { [ "$COMPILE" = "1" ] && echo "--compile"; return 0; }

results_of() {  # results_of <정규식>: 결과 JSON 이 있는 실험 이름
  ls "$ROOT/experiments/e5/results" 2>/dev/null | sed 's/\.json$//' | grep -E "$1" || true
}

run_speed() {
  local model name ok=0
  for model in $SPEED_MODELS; do
    name="${model}_MKS_aug_all_s0_e1$( [ "$PAD" = repeat ] && echo _rp )_speed"
    if [ ! -f "$ROOT/experiments/e5/results/$name.json" ]; then
      "$PY" paper/exp/make_configs.py --models "$model" --combos MKS --conds aug_all --seeds 0 --epochs 1 --tag speed \
        --pad "$PAD" $(compile_flag) --num-workers "$NW" >/dev/null
      "$PY" paper/exp/run_queue.py "$name" || true
      if [ ! -f "$ROOT/experiments/e5/results/$name.json" ] && [ "$COMPILE" = "1" ] && [ "$model" = "lcnn" ]; then
        note "torch.compile 을 켠 채로는 돌지 않는다. 끄고 다시 한다"
        COMPILE=0; echo 0 > "$STATE/compile"
        "$PY" paper/exp/make_configs.py --models "$model" --combos MKS --conds aug_all --seeds 0 --epochs 1 --tag speed \
          --pad "$PAD" --num-workers "$NW" >/dev/null
        "$PY" paper/exp/run_queue.py "$name" || true
      fi
    fi
    if [ -f "$ROOT/experiments/e5/results/$name.json" ]; then
      ok=$(( ok + 1 ))
    else
      note "속도 재기 실패: $model. 이 모델의 묶음은 건너뛴다(기록: experiments/e5/run_logs/$name.log)"
      echo "$model" >> "$STATE/skip_models"
    fi
  done
  "$PY" - "$ROOT" "$EPOCHS" <<'PYEOF' | tee -a "$LOGDIR/status.log"
import json, sys
from pathlib import Path
root, epochs = Path(sys.argv[1]), int(sys.argv[2])
print("속도 (MKS, 증강(모든 표본), 1에포크). 첫 에포크라 컴파일 시간이 들어 있어서 실제보다 느리게 나온다")
total = 0.0
per_seed = 4 * (3 * 200000 + 113988)   # 조건 4 × (MKS, MK, MS 20만 개 + KS 11.4만 개)
for p in sorted((root / "experiments" / "e5" / "results").glob("*_speed.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    rate = d["train_samples"] / d["epoch_seconds_mean"]
    hours16 = per_seed * epochs / rate / 3600
    total += hours16
    print(f"  {d['model']:9s} 초당 {rate:6.0f}개 ({d['train_samples']:,}개에 {d['epoch_seconds_mean'] / 60:.1f}분) → 시드 하나(16회) 학습 약 {hours16:5.1f}시간")
print(f"  잰 모델의 시드 하나씩: 학습만 약 {total:.1f}시간 (표준 점검과 에포크별 채점은 따로 든다)")
PYEOF
  [ "$ok" -gt 0 ] || die "속도 재기가 하나도 돌지 않았다"
}

score_epochs() {  # score_epochs <이름들> : 에포크별 채점. 실패하면 0 이 아닌 값을 돌려준다
  local names="$1" rc=0
  # shellcheck disable=SC2086
  "$PY" paper/exp/e5_epoch_curve.py --exp $names --no-summary --workers "$NW" || rc=1
  if [ "$SCORE_ALT" != "off" ]; then
    local last=""; [ "$SCORE_ALT" = "last5" ] && last="--last 5"
    # shellcheck disable=SC2086
    "$PY" paper/exp/e5_epoch_curve.py --exp $names --no-summary --workers "$NW" --pad "$ALT_PAD" $last || rc=1
  fi
  if [ "$SCORE_EXT" != "off" ] && [ -f "$ROOT/manifests/e8/ITW.csv" ] && [ -f "$ROOT/manifests/e8/ASV19.csv" ]; then
    # shellcheck disable=SC2086
    "$PY" paper/exp/e5_epoch_curve.py --exp $names --no-summary --workers "$NW" --sets ITW ASV19 --last 5 || rc=1
    # shellcheck disable=SC2086
    "$PY" paper/exp/e5_epoch_curve.py --exp $names --no-summary --workers "$NW" --sets ITW ASV19 --last 5 --pad "$ALT_PAD" || rc=1
  fi
  return $rc
}

run_bundle() {  # run_bundle <모델>_s<시드>
  local bundle="$1" model seed pattern regex names n
  model=${bundle%_s*}; seed=${bundle##*_s}
  pattern="${model}_*_s${seed}${VARIANT}"
  regex="^${model}_[A-Z]+_(raw|harm|aug|aug_all)_s${seed}${VARIANT}\$"
  if grep -qx "$model" "$STATE/skip_models" 2>/dev/null; then note "건너뜀: $bundle (속도 재기에서 실패한 모델)"; return 0; fi
  "$PY" paper/exp/make_configs.py --models "$model" --seeds "$seed" --epochs "$EPOCHS" --pad "$PAD" $(compile_flag) --num-workers "$NW" >/dev/null \
    || { note "설정을 만들지 못했다: $bundle"; return 1; }
  note "시작: $bundle (학습 16회 → 표준 점검)"
  "$PY" paper/exp/run_queue.py "$pattern" --eval --eval-workers "$NW" --out-tag "$bundle" || true
  names=$(results_of "$regex" | tr '\n' ' ')
  n=$(echo $names | wc -w)
  note "$bundle: 학습이 끝난 실험 $n / 16"
  [ "$n" -gt 0 ] || return 1
  note "$bundle: 에포크별 채점"
  if score_epochs "$names"; then
    if [ "$KEEP_EPOCH_CKPT" != "1" ]; then
      local name
      for name in $names; do rm -f "$ROOT/experiments/e5/checkpoints/${name}"_ep[0-9][0-9][0-9].pt "$ROOT/experiments/e5/checkpoints/${name}_resume.pt"; done
    fi
  else
    note "$bundle: 에포크별 채점에 실패한 것이 있다. 에포크별 가중치를 남겨 둔다"
    return 1
  fi
  [ "$n" -eq 16 ] || return 1
  return 0
}

# ── 5. 결과 묶기 ────────────────────────────────────────────────────────
package() {  # package partial|final
  local kind="$1" out list=() p
  mkdir -p "$ROOT/rental_out"
  if [ "$kind" = "final" ]; then out="$ROOT/rental_out/e5_outputs_${RUN_ID}.tar.zst"; else out="$ROOT/rental_out/e5_outputs_${RUN_ID}_partial.tar.zst"; fi
  for p in experiments/e5/results experiments/e5/logs experiments/e5/run_logs experiments/e5/scores experiments/e5/scores_epochs \
           experiments/e5/scores_epochs_pad_zero experiments/e5/scores_epochs_pad_repeat experiments/e5/results.csv paper/exp/configs rental_logs; do
    [ -e "$ROOT/$p" ] && list+=("$p")
  done
  while read -r p; do   # 표준 점검이 새로 쓴 표(저장소에 없는 파일)
    [ -n "$p" ] && list+=("$p")
  done < <(git -C "$ROOT" ls-files --others --exclude-standard paper/results 2>/dev/null)
  if [ "$kind" = "final" ]; then
    for p in "$ROOT"/experiments/e5/checkpoints/*_best.pt; do [ -e "$p" ] && list+=("${p#"$ROOT"/}"); done
  fi
  [ ${#list[@]} -gt 0 ] || { note "묶을 결과가 없다"; return 1; }
  ( cd "$ROOT" && tar -cf - "${list[@]}" | zstd -3 -T0 -q -f -o "$out" ) || { note "결과를 묶지 못했다"; return 1; }
  if remote_put "$out" "outputs"; then
    note "올림: outputs/$(basename "$out") ($(du -h "$out" | cut -f1))"
  else
    note "올리지 못했다. 파일은 서버에 있다: $out"
    return 1
  fi
}

on_exit() {
  local code=$?
  trap - EXIT
  if [ -n "${RUN_ID:-}" ] && [ ! -f "$STATE/finished" ]; then
    note "끝나기 전에 멈췄다(코드 $code). 지금까지의 결과를 올린다"
    package partial || true
  fi
  rm -f "$STATE/pid"
  exit "$code"
}

main() {
  bootstrap "$@"
  daemonize "$@"
  cd "$ROOT" || exit 1
  trap on_exit EXIT
  say "== rental_run.sh 시작: $ROOT =="
  setup
  fetch_data
  local bundle failed=""
  for bundle in $BUNDLES; do
    if [ -f "$STATE/bundle_$bundle.done" ]; then note "건너뜀: $bundle (끝남)"; continue; fi
    if [ "$BUDGET_HOURS" != "0" ] && [ "$(elapsed_hours)" -ge "$BUDGET_HOURS" ]; then
      note "시간 한도(${BUDGET_HOURS}시간)를 넘겼다. 남은 묶음을 시작하지 않는다: $bundle 부터"
      break
    fi
    if [ "$bundle" = "speed" ]; then
      run_speed && touch "$STATE/bundle_speed.done"
    elif run_bundle "$bundle"; then
      touch "$STATE/bundle_$bundle.done"
    else
      failed="$failed $bundle"
      note "끝나지 않은 묶음: $bundle (다시 실행하면 남은 실험부터 이어서 돈다)"
    fi
    package partial || true
  done
  package final || true
  touch "$STATE/finished"
  local msg="끝. 경과 $(elapsed_hours)시간.$( [ -n "$failed" ] && echo " 끝나지 않은 묶음:$failed" )"
  note "$msg"
  echo "$(ts) $msg" > "$ROOT/rental_out/DONE_${RUN_ID}.txt"
  cat "$LOGDIR/status.log" >> "$ROOT/rental_out/DONE_${RUN_ID}.txt"
  remote_put "$ROOT/rental_out/DONE_${RUN_ID}.txt" "outputs" || true
  if [ "$KEEP_RCLONE_CONF" != "1" ] && is_remote; then rm -f "$HOME/.config/rclone/rclone.conf"; fi
  say "결과: $REMOTE/outputs/e5_outputs_${RUN_ID}.tar.zst. 인스턴스는 직접 지워야 과금이 멈춘다"
  if [ -n "${AUTO_STOP_CMD:-}" ]; then say "AUTO_STOP_CMD 실행"; bash -c "$AUTO_STOP_CMD" || true; fi
}

main "$@"
