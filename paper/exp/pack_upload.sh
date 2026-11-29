#!/usr/bin/env bash
# 임대 서버에 보낼 묶음을 만들고(선택) 구글 드라이브에 올린다. 로컬(Git Bash)에서 저장소 루트를 현재 폴더로 두고 돌린다.
#
#   python paper/exp/upload_list.py                      # 먼저: 올릴 파일 목록(experiments/paper_cache/upload_files_e5_*.txt)
#   bash paper/exp/pack_upload.sh /d/pack                # 묶기만
#   RCLONE_CONFIG=D:/pack_tools/rclone.conf bash paper/exp/pack_upload.sh /d/pack upload    # 묶고 올리기
#
# 만드는 것 ({폴더}/ 아래). 이미 있는 묶음은 건너뛴다. 묶음마다 안에 든 파일 수를 목록과 견준다.
#   audio_{mailabs,mlaad,koaad,speechfake-md,speechfake-real}.tar.zst   분할에 든 처리본 음성 (processed/...)
#   manifests_v3.tar.zst                                               분할 (manifests/v3/...)
#   ext_itw.tar.zst, ext_asv19.tar.zst, manifests_e8.tar.zst            외부 평가셋(E8). manifests/e8 이 있을 때만
#   SHA256SUMS
#
# 환경 변수: ZSTD(zstd 실행 파일, 기본 zstd), REMOTE(기본 gdrive:DeepFake-Voice-E5), RCLONE(기본 rclone)
# 드라이브 접근 설정은 paper/exp/drive_auth.py 로 만든다.
set -u
set -o pipefail
OUT=${1:?묶음을 둘 폴더를 준다 (예: /d/pack)}
ACTION=${2:-}
ZSTD=${ZSTD:-zstd}
RCLONE=${RCLONE:-rclone}
REMOTE=${REMOTE:-gdrive:DeepFake-Voice-E5}
LISTS=experiments/paper_cache
mkdir -p "$OUT"
L="$OUT/pack.log"
echo "start $(date '+%F %T')" >> "$L"

pack_list() {  # pack_list <묶음 이름> <목록 파일>
  local out="$OUT/$1" list="$2" n got
  n=$(wc -l < "$list")
  if [ -f "$out" ]; then echo "skip $1 (있음)" | tee -a "$L"; return 0; fi
  if tar -cf - -T "$list" 2> "$OUT/tar_err_$1.log" | "$ZSTD" -3 -T0 -q -f -o "$out.part"; then
    got=$("$ZSTD" -dc "$out.part" | tar -t | wc -l)
    if [ "$got" -eq "$n" ]; then
      mv "$out.part" "$out"
      echo "done $1 files=$n bytes=$(stat -c %s "$out") $(date '+%T')" | tee -a "$L"
    else
      echo "FAIL $1: 목록 $n 개, 묶음 $got 개" | tee -a "$L"; return 1
    fi
  else
    echo "FAIL $1: tar 또는 zstd 오류" | tee -a "$L"; return 1
  fi
}

for d in speechfake-real speechfake-md koaad mlaad mailabs; do
  pack_list "audio_$d.tar.zst" "$LISTS/upload_files_e5_$d.txt" || exit 1
done
find manifests/v3 -type f | sort > "$OUT/list_manifests_v3.txt"
pack_list "manifests_v3.tar.zst" "$OUT/list_manifests_v3.txt" || exit 1

if [ -f manifests/e8/ITW.csv ] && [ -f manifests/e8/ASV19.csv ]; then
  python - "$OUT" <<'PYEOF' || exit 1
import sys
from pathlib import Path
import pandas as pd
out = Path(sys.argv[1])
for s in ("ITW", "ASV19"):
    p = pd.read_csv(f"manifests/e8/{s}.csv", usecols=["file_path"]).file_path.str.replace("\\", "/", regex=False)
    miss = [x for x in p if not Path(x).exists()]
    if miss:
        sys.exit(f"{s}: 없는 파일 {len(miss)}개 (예: {miss[0]})")
    (out / f"list_ext_{s.lower()}.txt").write_text("\n".join(p) + "\n", encoding="utf-8", newline="\n")
PYEOF
  pack_list "ext_itw.tar.zst" "$OUT/list_ext_itw.txt" || exit 1
  pack_list "ext_asv19.tar.zst" "$OUT/list_ext_asv19.txt" || exit 1
  printf '%s\n' manifests/e8/ITW.csv manifests/e8/ASV19.csv > "$OUT/list_manifests_e8.txt"
  pack_list "manifests_e8.tar.zst" "$OUT/list_manifests_e8.txt" || exit 1
fi

( cd "$OUT" && sha256sum ./*.tar.zst | sed 's| \*\./| *|; s|  \./|  |' > SHA256SUMS ) && echo "sha256 done $(date '+%T')" | tee -a "$L"

if [ "$ACTION" = "upload" ]; then
  "$RCLONE" copy "$OUT" "$REMOTE/data" --include "*.tar.zst" --include "SHA256SUMS" --transfers 3 --drive-chunk-size 128M \
    --stats 30s --stats-one-line --log-level INFO --log-file "$OUT/upload.log" && echo "upload done $(date '+%T')" | tee -a "$L"
fi
