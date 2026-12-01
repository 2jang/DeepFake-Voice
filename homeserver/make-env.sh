#!/usr/bin/env bash
# 홈서버에서 실행해 .env.homeserver 와 체크포인트 폴더를 준비한다.
# .env.homeserver 가 이미 있으면 그대로 둔다. 값은 화면에 출력하지 않는다.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

f=.env.homeserver
if [ -f "$f" ]; then
  echo "$f 이(가) 이미 있어 그대로 둡니다."
else
  umask 077
  {
    echo "# 홈서버 전용 설정. 저장소에 올리지 않는다."
    echo "# 이 서버는 비밀값과 DB 를 쓰지 않아 넣을 항목이 없다."
  } > "$f"
  echo "$f 을(를) 만들었습니다. 항목: 없음"
fi

# 체크포인트 폴더. 미리 만들어 두지 않으면 Docker 가 root 소유로 만들어 파일을 넣을 수 없게 된다.
ckpt_dir=experiments/checkpoints
(umask 022; mkdir -p "$ckpt_dir")

# 웹앱이 쓰는 체크포인트(webapp/inference.py 의 MODEL_SPECS)가 다 있는지 본다.
# 없는 모델은 화면에 나오지 않을 뿐 서버는 실행되므로, 알려 주기만 한다.
missing=()
while IFS= read -r name; do
  [ -f "$ckpt_dir/$name" ] || missing+=("$name")
done < <(grep -oE 'ckpt="[^"]+"' webapp/inference.py | cut -d'"' -f2)

if [ "${#missing[@]}" -eq 0 ]; then
  echo "체크포인트: 모두 있습니다."
else
  echo "체크포인트 ${#missing[@]}개가 없습니다. 개발 PC 의 experiments/checkpoints/ 에서 $PWD/$ckpt_dir/ 로 복사하세요:"
  printf '  %s\n' "${missing[@]}"
fi
