"""구글 드라이브 접근 승인을 받아 rclone 설정 파일을 만든다(임대 서버와 묶음을 주고받을 때 쓴다).

- 접근 범위는 drive.file 이다. 이 앱(rclone 에 넣은 클라이언트)이 올린 파일만 읽고 쓸 수 있고,
  드라이브의 다른 파일은 보이지 않는다.
- 브라우저로 되돌아오는 포트가 필요 없는 '기기 코드' 방식이다. 화면에 나온 주소에서 코드를 넣고 허용하면 끝난다.
  (rclone 의 기본 방식은 127.0.0.1:53682 를 여는데, Windows 가 이 포트를 예약해 두면 열리지 않는다.)
- 클라이언트는 구글 클라우드 콘솔에서 'TV 및 입력 제한 기기' 유형으로 만든 것을 쓴다(내려받은 JSON).
- 앱이 '테스트 중'이면 승인은 7일 동안만 유효하다. 지나면 이 스크립트를 다시 돌린다.
- 클라이언트 JSON 과 만들어진 rclone 설정 파일에는 비밀값이 들어 있다. 저장소에 넣지 않는다.

실행
  python paper/exp/drive_auth.py --client D:/pack_tools/secrets/gclient.json --out D:/pack_tools/rclone.conf
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCOPE = "https://www.googleapis.com/auth/drive.file"
DEVICE_URL = "https://oauth2.googleapis.com/device/code"
TOKEN_URL = "https://oauth2.googleapis.com/token"


def post(url: str, data: dict) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", required=True, help="구글 클라우드 콘솔에서 내려받은 OAuth 클라이언트 JSON")
    ap.add_argument("--out", required=True, help="만들 rclone 설정 파일")
    ap.add_argument("--remote", default="gdrive", help="rclone 에서 쓸 이름")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    raw = json.loads(Path(args.client).read_text(encoding="utf-8"))
    c = raw.get("installed") or raw.get("web") or raw
    cid, secret = c["client_id"], c["client_secret"]

    status, d = post(DEVICE_URL, {"client_id": cid, "scope": SCOPE})
    if status != 200:
        print(f"기기 코드를 받지 못했다: {status} {d.get('error')} {d.get('error_description', '')}")
        return 1
    print(f"주소: {d['verification_url']}", flush=True)
    print(f"코드: {d['user_code']}", flush=True)
    print(f"(유효 {d['expires_in'] // 60}분. 위 주소에서 코드를 넣고 허용을 누른다)", flush=True)

    deadline = time.time() + d["expires_in"]
    wait = d.get("interval", 5)
    while time.time() < deadline:
        time.sleep(wait)
        status, t = post(TOKEN_URL, {"client_id": cid, "client_secret": secret, "device_code": d["device_code"],
                                     "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
        if status == 200:
            break
        err = t.get("error")
        if err == "authorization_pending":
            continue
        if err == "slow_down":
            wait += 5
            continue
        print(f"승인 실패: {err} {t.get('error_description', '')}")
        return 1
    else:
        print("시간 안에 승인되지 않았다")
        return 1

    if "refresh_token" not in t:
        print("refresh_token 이 오지 않았다")
        return 1
    expiry = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=int(t["expires_in"]) - 60)).isoformat()
    token = {"access_token": t["access_token"], "token_type": "Bearer", "refresh_token": t["refresh_token"], "expiry": expiry}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"[{args.remote}]\ntype = drive\nclient_id = {cid}\nclient_secret = {secret}\nscope = drive.file\n"
                   f"token = {json.dumps(token, separators=(',', ':'))}\n", encoding="utf-8", newline="\n")
    print(f"승인됨. 범위: {t.get('scope')}. 설정 파일: {out} (비밀값이 들어 있다. 공유하거나 저장소에 넣지 않는다)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
