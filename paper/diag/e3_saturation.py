"""E3 점수의 포화 점검: 동점 때문에 EER 이 정해지지 않는 칸을 찾고, 그런 칸은 로짓 차로 다시 잰다.

E3(e3_sensitivity.py)은 점수를 float32 확률로 저장했다. 두 로짓의 차가 약 17 을 넘으면 확률이 정확히 1.0 이 되고,
그 바로 아래에서도 값이 듬성해진다. EER 지점이 이런 동점 묶음 안에 놓이면, 계산된 EER 은 묶음의 양 끝을
직선으로 이은 값이다. 묶음 안의 실제 순서는 저장된 점수로는 알 수 없다.

칸(평가셋 × 모델 × 조건)마다 EER 지점이 놓인 동점 묶음을 찾아, 묶음 안의 순서가 가장 유리할 때와 불리할 때의
EER 을 구한다. 묶음 앞까지의 (FPR, TPR) 을 (f0, t0), 묶음 뒤를 (f1, t1) 이라 하면
    eer_min = max(f0, 1 - t1)      진짜가 모두 가짜보다 앞설 때
    eer_max = min(1 - t0, f1)      가짜가 모두 진짜보다 앞설 때
이다. 폭(eer_max - eer_min)이 0 에 가까우면 포화의 영향이 없다.

--rescore 를 주면 폭이 --min-width(%p)를 넘는 칸을 같은 입력으로 다시 추론해 로짓 차로 EER 을 잰다(GPU).
섭동의 잡음은 클립 번호로 정해지므로 입력이 그대로 다시 만들어진다. 저장된 확률과 맞는지도 확인한다.
로짓 차에도 동점은 남는다(추론을 bf16 으로 하므로 로짓의 해상도가 낮다). 그 범위도 함께 적는다(logit_eer_min/max).

출력: paper/results/e3_saturation_check.csv
실행: python paper/diag/e3_saturation.py [--rescore] [--min-width 1.0]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from common import CACHE, RESULTS, bootstrap_ci, eer_fast


def tie_bounds(y: np.ndarray, s: np.ndarray) -> dict:
    """EER 지점이 놓인 동점 묶음과, 그 묶음 안의 순서에 따른 EER 의 범위."""
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    last = np.r_[ss[1:] != ss[:-1], True]  # 묶음의 마지막 자리
    tpr = np.cumsum(ys)[last] / ys.sum()
    fpr = np.cumsum(1 - ys)[last] / (len(ys) - ys.sum())
    i = int(np.argmax(1 - tpr <= fpr))  # FNR <= FPR 가 처음 되는 묶음
    t0, f0 = (tpr[i - 1], fpr[i - 1]) if i > 0 else (0.0, 0.0)
    return {"tie_value": float(ss[last][i]), "tie_real": 100 * float(tpr[i] - t0), "tie_fake": 100 * float(fpr[i] - f0),
            "eer_min": 100 * float(max(f0, 1 - tpr[i])), "eer_max": 100 * float(min(1 - t0, fpr[i]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true", help="폭이 큰 칸을 로짓 차로 다시 잰다(GPU)")
    ap.add_argument("--min-width", type=float, default=1.0, help="다시 잴 칸의 기준: 범위의 폭(%%p)")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)

    rows = []
    for tset in ("T1", "T2", "T3"):
        z = np.load(CACHE / f"e3_scores_{tset}.npz")
        y = z["y"].astype(int)
        for key in z.files:
            if "|" not in key:
                continue
            model, cond = key.split("|", 1)
            s = z[key]
            rows.append({"test": tset, "model": model, "cond": cond, "n": len(y), "eer": 100 * eer_fast(y, s),
                         "real_eq1": 100 * float((s[y == 1] == 1.0).mean()), "fake_eq1": 100 * float((s[y == 0] == 1.0).mean()),
                         **tie_bounds(y, s)})
    d = pd.DataFrame(rows)
    d["width"] = d.eer_max - d.eer_min
    for c in ("eer_logit", "eer_logit_lo", "eer_logit_hi", "logit_eer_min", "logit_eer_max", "max_abs_diff_unsaturated"):
        d[c] = np.nan

    print(f"칸 {len(d)}개. 점수가 정확히 1.0 인 비율의 중앙값: 진짜 {d.real_eq1.median():.1f}%, 가짜 {d.fake_eq1.median():.1f}%")
    for w in (0.1, 0.5, 1.0, 5.0):
        print(f"  동점 때문에 EER 의 범위가 {w}%p 넘게 열려 있는 칸: {int((d.width > w).sum())}개")
    hit = d[d.width > args.min_width]
    print(hit.round(2).to_string() if len(hit) else "  기준을 넘는 칸이 없다.")

    if args.rescore and len(hit):
        import torch

        import e3_sensitivity as e3

        @torch.inference_mode()
        def logits(m, x, bs):
            out = []
            for i in range(0, len(x), bs):
                b = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(e3.dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=e3.dev.type == "cuda"):
                    zz = m(b).float()
                out.append((zz[:, 1] - zz[:, 0]).double().cpu().numpy())
            return np.concatenate(out)

        for tset, part in hit.groupby("test"):
            df, x, x_rep, x_trim, y, _, _ = e3.load_set(tset)
            ctx = {"x_rep": x_rep, "x_trim": x_trim, "gid": np.arange(len(df))}
            store = np.load(CACHE / f"e3_scores_{tset}.npz")
            assert np.array_equal(store["y"], y), "평가 클립이 저장된 것과 다르다"
            y = y.astype(int)
            for model, cells in part.groupby("model"):
                m = e3.load_model(model)
                for idx, cell in cells.iterrows():
                    lg = logits(m, e3.CONDS[cell.cond](x, ctx), e3.ALL_MODELS[model][2])
                    old = store[f"{model}|{cell.cond}"]
                    unsat = old < 1.0
                    diff = float(np.abs(1.0 / (1.0 + np.exp(-lg[unsat])) - old[unsat]).max())
                    flips = int(((old >= 0.5) != (lg >= 0)).sum())
                    lo, hi = bootstrap_ci(y, lg, args.boot)
                    tb = tie_bounds(y, lg)  # 로짓 차로도 남는 동점(bf16 로짓의 해상도)
                    d.loc[idx, ["eer_logit", "eer_logit_lo", "eer_logit_hi", "logit_eer_min", "logit_eer_max",
                                "max_abs_diff_unsaturated"]] = [100 * eer_fast(y, lg), 100 * lo, 100 * hi,
                                                                tb["eer_min"], tb["eer_max"], diff]
                    print(f"[{tset} {model} {cell.cond}] 저장된 확률의 EER {cell.eer:.2f}% (범위 {cell.eer_min:.2f}~{cell.eer_max:.2f})"
                          f" → 로짓 차의 EER {100 * eer_fast(y, lg):.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"
                          f" (남은 범위 {tb['eer_min']:.2f}~{tb['eer_max']:.2f})"
                          f" | 저장된 확률과의 차 최대 {diff:.1e}, 판정이 다른 클립 {flips}개")
                del m
                torch.cuda.empty_cache()

    out = RESULTS / "e3_saturation_check.csv"
    d.round(4).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
