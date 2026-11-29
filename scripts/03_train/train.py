#!/usr/bin/env python3
"""Phase 2: 학습 및 평가 스크립트.

사용법:
    python scripts/03_train/train.py --config scripts/03_train/configs/aasist_c1.yaml
    python scripts/03_train/train.py --all
    python scripts/03_train/train.py --all --resume

    # Phase 4 강건성 실험 전체
    python scripts/03_train/train.py --phase4
    python scripts/03_train/train.py --phase4 --resume   # 완료된 실험 건너뛰고 이어서

    # Phase 4 서브셋 (aug=증강, len=발화길이, ssl=SSL)
    python scripts/03_train/train.py --phase4 aug
    python scripts/03_train/train.py --phase4 aug ssl
    python scripts/03_train/train.py --phase4 len --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import AudioDataset
from metrics import class_rates, compute_all, compute_eer_threshold
from models import get_model
from sota import SOTA


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def load_checkpoint(model: nn.Module, ckpt_path) -> None:
    """state_dict를 로드하되 torch.compile의 '_orig_mod.' 접두사를 자동 제거.

    train.py는 torch.compile로 감싼 모델의 state_dict를 저장하므로 키에
    '_orig_mod.' 접두사가 붙는다. raw 모델(컴파일 전)에 로드할 때는 이를
    제거해야 한다. 접두사가 없는 체크포인트(CPU 학습분 등)에도 안전하다.
    """
    state = torch.load(ckpt_path, weights_only=True)
    consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
    model.load_state_dict(state)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int = 0,
) -> float:
    model.train()
    total_loss = 0.0
    use_amp = device.type == "cuda"
    pbar = tqdm(loader, desc=f"  Train ep{epoch}", leave=False, ncols=80)
    for wav, label in pbar:
        wav = wav.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(wav)
            loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * wav.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    return_scores: bool = False,
):
    """점수는 두 로짓의 차(진짜 − 가짜)다. P(real) = sigmoid(차) 이고, 문턱값 0.5 는 차 0 이다.

    softmax 확률을 점수로 쓰면 bf16 에서 1.0 으로 포화해 동점이 된다(E5 시험 학습에서 평가셋 점수의
    31~99% 가 정확히 1.0 이었다). 동점이 많으면 EER 이 50% 쪽으로 쏠린다. 그래서 차를 그대로 쓴다.
    지표는 순위와 문턱값 0 으로 계산하므로 뜻은 그대로다.
    """
    model.eval()
    all_labels, all_scores = [], []
    for wav, label in tqdm(loader, desc="  Eval", leave=False, ncols=80):
        wav = wav.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(wav)
        z = logits.float()
        all_scores.append((z[:, 1] - z[:, 0]).double().cpu().numpy())
        all_labels.append(label.numpy())

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    metrics = compute_all(labels, scores, threshold=0.0)
    if return_scores:
        return metrics, labels, scores
    return metrics


def git_commit() -> str:
    """결과 파일에 남길 커밋. 커밋하지 않은 변경이 있으면 '+dirty' 를 붙인다. git 이 없으면 빈 문자열."""
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=here, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, cwd=here, timeout=30).stdout.strip()
        return head + ("+dirty" if head and dirty else "")
    except Exception:
        return ""


def measure_inference_time(
    model: nn.Module, device: torch.device, num_samples: int = 64_000, runs: int = 110
) -> float:
    model.eval()
    dummy = torch.randn(1, num_samples, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for _ in range(10):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for _ in range(runs - 10):
            start = time.perf_counter()
            model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times))


def measure_flops(model: nn.Module, device: torch.device, num_samples: int = 64_000) -> int:
    dummy = torch.randn(1, num_samples, device=device)
    from torch.utils.flop_counter import FlopCounterMode
    flop_counter = FlopCounterMode(display=False)
    with flop_counter:
        model(dummy)
    return flop_counter.get_total_flops()


def measure_peak_memory(model: nn.Module, device: torch.device, num_samples: int = 64_000) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.reset_peak_memory_stats(device)
    dummy = torch.randn(1, num_samples, device=device)
    with torch.no_grad():
        model(dummy)
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


CONFIGS_DIR = Path(__file__).resolve().parent / "configs"

ALL_CONFIGS = sorted(CONFIGS_DIR.glob("*.yaml"))


def run_experiment(config_path: str, epochs_override: int | None, device_str: str, resume: bool = False,
                   no_compile: bool = False) -> int:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    set_seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"Device: {device}")

    max_epochs = epochs_override or cfg["training"]["epochs"]
    patience = cfg["training"]["early_stopping_patience"]
    num_samples = cfg["data"]["num_samples"]
    batch_size = cfg["training"]["batch_size"]
    lr = cfg["training"]["lr"]
    num_workers = cfg["data"].get("num_workers", 8)
    experiment_name = cfg["experiment"]

    # --- output dirs ---
    out_root = Path(cfg.get("output_root", "experiments"))
    ckpt_dir = out_root / "checkpoints"
    log_dir = out_root / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    tb_dir = out_root / "tb_logs" / experiment_name
    writer = SummaryWriter(log_dir=str(tb_dir))

    # --- data ---
    print(f"\n{'='*60}")
    print(f"  Experiment: {experiment_name}")
    print(f"  Model: {cfg['model']['name']}, Epochs: {max_epochs}, LR: {lr}")
    print(f"{'='*60}")

    augment_config = cfg.get("augmentation", None)
    # 입력 규격 조건(논문 E5). 설정에 없으면 None 이고 이전과 같이 동작한다.
    condition = cfg.get("condition", None)      # 규격 통일: 학습·검증·평가 모두
    format_aug = cfg.get("format_aug", None)    # 무작위 규격 증강: 학습만
    if condition is not None:
        print(f"  Condition (all splits): {condition}")
    if format_aug is not None:
        print(f"  Format augmentation (train only): {format_aug or 'defaults'}")
    # 짧은 클립을 채우는 방식. 설정에 없으면 "zero"(뒤를 0 으로)이고 이전과 같이 동작한다.
    pad_mode = cfg["data"].get("pad_mode", "zero")
    if pad_mode != "zero":
        print(f"  Padding of short clips (all splits): {pad_mode}")
    train_ds = AudioDataset(cfg["data"]["train_manifest"], num_samples, is_train=True, seed=seed,
                            augment_config=augment_config, condition=condition, format_aug=format_aug,
                            pad_mode=pad_mode)
    dev_ds = AudioDataset(cfg["data"]["dev_manifest"], num_samples, is_train=False, seed=seed, condition=condition,
                          pad_mode=pad_mode)

    persistent = num_workers > 0
    prefetch = 4 if num_workers > 0 else None
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        persistent_workers=persistent, prefetch_factor=prefetch,
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=persistent, prefetch_factor=prefetch,
    )

    print(f"  Train: {len(train_ds):,} samples")
    print(f"  Dev:   {len(dev_ds):,} samples")

    # --- model ---
    model = get_model(cfg["model"]["name"], num_samples=num_samples).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}")

    use_compile = cfg.get("compile", True) and not no_compile
    if device.type == "cuda":
        from models.xlsr_head import _XLSRBase
        if isinstance(model, _XLSRBase):
            print(f"  torch.compile skipped (XLS-R frozen extractor — compile overhead too large)")
        elif not use_compile:
            print(f"  torch.compile disabled (--no-compile 또는 설정의 compile: false)")
        else:
            model = torch.compile(model)
            print(f"  torch.compile enabled (bf16 + tf32)")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["training"].get("weight_decay", 1e-4))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cfg["training"].get("class_weights", [1.0, 1.0]), device=device)
    )

    # --- training loop ---
    best_eer = 1.0
    best_epoch = -1
    wait = 0
    start_epoch = 1
    resume_path = ckpt_dir / f"{experiment_name}_resume.pt"
    log_path = log_dir / f"{experiment_name}.jsonl"

    if resume and resume_path.exists():
        ckpt = torch.load(resume_path, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_eer = ckpt["best_eer"]
        best_epoch = ckpt["best_epoch"]
        wait = ckpt["wait"]
        print(f"  Resumed from epoch {ckpt['epoch']} (best EER: {best_eer:.4f})")

    print(f"\n  {'Epoch':>5}  {'Loss':>10}  {'EER':>8}  {'Acc':>8}  {'F1':>8}  {'AUC':>8}  {'Best':>5}")
    print(f"  {'-'*61}")

    run_start = time.time()
    epoch_secs: list[float] = []
    for epoch in range(start_epoch, max_epochs + 1):
        t_epoch = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        train_sec = time.time() - t_epoch
        dev_metrics = evaluate(model, dev_loader, device)
        dev_eer = dev_metrics["eer"]
        epoch_secs.append(time.time() - t_epoch)

        is_best = dev_eer < best_eer
        if is_best:
            best_eer = dev_eer
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), ckpt_dir / f"{experiment_name}_best.pt")
        else:
            wait += 1

        torch.save(model.state_dict(), ckpt_dir / f"{experiment_name}_ep{epoch:03d}.pt")

        mark = "*" if is_best else ""
        print(f"  {epoch:5d}  {train_loss:10.4f}  {dev_eer:8.4f}  {dev_metrics['accuracy']:8.4f}  {dev_metrics['f1']:8.4f}  {dev_metrics['auc']:8.4f}  {mark:>5}")

        with open(log_path, "a") as f:
            json.dump({"epoch": epoch, "train_loss": train_loss, **dev_metrics,
                       "train_sec": round(train_sec, 1), "epoch_sec": round(epoch_secs[-1], 1)}, f)
            f.write("\n")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Metrics/eer", dev_eer, epoch)
        writer.add_scalar("Metrics/mindcf", dev_metrics["mindcf"], epoch)
        writer.add_scalar("Metrics/accuracy", dev_metrics["accuracy"], epoch)
        writer.add_scalar("Metrics/f1", dev_metrics["f1"], epoch)
        writer.add_scalar("Metrics/precision", dev_metrics["precision"], epoch)
        writer.add_scalar("Metrics/recall", dev_metrics["recall"], epoch)
        writer.add_scalar("Metrics/auc", dev_metrics["auc"], epoch)
        writer.add_scalar("Metrics/fpr", dev_metrics["fpr"], epoch)
        writer.add_scalar("Metrics/fnr", dev_metrics["fnr"], epoch)
        writer.add_scalar("Metrics/fpr_eer", dev_metrics["fpr_eer"], epoch)
        writer.add_scalar("Metrics/fnr_eer", dev_metrics["fnr_eer"], epoch)
        writer.flush()

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_eer": best_eer,
            "best_epoch": best_epoch,
            "wait": wait,
        }, resume_path)

        if wait >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break

    # --- final evaluation on T1/T2/T3 ---
    print(f"\n  Best dev EER: {best_eer:.4f} (epoch {best_epoch})")
    print(f"\n  ── Evaluation on test sets ──")

    model.load_state_dict(torch.load(ckpt_dir / f"{experiment_name}_best.pt", weights_only=True))

    # 검증셋에서 문턱값을 정한다(EER 지점). 평가셋에는 이 값을 그대로 쓴다.
    score_dir = out_root / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    dev_m, dev_labels, dev_scores = evaluate(model, dev_loader, device, return_scores=True)
    dev_thr = compute_eer_threshold(dev_labels, dev_scores)  # 로짓 차
    dev_thr_prob = float(1.0 / (1.0 + np.exp(-dev_thr)))
    np.savez_compressed(score_dir / f"{experiment_name}__dev.npz", logit=dev_scores,
                        labels=dev_labels.astype(np.int8))
    print(f"  Dev threshold (EER point): logit {dev_thr:+.3f}  (P(real) {dev_thr_prob:.4f})")
    summary = {
        "experiment": experiment_name, "model": cfg["model"]["name"], "data_combo": cfg.get("data_combo", ""),
        "seed": seed, "config_path": str(config_path), "config": cfg, "git_commit": git_commit(),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "params": n_params, "epochs_run": len(epoch_secs), "best_epoch": best_epoch, "best_dev_eer": best_eer,
        "train_seconds": round(time.time() - run_start, 1),
        "epoch_seconds_mean": round(float(np.mean(epoch_secs)), 1) if epoch_secs else None,
        "train_samples": len(train_ds), "dev_threshold": dev_thr_prob, "dev_threshold_logit": dev_thr,
        "dev": {**dev_m, **{f"{k}@0.5": v for k, v in class_rates(dev_labels, dev_scores, 0.0).items()}},
        "eval": {},
    }

    results_row = {
        "experiment": experiment_name,
        "model": cfg["model"]["name"],
        "data_combo": cfg.get("data_combo", ""),
        "best_epoch": best_epoch,
        "best_dev_eer": f"{best_eer:.6f}",
        "params": n_params,
    }

    for eval_name, eval_path in cfg["data"]["eval_manifests"].items():
        if not Path(eval_path).exists():
            print(f"    {eval_name}: manifest not found ({eval_path})")
            continue
        eval_ds = AudioDataset(eval_path, num_samples, is_train=False, seed=seed, condition=condition,
                               pad_mode=pad_mode)
        eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        m, e_labels, e_scores = evaluate(model, eval_loader, device, return_scores=True)
        print(f"    {eval_name:5s}  EER={m['eer']:.4f}  minDCF={m['mindcf']:.4f}  Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}  AUC={m['auc']:.4f}  FPR={m['fpr']:.4f}  FNR={m['fnr']:.4f}  FPR@EER={m['fpr_eer']:.4f}  FNR@EER={m['fnr_eer']:.4f}")
        # 고정 문턱값(0.5 = 로짓 차 0, 검증셋에서 정한 값)에서의 클래스별 정답률
        r05, rdev = class_rates(e_labels, e_scores, 0.0), class_rates(e_labels, e_scores, dev_thr)
        print(f"           real/fake kept @0.5 = {r05['real_acc']:.3f}/{r05['fake_acc']:.3f}   "
              f"@dev-thr = {rdev['real_acc']:.3f}/{rdev['fake_acc']:.3f}")
        summary["eval"][eval_name] = {**m, **{f"{k}@0.5": v for k, v in r05.items()},
                                      **{f"{k}@dev": v for k, v in rdev.items()}, "n": int(len(e_labels))}
        np.savez_compressed(score_dir / f"{experiment_name}__{eval_name}.npz", logit=e_scores,
                            labels=e_labels.astype(np.int8))
        for metric_name, metric_val in m.items():
            results_row[f"{eval_name}_{metric_name}"] = f"{metric_val:.6f}"
        writer.add_scalar(f"Eval_{eval_name}/eer", m["eer"], 0)
        writer.add_scalar(f"Eval_{eval_name}/mindcf", m["mindcf"], 0)
        writer.add_scalar(f"Eval_{eval_name}/accuracy", m["accuracy"], 0)
        writer.add_scalar(f"Eval_{eval_name}/f1", m["f1"], 0)
        writer.add_scalar(f"Eval_{eval_name}/auc", m["auc"], 0)
        writer.add_scalar(f"Eval_{eval_name}/fpr", m["fpr"], 0)
        writer.add_scalar(f"Eval_{eval_name}/fnr", m["fnr"], 0)
        writer.add_scalar(f"Eval_{eval_name}/fpr_eer", m["fpr_eer"], 0)
        writer.add_scalar(f"Eval_{eval_name}/fnr_eer", m["fnr_eer"], 0)

    # --- efficiency metrics ---
    inf_ms = measure_inference_time(model, device, num_samples)
    throughput = 1000.0 / inf_ms if inf_ms > 0 else 0.0
    model_mb = n_params * 4 / (1024 * 1024)
    flops_model = get_model(cfg["model"]["name"], num_samples=num_samples).to(device)
    flops = measure_flops(flops_model, device, num_samples)
    del flops_model
    peak_mem_mb = measure_peak_memory(model, device, num_samples)

    results_row["inference_ms"] = f"{inf_ms:.2f}"
    results_row["throughput_sps"] = f"{throughput:.1f}"
    results_row["model_mb"] = f"{model_mb:.2f}"
    results_row["flops_m"] = f"{flops / 1e6:.1f}"
    results_row["peak_mem_mb"] = f"{peak_mem_mb:.1f}"

    print(f"\n  ── Efficiency ──")
    print(f"    Inference:  {inf_ms:.2f} ms/sample")
    print(f"    Throughput: {throughput:.1f} samples/sec")
    print(f"    Model Size: {model_mb:.2f} MB ({n_params:,} params)")
    print(f"    FLOPs:      {flops / 1e6:.1f} M")
    if peak_mem_mb > 0:
        print(f"    Peak Memory:{peak_mem_mb:.1f} MB")

    writer.add_scalar("Efficiency/inference_ms", inf_ms, 0)
    writer.add_scalar("Efficiency/throughput_sps", throughput, 0)
    writer.add_scalar("Efficiency/model_mb", model_mb, 0)
    writer.add_scalar("Efficiency/flops_m", flops / 1e6, 0)
    if peak_mem_mb > 0:
        writer.add_scalar("Efficiency/peak_mem_mb", peak_mem_mb, 0)
    writer.close()

    # --- append to results CSV ---
    results_csv = out_root / "results.csv"
    file_exists = results_csv.exists()
    with open(results_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results_row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(results_row)

    print(f"\n  Results appended to {results_csv}")

    # 실험 하나의 설정·시드·커밋·지표를 한 파일로 남긴다 (results.csv 의 열은 건드리지 않는다)
    json_dir = out_root / "results"
    json_dir.mkdir(parents=True, exist_ok=True)
    summary["efficiency"] = {"inference_ms": inf_ms, "throughput_sps": throughput, "model_mb": model_mb,
                             "flops_m": flops / 1e6, "peak_mem_mb": peak_mem_mb}
    with open(json_dir / f"{experiment_name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"  Summary written to {json_dir / (experiment_name + '.json')}")

    # --- SOTA comparison ---
    model_name = cfg["model"]["name"].lower()
    if model_name in SOTA:
        ref = SOTA[model_name]
        print(f"\n  ── SOTA 비교 (참고: {ref['dataset']}) ──")
        print(f"  {'':15s} {'SOTA':>8s}  {'Dev':>8s}", end="")
        eval_names = list(cfg["data"]["eval_manifests"].keys())
        for en in eval_names:
            print(f"  {en:>8s}", end="")
        print()
        print(f"  {'EER (%)':15s} {ref['eer']:8.2f}", end="")
        print(f"  {best_eer * 100:8.2f}", end="")
        for en in eval_names:
            key = f"{en}_eer"
            if key in results_row:
                print(f"  {float(results_row[key]) * 100:8.2f}", end="")
            else:
                print(f"  {'N/A':>8s}", end="")
        print()
        print(f"  {'Paper':15s} {ref['paper']}")

    print(f"{'='*60}\n")
    resume_path.unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Anti-spoofing training")
    parser.add_argument("--config", help="YAML config path")
    parser.add_argument("--all", action="store_true", help="Run all configs in configs/")
    parser.add_argument("--epochs", type=int, help="Override max epochs")
    parser.add_argument("--device", default="auto", help="cuda / cpu / auto")
    parser.add_argument("--tb-port", type=int, default=6006, help="TensorBoard port (0 to disable)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training")
    parser.add_argument("--no-compile", action="store_true",
                        help="torch.compile 을 끈다 (짧은 실험이나 컴파일이 안 되는 환경)")
    parser.add_argument("--force", action="store_true",
                        help="--all에서 이미 완료된 실험도 강제 재학습 (기본은 건너뜀)")
    parser.add_argument("--phase4", nargs="*", default=None, metavar="SUBSET",
                        help="Phase 4 강건성 실험 실행. 서브셋: aug(증강), len(발화길이), ssl(SSL)."
                             "미지정 시 전체. 예: --phase4 aug ssl")
    args = parser.parse_args()

    phase4_active = args.phase4 is not None

    if args.tb_port > 0 and (args.all or phase4_active or args.config):
        tb_log_dir = Path("experiments") / "tb_logs"
        tb_log_dir.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(
            [sys.executable, "-m", "tensorboard.main",
             "--logdir", str(tb_log_dir),
             "--host", "0.0.0.0",
             "--port", str(args.tb_port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"TensorBoard: http://0.0.0.0:{args.tb_port}")

    if args.all or phase4_active:
        configs = ALL_CONFIGS
        if phase4_active:
            PHASE4_FILTERS = {
                "aug": lambda s: "_aug_" in s,
                "len": lambda s: s.endswith("_2sec") or s.endswith("_8sec"),
                "ssl": lambda s: s.startswith("xlsr_"),
            }
            subsets = args.phase4 if args.phase4 else list(PHASE4_FILTERS.keys())
            invalid = [s for s in subsets if s not in PHASE4_FILTERS]
            if invalid:
                print(f"알 수 없는 서브셋: {invalid}. 가능: {list(PHASE4_FILTERS.keys())}")
                return 1
            configs = [c for c in configs
                       if any(PHASE4_FILTERS[s](c.stem) for s in subsets)]
            subset_label = "+".join(subsets) if args.phase4 else "all"
            print(f"Phase 4 [{subset_label}]: {len(configs)}개 실험")
        else:
            print(f"Running all {len(configs)} experiments sequentially...")
        for i, cfg_path in enumerate(configs, 1):
            # 완료된 실험(best.pt 존재 & resume.pt 없음)은 기본적으로 건너뛴다.
            # → configs/에 신규(aug/length) config가 섞여도 신규만 학습되고,
            #   results.csv 중복 append를 방지한다.
            #   --force: 완료된 실험도 강제 재학습 / --resume: 중단된 실험 이어서.
            with open(cfg_path) as f:
                _cfg = yaml.safe_load(f)
            _out = Path(_cfg.get("output_root", "experiments"))
            _name = _cfg["experiment"]
            _resume_exists = (_out / "checkpoints" / f"{_name}_resume.pt").exists()
            _best_exists = (_out / "checkpoints" / f"{_name}_best.pt").exists()
            if _best_exists and not _resume_exists and not args.force:
                print(f"\n  [{i}/{len(configs)}] {cfg_path.stem} — skipped (완료됨; --force로 재학습)")
                continue
            print(f"\n{'#'*60}")
            print(f"  [{i}/{len(configs)}] {cfg_path.stem}")
            print(f"{'#'*60}")
            run_experiment(str(cfg_path), args.epochs, args.device, args.resume, args.no_compile)
        print(f"\n{len(configs)}개 실험 완료.")
        return 0
    elif args.config:
        return run_experiment(args.config, args.epochs, args.device, args.resume, args.no_compile)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
