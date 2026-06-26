"""MLP 消融实验 — Phase 1: 特征消融 + Phase 2: 架构消融

实验设计: docs/superpowers/specs/2026-06-25-mlp-ablation-design.md

增量保存 + 断点续跑:
  每完成一个配置就写入 CSV，重启自动跳过已完成的配置。

用法:
    uv run python experiments/02_mlp/ablation.py          # n=3
    uv run python experiments/02_mlp/ablation.py --n 1    # 快速验证
    uv run python experiments/02_mlp/ablation.py --n 5    # 更可靠
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

if device.type == "cpu":
    torch.set_num_threads(4)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import get_columns
from src.models.mlp import MLPDetector
from src.preprocessing.conditions import load_periods


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLP 消融实验")
    parser.add_argument(
        "--n", type=int, default=3, help="重复实验次数 (默认 3, 快速验证用 1, 充分用 5)"
    )
    return parser.parse_args()


ARGS = parse_args()
N_REPEATS = ARGS.n
SEEDS = [42 + i * 111 for i in range(N_REPEATS)]

ALL_CANDIDATES = [
    "RJDCS.G2_DWATT",
    "RJDCS.G2_AFQ",
    "RJDCS.G2_FQG",
    "RJDCS.G2_CTD",
    "RJDCS.G2_CPD",
    "RJDCS.G2_CSGV",
    "RJDCS.G2_CTIM",
    "RJDCS.G2_RHUM",
    "RJDCS.G2_FSG1",
    "RJDCS.G2_FSG2",
    "RJDCS.G2_FSG3",
]

COL_SHORT = {c: c.replace("RJDCS.G2_", "") for c in ALL_CANDIDATES}
SHORT_TO_FULL = {v: k for k, v in COL_SHORT.items()}

FEATURE_SETS = {
    "F1": ["DWATT", "AFQ", "FQG"],
    "F2": ["DWATT", "AFQ", "FQG", "CTD", "CPD"],
    "F3": ["DWATT", "AFQ", "FQG", "CSGV"],
    "F4": ["DWATT", "AFQ", "FQG", "CTIM", "RHUM"],
    "F5": ["DWATT", "AFQ", "FQG", "FSG1", "FSG2", "FSG3"],
    "F6": ["DWATT", "AFQ", "FQG", "CTD", "CPD", "CSGV", "CTIM", "RHUM", "FSG1", "FSG2", "FSG3"],
}

# Phase 1 固定架构 (使用 A1 架构: [128,64], no dropout)
PHASE1_ARCH = {"hidden": [128, 64], "dropout": 0.0}

# Phase 2 架构消融 — 参数对等的 2 层 vs 3 层对比
ARCH_CONFIGS = {
    "A1": {"hidden": [128, 64], "dropout": 0.0},
    "A2": {"hidden": [128, 64, 32], "dropout": 0.0},
    "B1": {"hidden": [256, 128], "dropout": 0.0},
    "B2": {"hidden": [256, 128, 64], "dropout": 0.0},
    "C1": {"hidden": [384, 192], "dropout": 0.0},
    "C2": {"hidden": [384, 192, 96], "dropout": 0.0},
}

REGISTRY_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "registry" / "mlp"
TARGET_COLS = get_columns("exhaust_thermocouple")
EXTRA_COLS = ["RJDCS.G2_TNH_v"]


def load_data():
    print("加载数据 2025-01 high_load...")
    all_cols = ALL_CANDIDATES + TARGET_COLS + EXTRA_COLS
    df = load_periods([(2025, 1)], "high_load", columns=all_cols)
    print(f"  行数: {len(df):,}")
    X = df[ALL_CANDIDATES].values.astype(float)
    y = df[TARGET_COLS].values.astype(float)
    y[y < 0] = np.nan
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y).any(axis=1)
    X, y = X[valid], y[valid]
    print(f"  有效样本: {len(X):,}")
    return X, y


def count_params(detector: MLPDetector) -> int:
    assert detector.model is not None
    return sum(p.numel() for p in detector.model.parameters())


def n_params_label(detector: MLPDetector) -> str:
    n = count_params(detector)
    if n >= 1000:
        return f"{n / 1000:.0f}K"
    return str(n)


def _save_best_model(
    trial_results: list,
    feature_set_name: str,
    arch_name: str,
    arch_config: dict,
):
    """从 3 次 trial 中选 val_mse 最低的模型，保存到 models/registry/mlp/ablation_xxx/"""
    best_idx = int(np.argmin([r["val_mse"] for r in trial_results]))
    best = trial_results[best_idx]
    n_params = (
        sum(p.numel() for p in best["detector"].model.parameters()) if best["detector"].model else 0
    )

    model_id = f"ablation_{feature_set_name}_{arch_name}"
    model_dir = REGISTRY_DIR / model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    best["detector"].save(model_dir / "model.joblib")

    metadata = {
        "model_id": model_id,
        "detector_type": "mlp",
        "config": {
            "hidden": list(arch_config["hidden"]),
            "dropout": arch_config.get("dropout", 0.2),
        },
        "experiment": {
            "feature_set": feature_set_name,
            "architecture": arch_name,
        },
        "train_stats": {
            "n_params": n_params,
            "best_val_mse": float(best["val_mse"]),
            "convergence_epoch": int(best["convergence_epoch"]),
            "train_time_s": best["train_time_s"],
        },
        "description": f"MLP ablation: {feature_set_name} + {arch_name}",
        "created_at": datetime.datetime.now().isoformat(),
    }
    (model_dir / "metadata.yaml").write_text(
        yaml.dump(metadata, default_flow_style=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"  >> 最佳模型已保存: {model_dir}", flush=True)


def run_trial(X, y, feature_cols_full, arch_config, seed, max_epochs=100):
    cols_idx = [ALL_CANDIDATES.index(c) for c in feature_cols_full]
    Xi = X[:, cols_idx]

    detector = MLPDetector(
        hidden=arch_config["hidden"],
        dropout=arch_config.get("dropout", 0.2),
        feature_cols=feature_cols_full,
        random_seed=seed,
        max_epochs=max_epochs,
        patience=10,
        device=device,
    )
    t0 = time.time()
    detector.fit(Xi, y, verbose=True)
    elapsed = time.time() - t0

    return {
        "detector": detector,
        "val_mse": detector.best_val_loss_,
        "convergence_epoch": detector.convergence_epoch_,
        "n_params": count_params(detector),
        "train_time_s": round(elapsed, 1),
        "history": detector.train_history_,
    }


def run_config(feature_set_name, feature_cols_full, arch_name, arch_config, X, y, phase_label):
    print(f"\n{'=' * 60}")
    print(f"  {phase_label}: {feature_set_name} + {arch_name}")
    print(f"  特征: {feature_cols_full}")
    print(f"  架构: {arch_config}")
    print(f"{'=' * 60}")

    trial_results = []
    for i, seed in enumerate(SEEDS):
        print(f"  运行 {i + 1}/{N_REPEATS} (seed={seed})...", flush=True)
        r = run_trial(X, y, feature_cols_full, arch_config, seed)
        print(
            f"  >> val_mse={r['val_mse']:.6f}, "
            f"epoch={r['convergence_epoch']}, "
            f"params={n_params_label(r['detector'])}, "
            f"{r['train_time_s']}s",
            flush=True,
        )
        trial_results.append(r)

    val_mses = [r["val_mse"] for r in trial_results]
    epochs = [r["convergence_epoch"] for r in trial_results]
    times = [r["train_time_s"] for r in trial_results]
    n_params = trial_results[0]["n_params"]

    mean_mse = float(np.mean(val_mses))
    std_mse = float(np.std(val_mses))

    print(f"  >> mean±std: {mean_mse:.6f} ± {std_mse:.6f}", flush=True)

    final_train_mses = [r["history"][-1][1] for r in trial_results]
    mean_train_mse = float(np.mean(final_train_mses))
    gap = mean_train_mse - mean_mse

    _save_best_model(trial_results, feature_set_name, arch_name, arch_config)

    return {
        "feature_set": feature_set_name,
        "arch_name": arch_name,
        "n_features": len(feature_cols_full),
        "n_params": n_params,
        "n_repeats": N_REPEATS,
        "seeds": json.dumps(SEEDS),
        "val_mses": json.dumps([round(v, 6) for v in val_mses]),
        "epochs": json.dumps(epochs),
        "train_times": json.dumps(times),
        "mean_val_mse": mean_mse,
        "std_val_mse": std_mse,
        "mean_train_mse": mean_train_mse,
        "train_val_gap": gap,
        "mean_epochs": float(np.mean(epochs)),
        "mean_time": float(np.mean(times)),
    }


def print_report(results, title):
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")
    print(
        f"\n{'名称':<6} {'特征数':<7} {'参数量':<8} {'Val MSE(mean)':<16} {'Val MSE(std)':<14} "
        f"{'Train MSE':<12} {'Gap':<8} {'Epoch(mean)':<12} {'Time(s)':<8}"
    )
    print("-" * 83)
    for r in results:
        print(
            f"{r['arch_name']:<6} {r['n_features']:<7} {r['n_params']:<8} "
            f"{r['mean_val_mse']:<16.6f} {r['std_val_mse']:<14.6f} "
            f"{r['mean_train_mse']:<12.6f} {r['train_val_gap']:<8.6f} "
            f"{r['mean_epochs']:<12.1f} {r['mean_time']:<8.1f}"
        )


def choose_best(results, tie_key="n_features", tie_name="feature_set"):
    best = min(results, key=lambda r: r["mean_val_mse"])
    sorted_r = sorted(results, key=lambda r: r["mean_val_mse"])
    if len(sorted_r) >= 2:
        gap_pct = (
            abs(sorted_r[0]["mean_val_mse"] - sorted_r[1]["mean_val_mse"])
            / sorted_r[0]["mean_val_mse"]
            * 100
        )
        if gap_pct < 1.0:
            return min(sorted_r[:2], key=lambda r: r[tie_key])
    return best


def _ckey(feature_set, arch_name):
    return f"{feature_set}_{arch_name}_n{N_REPEATS}"


def load_checkpoint(csv_path):
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        print(f"  发现已有结果: {csv_path} ({len(df)} 条)")
        return {_ckey(r["feature_set"], r["arch_name"]): r.to_dict() for _, r in df.iterrows()}
    return {}


def main():
    output_dir = Path(__file__).resolve().parent
    p1_path = output_dir / "ablation_phase1.csv"
    p2_path = output_dir / "ablation_phase2.csv"

    print("MLP 消融实验")
    print("=" * 60)
    print("数据: 2025-01 high_load")
    print("目标: 31 个排气热电偶 (TTXD1_01 ~ TTXD1_31)")
    print(f"重复: {N_REPEATS} 次 (seeds={SEEDS})")
    print("用法: uv run python experiments/02_mlp/ablation.py --n <重复次数>")
    print()

    X, y = load_data()

    # ── Phase 1: 特征消融 ──
    print(f"\n{'#' * 72}")
    print("#  Phase 1: 特征消融 (固定架构 [128, 64], dropout=0.0)")
    print(f"{'#' * 72}")

    p1_cache = load_checkpoint(p1_path)
    phase1_results = list(p1_cache.values())

    for fname, short_feats in FEATURE_SETS.items():
        key = _ckey(fname, "base")
        model_dir = REGISTRY_DIR / f"ablation_{fname}_base"
        if (model_dir / "model.joblib").exists():
            print(f"  [{fname}] 模型已存在，跳过")
            if key in p1_cache:
                continue
        if key in p1_cache:
            print(f"  [{fname}] CSV 有记录但无模型，重跑")
        full_feats = [SHORT_TO_FULL[s] for s in short_feats]
        r = run_config(fname, full_feats, "base", PHASE1_ARCH, X, y, "Phase 1")
        phase1_results.append(r)
        pd.DataFrame(phase1_results).to_csv(p1_path, index=False)
        print(f"  [{fname}] 已保存到 {p1_path}")

    print_report(phase1_results, "Phase 1: 特征消融结果")

    best_f = choose_best(phase1_results, tie_key="n_features")
    best_fname = best_f["feature_set"]
    best_feats_full = [SHORT_TO_FULL[s] for s in FEATURE_SETS[best_fname]]

    print(
        f"\n>>> Phase 1 最优: {best_fname} (特征: {best_feats_full}, "
        f"val_mse={best_f['mean_val_mse']:.6f})",
        flush=True,
    )

    # ── Phase 2: 架构消融 ──
    print(f"\n{'#' * 72}")
    print(f"#  Phase 2: 架构消融 (固定特征集 {best_fname})")
    print(f"{'#' * 72}")

    p2_cache = load_checkpoint(p2_path)
    phase2_results = list(p2_cache.values())

    for aname, aconfig in ARCH_CONFIGS.items():
        key = _ckey(best_fname, aname)
        model_dir = REGISTRY_DIR / f"ablation_{best_fname}_{aname}"
        if (model_dir / "model.joblib").exists():
            print(f"  [{aname}] 模型已存在，跳过")
            if key in p2_cache:
                continue
        if key in p2_cache:
            print(f"  [{aname}] CSV 有记录但无模型，重跑")
        r = run_config(best_fname, best_feats_full, aname, aconfig, X, y, "Phase 2")
        phase2_results.append(r)
        pd.DataFrame(phase2_results).to_csv(p2_path, index=False)
        print(f"  [{aname}] 已保存到 {p2_path}")

    print_report(phase2_results, "Phase 2: 架构消融结果")

    best_a = choose_best(phase2_results, tie_key="n_params", tie_name="arch_name")
    best_aname = best_a["arch_name"]
    best_aconfig = ARCH_CONFIGS[best_aname]

    print(
        f"\n>>> Phase 2 最优: {best_aname} (params={best_a['n_params']:,}, "
        f"val_mse={best_a['mean_val_mse']:.6f})",
        flush=True,
    )

    # ── 总结 ──
    print(f"\n{'#' * 72}")
    print("#  消融实验结论")
    print(f"{'#' * 72}")
    print(f"\n最优特征集: {best_fname} → {best_feats_full}")
    print(f"最优架构:   {best_aname} → {best_aconfig}")
    print(f"Val MSE:    {best_a['mean_val_mse']:.6f} ± {best_a['std_val_mse']:.6f}")

    baseline = next(
        r for r in phase2_results if r["arch_name"] == "A1" and r["feature_set"] == best_fname
    )
    improvement = (
        (baseline["mean_val_mse"] - best_a["mean_val_mse"]) / baseline["mean_val_mse"] * 100
    )
    print(f"基线 Val MSE (A1, [128,64]): {baseline['mean_val_mse']:.6f}")
    print(f"改进: {improvement:+.2f}%")


if __name__ == "__main__":
    main()
