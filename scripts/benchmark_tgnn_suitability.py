#!/usr/bin/env python
"""
CLI entry point: Dataset-agnostic suitability benchmark across TGNN paradigms:
1. TGN / JODIE (Continuous-Time Memory-Based)
2. TGAT (Continuous-Time Memoryless Attention)
3. DyRep (Continuous-Time Point-Process)
4. EvolveGCN (Discrete-Time Snapshot Evolution)
5. Static GCN (Topological Control Baseline)

Evaluates each model across the Suitability Scorecard dimensions:
- Hiatus Resilience (auto-detected largest gap along `cfg.time_col`)
- Zero-Interval Permutation Invariance (delta_tau = 0 spread)
- Grounded Structural Negative Discrimination
- Computational Efficiency
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from pp_tgnn.train import negative_sample
from tgnn_discrepancy.audit_temporal import detect_hiatus_boundary
from tgnn_discrepancy.config import (
    AuditConfig,
    build_bipartite_vocab,
    encode_bipartite_events,
)
from tgnn_discrepancy.models import (
    DyRepModel,
    EvolveGCNModel,
    StaticGCNModel,
    TGATModel,
    TGNJodieModel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("benchmark_suitability")


def train_single_model(
    model: torch.nn.Module,
    train_enc: pd.DataFrame,
    n_src: int,
    n_dst: int,
    device: torch.device,
    epochs: int = 3,
    lr: float = 1e-3,
    batch_size: int = 200,
) -> float:
    """Trains a model instance on the clean training set and returns training wall-clock time."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    start_time = time.time()

    for _ in range(epochs):
        model.train()
        for start in range(0, len(train_enc), batch_size):
            b = train_enc.iloc[start : start + batch_size]
            u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
            v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
            t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
            c = torch.tensor(b["c"].values, dtype=torch.float, device=device)

            neg_v = negative_sample(u, n_src, n_dst, device)

            pos_scores = model.score(u, v, t)
            neg_scores = model.score(u, neg_v, t)

            scores = torch.cat([pos_scores, neg_scores])
            labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
            loss = F.binary_cross_entropy_with_logits(scores, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                model.update(u, v, t, c)

    return time.time() - start_time


def evaluate_model_on_splits(
    model: torch.nn.Module,
    val_enc: pd.DataFrame,
    test_enc: pd.DataFrame,
    n_src: int,
    n_dst: int,
    device: torch.device,
    batch_size: int = 200,
    hiatus_cutoff_tau: Optional[float] = None,
) -> Dict[str, Any]:
    """Warms up model through validation set and evaluates chronologically on test set.

    Pre- vs post-hiatus is partitioned dynamically via `hiatus_cutoff_tau`
    (auto-detected from the largest temporal gap in `test_enc` if not supplied).
    """
    model.eval()
    test_sorted = test_enc.sort_values("tau").reset_index(drop=True)

    if hiatus_cutoff_tau is None:
        h_info = detect_hiatus_boundary(test_sorted, AuditConfig(time_col="tau"))
        hiatus_cutoff_tau = h_info["cutoff_tau"]

    with torch.no_grad():
        for start in range(0, len(val_enc), batch_size):
            b = val_enc.iloc[start : start + batch_size]
            u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
            v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
            t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
            c = torch.tensor(b["c"].values, dtype=torch.float, device=device)
            model.update(u, v, t, c)

        all_pos, all_neg = [], []
        pre_pos, pre_neg = [], []
        post_pos, post_neg = [], []

        for start in range(0, len(test_sorted), batch_size):
            b = test_sorted.iloc[start : start + batch_size]
            u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
            v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
            t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
            c = torch.tensor(b["c"].values, dtype=torch.float, device=device)
            taus = b["tau"].values

            neg_v = negative_sample(u, n_src, n_dst, device)

            pos_s = torch.sigmoid(model.score(u, v, t)).cpu().numpy()
            neg_s = torch.sigmoid(model.score(u, neg_v, t)).cpu().numpy()

            all_pos.extend(pos_s)
            all_neg.extend(neg_s)

            if hiatus_cutoff_tau is not None:
                for i, tau_val in enumerate(taus):
                    if tau_val <= hiatus_cutoff_tau:
                        pre_pos.append(pos_s[i])
                        pre_neg.append(neg_s[i])
                    else:
                        post_pos.append(pos_s[i])
                        post_neg.append(neg_s[i])

            model.update(u, v, t, c)

    def _calc_metrics(pos: List[float], neg: List[float]) -> Tuple[float, float]:
        if not pos or not neg:
            return 0.0, 0.0
        scores = np.concatenate([pos, neg])
        labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        return float(average_precision_score(labels, scores)), float(roc_auc_score(labels, scores))

    overall_ap, overall_auc = _calc_metrics(all_pos, all_neg)
    pre_ap, pre_auc = _calc_metrics(pre_pos, pre_neg)
    post_ap, post_auc = _calc_metrics(post_pos, post_neg)

    return {
        "test_ap": overall_ap,
        "test_auc": overall_auc,
        "pre_hiatus_ap": pre_ap,
        "pre_hiatus_auc": pre_auc,
        "post_hiatus_ap": post_ap,
        "post_hiatus_auc": post_auc,
        "hiatus_ap_drop": pre_ap - post_ap,
        "hiatus_ap_drop_pct": ((pre_ap - post_ap) / max(pre_ap, 1e-6)) * 100.0,
    }


def evaluate_permutation_invariance(
    model: torch.nn.Module,
    val_enc: pd.DataFrame,
    test_enc: pd.DataFrame,
    n_src: int,
    n_dst: int,
    device: torch.device,
    seeds: Optional[List[int]] = None,
    batch_size: int = 200,
    hiatus_cutoff_tau: Optional[float] = None,
) -> float:
    """Measures AP spread across same-timestamp shuffled orderings."""
    if seeds is None:
        seeds = [42, 100, 2024]
    aps = []
    for s in seeds:
        shuffled = (
            test_enc.sample(frac=1.0, random_state=s)
            .sort_values("tau", kind="stable")
            .reset_index(drop=True)
        )
        res = evaluate_model_on_splits(
            model, val_enc, shuffled, n_src, n_dst, device,
            batch_size=batch_size, hiatus_cutoff_tau=hiatus_cutoff_tau,
        )
        aps.append(res["test_ap"])
    return float(max(aps) - min(aps))


def evaluate_grounded_negatives(
    model: torch.nn.Module,
    test_enc: pd.DataFrame,
    grounded_df: pd.DataFrame,
    src2idx: Dict[Any, int],
    dst2idx: Dict[Any, int],
    device: torch.device,
    sample_size: int = 1000,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, float]:
    """Evaluates discrimination on empirical grounded structural negative edges."""
    valid_negs = grounded_df[
        grounded_df[cfg.src_col].isin(src2idx) & grounded_df[cfg.dst_col].isin(dst2idx)
    ].copy()

    if len(valid_negs) == 0:
        return {"grounded_neg_ap": 0.0, "grounded_neg_auc": 0.0}

    sample_negs = valid_negs.sample(min(sample_size, len(valid_negs)), random_state=42)
    sample_pos = test_enc.sample(min(sample_size, len(test_enc)), random_state=42)

    u_pos = torch.tensor(sample_pos["u"].values, dtype=torch.long, device=device)
    v_pos = torch.tensor(sample_pos["v"].values, dtype=torch.long, device=device)
    t_pos = torch.tensor(sample_pos["tau"].values, dtype=torch.float, device=device)

    u_neg = torch.tensor([src2idx[s] for s in sample_negs[cfg.src_col]], dtype=torch.long, device=device)
    v_neg = torch.tensor([dst2idx[d] for d in sample_negs[cfg.dst_col]], dtype=torch.long, device=device)
    t_neg = t_pos[: len(u_neg)].detach().clone()

    with torch.no_grad():
        pos_scores = torch.sigmoid(model.score(u_pos, v_pos, t_pos)).cpu().numpy()
        neg_scores = torch.sigmoid(model.score(u_neg, v_neg, t_neg)).cpu().numpy()

    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])

    return {
        "grounded_neg_ap": float(average_precision_score(labels, scores)),
        "grounded_neg_auc": float(roc_auc_score(labels, scores)),
        "mean_grounded_score": float(np.mean(neg_scores)),
    }


def generate_benchmark_figures(benchmark_results: Dict[str, Any], out_dir: Path, gap_days: float = 0.0) -> None:
    """Generates comparative publication figures for all 5 TGNN architectures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    models = list(benchmark_results.keys())
    test_aps = [benchmark_results[m]["test_ap"] for m in models]
    test_aucs = [benchmark_results[m]["test_auc"] for m in models]
    grounded_aps = [benchmark_results[m]["grounded_neg_ap"] for m in models]

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    ax.bar(x - w, test_aps, w, label="Test AP (Random Negatives)", color="#386cb0")
    ax.bar(x, test_aucs, w, label="Test ROC-AUC", color="#7fc97f")
    ax.bar(x + w, grounded_aps, w, label="Grounded Negatives AP", color="#f0027f")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("TGNN Paradigm Suitability on Audited Temporal Event Stream", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    f1_path = out_dir / "fig_tgnn_suitability_comparison.png"
    plt.savefig(f1_path)
    plt.close()
    log.info("Saved %s", f1_path)

    pre_aps = [benchmark_results[m]["pre_hiatus_ap"] for m in models]
    post_aps = [benchmark_results[m]["post_hiatus_ap"] for m in models]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.bar(x - 0.18, pre_aps, 0.35, label="Pre-Hiatus", color="#2b5c8f")
    ax.bar(x + 0.18, post_aps, 0.35, label="Post-Hiatus", color="#d95f02")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylabel("Average Precision (AP)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Hiatus Resilience: Pre- vs Post-{int(gap_days)}-Day Gap AP by Architecture", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    f2_path = out_dir / "fig_hiatus_resilience_by_model.png"
    plt.savefig(f2_path)
    plt.close()
    log.info("Saved %s", f2_path)


def generate_suitability_report(results: Dict[str, Any], out_path: Path, cfg: AuditConfig) -> None:
    """Generates markdown suitability report."""
    md = f"""# TGNN Paradigm Suitability Benchmark Report

**Evaluation Schema:** `{cfg.src_col}` -> `{cfg.dst_col}` over `{cfg.time_col}` (Corrected, Leakage-Free Dataset)  
**Evaluated Paradigms:**
1. **TGN / JODIE** (Continuous Memory-Based)
2. **TGAT** (Continuous Memoryless Attention)
3. **DyRep** (Continuous Point-Process Dynamic Graph)
4. **EvolveGCN** (Discrete Snapshot Parameter Evolution)
5. **Static GCN** (Topological Control Baseline)

---

## 1. Summary of Model Suitability Across 5 Dimensions

| Model Architecture | Dynamic Paradigm | Test AP | Test AUC | Grounded Neg AP | Hiatus Drop (Pre->Post) | Permutation Spread (Δτ=0) | Train Time (s) |
|---|---|---|---|---|---|---|---|
"""
    for name, r in results.items():
        paradigm = (
            "CTDG (Memory)" if name == "TGN/JODIE" else
            "CTDG (Attention)" if name == "TGAT" else
            "CTDG (Point-Process)" if name == "DyRep" else
            "DTDG (Snapshot)" if name == "EvolveGCN" else "Static Baseline"
        )
        drop_str = f"{r['hiatus_ap_drop_pct']:+.1f}% ({r['hiatus_ap_drop']:+.3f})"
        md += f"| **{name}** | {paradigm} | {r['test_ap']:.4f} | {r['test_auc']:.4f} | {r['grounded_neg_ap']:.4f} | {drop_str} | {r['permutation_spread']:.4f} | {r['train_time_sec']:.1f}s |\n"

    out_path.write_text(md, encoding="utf-8")
    log.info("Saved markdown report to %s", out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed/corrected"))
    parser.add_argument("--raw_events", type=Path, default=Path("data/processed/plant_pollinator_events.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("reports_and_figures"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--src_col", type=str, default="plant_id")
    parser.add_argument("--dst_col", type=str, default="pollinator_id")
    parser.add_argument("--time_col", type=str, default="tau")
    parser.add_argument("--weight_col", type=str, default="c")
    parser.add_argument("--hiatus_min_gap", type=float, default=180.0)
    args = parser.parse_args()

    cfg = AuditConfig(
        src_col=args.src_col,
        dst_col=args.dst_col,
        time_col=args.time_col,
        weight_col=args.weight_col,
        hiatus_min_gap_days=args.hiatus_min_gap,
    )

    device = torch.device("cpu")
    log.info("Starting TGNN Suitability Benchmark on %s...", args.data_dir)

    events = pd.read_csv(args.raw_events)
    train_clean = pd.read_csv(args.data_dir / "events_train_clean.csv")
    val_clean = pd.read_csv(args.data_dir / "events_val_clean.csv")
    test_clean = pd.read_csv(args.data_dir / "events_test_clean.csv")
    grounded_df = pd.read_csv(args.data_dir / "grounded_structural_negatives.csv")

    src2idx, dst2idx, n_src, n_dst = build_bipartite_vocab(events, cfg)
    n_nodes = n_src + n_dst

    train_enc = encode_bipartite_events(train_clean, src2idx, dst2idx, cfg)
    val_enc = encode_bipartite_events(val_clean, src2idx, dst2idx, cfg)
    test_enc = encode_bipartite_events(test_clean, src2idx, dst2idx, cfg)

    hiatus_info = detect_hiatus_boundary(test_enc, AuditConfig(time_col="tau", hiatus_min_gap_days=args.hiatus_min_gap))
    hiatus_cutoff = hiatus_info["cutoff_tau"]
    gap_days = hiatus_info["gap_days"]
    log.info("Detected largest test gap: %.1f units (cutoff tau=%s)", gap_days, hiatus_cutoff)

    models_to_test = {
        "TGN/JODIE": TGNJodieModel(n_nodes, mem_dim=64, time_dim=16).to(device),
        "TGAT": TGATModel(n_nodes, node_dim=64, time_dim=16, num_neighbors=5).to(device),
        "DyRep": DyRepModel(n_nodes, hidden_dim=64, time_dim=16).to(device),
        "EvolveGCN": EvolveGCNModel(n_nodes, node_dim=64, hidden_dim=64).to(device),
        "Static GCN": StaticGCNModel(n_nodes, node_dim=64, hidden_dim=64).to(device),
    }

    benchmark_results = {}

    for name, model in models_to_test.items():
        log.info("Benchmarking %s (%d epochs)...", name, args.epochs)
        train_time = train_single_model(model, train_enc, n_src, n_dst, device, epochs=args.epochs)
        log.info("%s trained in %.2f seconds.", name, train_time)

        eval_metrics = evaluate_model_on_splits(
            model, val_enc, test_enc, n_src, n_dst, device, hiatus_cutoff_tau=hiatus_cutoff
        )
        perm_spread = evaluate_permutation_invariance(
            model, val_enc, test_enc, n_src, n_dst, device, hiatus_cutoff_tau=hiatus_cutoff
        )
        neg_metrics = evaluate_grounded_negatives(
            model, test_enc, grounded_df, src2idx, dst2idx, device, cfg=cfg
        )

        benchmark_results[name] = {
            **eval_metrics,
            **neg_metrics,
            "permutation_spread": perm_spread,
            "train_time_sec": train_time,
        }
        log.info(
            "%s Results: Test AP=%.4f, Test AUC=%.4f, Grounded Neg AP=%.4f, Hiatus Drop=%.1f%%, Perm Spread=%.4f",
            name,
            eval_metrics["test_ap"],
            eval_metrics["test_auc"],
            neg_metrics["grounded_neg_ap"],
            eval_metrics["hiatus_ap_drop_pct"],
            perm_spread,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "tgnn_suitability_benchmark.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    log.info("Saved JSON results to %s", json_path)

    generate_benchmark_figures(benchmark_results, args.out_dir, gap_days=gap_days)
    generate_suitability_report(benchmark_results, args.out_dir / "TGNN_SUITABILITY_REPORT.md", cfg)
    log.info("Benchmark complete! All artifacts generated in %s", args.out_dir)


if __name__ == "__main__":
    main()
