#!/usr/bin/env python
"""
CLI entry point to execute the full dataset-agnostic TGNN Discrepancy & Integrity Audit
and generate publication-ready figures, tables, and corrected splits.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pp_tgnn.model import TGNNLite
from tgnn_discrepancy.audit_negatives import compare_negative_sampling_tiers
from tgnn_discrepancy.audit_splits import detect_split_boundary_leakage
from tgnn_discrepancy.audit_temporal import (
    evaluate_hiatus_impact,
    evaluate_intraday_permutation_sensitivity,
    measure_temporal_degeneracy,
)
from tgnn_discrepancy.audit_topology import (
    analyze_node_and_edge_turnover,
    evaluate_topological_stratification,
)
from tgnn_discrepancy.audit_weights import (
    analyze_weight_distribution,
    evaluate_weighted_vs_unweighted_training,
)
from tgnn_discrepancy.config import (
    AuditConfig,
    build_bipartite_vocab,
    encode_bipartite_events,
)
from tgnn_discrepancy.corrected_pipeline import build_and_export_corrected_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_tgnn_audit")


def add_audit_config_args(parser: argparse.ArgumentParser) -> None:
    """Register optional schema/audit overrides so the CLI works on any bipartite dataset."""
    parser.add_argument("--src_col", type=str, default="plant_id")
    parser.add_argument("--dst_col", type=str, default="pollinator_id")
    parser.add_argument("--time_col", type=str, default="tau")
    parser.add_argument("--date_col", type=str, default="date")
    parser.add_argument("--weight_col", type=str, default="c")
    parser.add_argument("--site_col", type=str, default="PLOT_ID")
    parser.add_argument("--period_col", type=str, default="YEAR")
    parser.add_argument("--session_col", type=str, default="WATCH")
    parser.add_argument("--raw_src_col", type=str, default="PLTSP_CODE")
    parser.add_argument("--region_col", type=str, default=None)
    parser.add_argument("--region_prefix_len", type=int, default=3)
    parser.add_argument("--hiatus_min_gap", type=float, default=180.0)


def config_from_args(args: argparse.Namespace) -> AuditConfig:
    return AuditConfig(
        src_col=args.src_col,
        dst_col=args.dst_col,
        time_col=args.time_col,
        date_col=args.date_col,
        weight_col=args.weight_col,
        site_col=args.site_col,
        period_col=args.period_col,
        session_col=args.session_col,
        raw_src_col=args.raw_src_col,
        region_col=args.region_col,
        region_prefix_len=args.region_prefix_len if args.region_prefix_len > 0 else None,
        hiatus_min_gap_days=args.hiatus_min_gap,
    )


def generate_figures(results: Dict[str, Any], out_dir: Path) -> None:
    """Generates publication-quality figures representing the core findings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 1: Post-Hiatus Collapse
    hiatus = results["hiatus"]
    gap_days = hiatus["hiatus_duration_days"]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    bars = ax.bar(
        ["Pre-Hiatus", "Post-Hiatus"],
        [hiatus["pre_hiatus_ap"], hiatus["post_hiatus_ap"]],
        color=["#2b5c8f", "#d95f02"],
        width=0.45,
    )
    ax.set_ylabel("Average Precision (AP)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"TGNN Performance Across {gap_days}-Day Hiatus\n(AP Drop: {hiatus['ap_drop_percent']:+.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    f1_path = out_dir / "fig_hiatus_collapse.png"
    plt.savefig(f1_path)
    plt.close()
    log.info("Saved %s", f1_path)

    # Figure 2: Recurrent vs Inductive Link Prediction
    topo = results["topology_eval"]
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=300)
    cats = ["Recurrent Links\n(Seen in Train)", "Semi-Novel Links\n(New Combination)", "Inductive Links\n(Unseen Nodes)"]
    aps = [topo["recurrent_edges"]["ap"], topo["semi_novel_edges"]["ap"], topo["inductive_edges"]["ap"]]
    aucs = [topo["recurrent_edges"]["auc"], topo["semi_novel_edges"]["auc"], topo["inductive_edges"]["auc"]]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, aps, w, label="Average Precision (AP)", color="#386cb0")
    ax.bar(x + w / 2, aucs, w, label="ROC-AUC", color="#7fc97f")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_title("Dynamic Link Prediction Breakdown by Graph Topology", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    f2_path = out_dir / "fig_recurrent_vs_novel.png"
    plt.savefig(f2_path)
    plt.close()
    log.info("Saved %s", f2_path)

    # Figure 3: Negative Sampling Realism Gap
    negs = results["negatives"]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    tiers = ["Tier 1: Uniform Random\n(Global Pool)", "Tier 2: Co-Active\n(Same Region-Period)"]
    vals = [negs["tier1_uniform_random"]["ap"], negs["tier2_seasonal_meadow_active"]["ap"]]
    bars = ax.bar(tiers, vals, color=["#4daf4a", "#e41a1c"], width=0.45)
    ax.set_ylabel("Average Precision (AP)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"The Negative Realism Gap: Random vs Co-Active Negatives\n(AP Drop: -{negs['negative_realism_gap']['ap_drop']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    f3_path = out_dir / "fig_negative_realism.png"
    plt.savefig(f3_path)
    plt.close()
    log.info("Saved %s", f3_path)

    # Figure 4: Intra-day Permutation Sensitivity
    perm = results["permutation"]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    ap_vals = [r["ap"] for r in perm["permutation_runs"] if r["seed"] != "original"]
    ax.boxplot(ap_vals, orientation="vertical", patch_artist=True, boxprops=dict(facecolor="#bcbddc", color="#756bb1"))
    ax.axhline(perm["original_ap"], color="crimson", linestyle="--", linewidth=1.5, label=f"Original File Order ({perm['original_ap']:.3f})")
    ax.set_ylabel("Test AP", fontsize=11, fontweight="bold")
    ax.set_xticklabels(["Same-Timestamp Permuted Streams"], fontsize=10)
    ax.set_title(
        f"Zero-Interval Instability: Test AP Spread across Shuffles\n(Spread = {perm['ap_spread']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend()
    plt.tight_layout()
    f4_path = out_dir / "fig_permutation_variance.png"
    plt.savefig(f4_path)
    plt.close()
    log.info("Saved %s", f4_path)


def generate_markdown_report(results: Dict[str, Any], out_path: Path, cfg: AuditConfig) -> None:
    """Generates the comprehensive discrepancy audit markdown report."""
    deg = results["temporal_degeneracy"]
    leakage = results["split_leakage"]
    hiatus = results["hiatus"]
    turnover = results["node_turnover"]
    topo = results["topology_eval"]
    negs = results["negatives"]
    weights = results["weight_analysis"]
    loss_cmp = results["weighted_loss_cmp"]

    tv_dates = leakage["train_val_boundary"]["shared_dates"]
    vt_dates = leakage["val_test_boundary"]["shared_dates"]

    md = f"""# Preprocessed Data Discrepancies & TGNN Applicability Report

**Schema Audited:** `{cfg.src_col}` -> `{cfg.dst_col}` over `{cfg.time_col}` (weight `{cfg.weight_col}`)

---

## 1. Executive Summary of Core Findings

| Discrepancy Dimension | Empirical Finding | TGNN Failure Mode | Severity |
|---|---|---|---|
| **D1: Zero-Interval Collapse** | **{deg['zero_delta_tau_fraction']*100:.2f}%** of transitions have $\\Delta \\tau = 0$ ({deg['n_unique_tau_days']} unique timestamps, max {deg['max_events_on_single_day']} events/timestamp) | Time encoding $\\cos(\\omega \\Delta t)$ collapses; shuffling same-timestamp order swings test AP by **{results['permutation']['ap_spread']:.3f}** | **High** |
| **D2: Split Boundary Leakage** | Boundary collisions: Train/Val {tv_dates} (**{leakage['train_val_boundary']['shared_pair_count']} shared pairs**); Val/Test {vt_dates} (**{leakage['val_test_boundary']['shared_pair_count']} shared pairs**) | Memory updated in earlier split and evaluated on same timestamp with $\\Delta t = 0$; breaks data independence | **Critical** |
| **D3: Sampling Hiatus Collapse** | {hiatus['hiatus_duration_days']}-unit gap detected (`{hiatus['hiatus_detection_mode']}`) | Test AP moves from **{hiatus['pre_hiatus_ap']:.3f}** (pre-hiatus) to **{hiatus['post_hiatus_ap']:.3f}** (post-hiatus) — **{hiatus['ap_drop_percent']:.1f}% drop** | **Critical** |
| **D4: Inductive Turnover Breakdown** | **{turnover['test']['unseen_polls_pct']:.1f}%** of test `{cfg.dst_col}` nodes unseen in training; **{turnover['test']['inductive_events_pct']:.1f}%** of test events inductive | Recurrent pairs achieve **{topo['recurrent_edges']['ap']:.3f} AP**, while inductive pairs drop to **{topo['inductive_edges']['ap']:.3f} AP** | **High** |
| **D5: Negative Realism Gap** | Evaluating against co-active `{cfg.dst_col}` nodes in same region-period vs global random sampling | AP drops from **{negs['tier1_uniform_random']['ap']:.3f}** to **{negs['tier2_seasonal_meadow_active']['ap']:.3f}** (-{negs['negative_realism_gap']['ap_drop']:.3f}) | **High** |
| **D6: Weight-Loss Disconnect** | `{cfg.weight_col}` skewed (median {weights['c_summary']['median']:.3f}, {weights['c_summary']['fraction_below_0_01']*100:.1f}% < 0.01) | Baseline uses unweighted BCE, treating low-confidence noise identically to verified interactions | **Medium** |

---

## 2. In-Depth Technical Evidence

### Discrepancy 1: Timestamp Degeneracy & Permutation Variance
- **Unique Active Timestamps:** {deg['n_unique_tau_days']}
- **Mean Events per Active Timestamp:** {deg['mean_events_per_active_day']:.1f} (Max: {deg['max_events_on_single_day']})
- **Zero $\\Delta \\tau$ Fraction:** {deg['zero_delta_tau_fraction']*100:.2f}%
- **Permutation Spread:** Test AP ranges from {results['permutation']['ap_min']:.4f} to {results['permutation']['ap_max']:.4f} (spread = {results['permutation']['ap_spread']:.4f}).

### Discrepancy 2: Split Boundary Data Leakage
- **Train/Val Boundary ({tv_dates}):** Train events = {leakage['train_val_boundary']['train_events_on_shared_dates']}, Val events = {leakage['train_val_boundary']['val_events_on_shared_dates']}, Shared pairs = **{leakage['train_val_boundary']['shared_pair_count']}**
- **Val/Test Boundary ({vt_dates}):** Val events = {leakage['val_test_boundary']['val_events_on_shared_dates']}, Test events = {leakage['val_test_boundary']['test_events_on_shared_dates']}, Shared pairs = **{leakage['val_test_boundary']['shared_pair_count']}**

### Discrepancy 3: Post-Hiatus Model Collapse ({hiatus['hiatus_duration_days']}-unit Gap)
- **Pre-Hiatus Test ({hiatus['pre_hiatus_n_events']} events):** AP = {hiatus['pre_hiatus_ap']:.4f}, AUC = {hiatus['pre_hiatus_auc']:.4f}
- **Post-Hiatus Test ({hiatus['post_hiatus_n_events']} events):** AP = {hiatus['post_hiatus_ap']:.4f}, AUC = {hiatus['post_hiatus_auc']:.4f}
- **Degradation:** AP drop = {hiatus['ap_drop_absolute']:.4f} ({hiatus['ap_drop_percent']:.1f}%), AUC drop = {hiatus['auc_drop_absolute']:.4f} ({hiatus['auc_drop_percent']:.1f}%).

### Discrepancy 4: Graph Topology & Inductive Generalization
- **Recurrent pairs:** {turnover['test']['recurrent_events']} ({turnover['test']['recurrent_events_pct']:.1f}%) -> AP: **{topo['recurrent_edges']['ap']:.4f}**, AUC: **{topo['recurrent_edges']['auc']:.4f}**
- **Semi-novel pairs:** {turnover['test']['semi_novel_events']} ({turnover['test']['semi_novel_events_pct']:.1f}%) -> AP: **{topo['semi_novel_edges']['ap']:.4f}**, AUC: **{topo['semi_novel_edges']['auc']:.4f}**
- **Inductive pairs:** {turnover['test']['inductive_events']} ({turnover['test']['inductive_events_pct']:.1f}%) -> AP: **{topo['inductive_edges']['ap']:.4f}**, AUC: **{topo['inductive_edges']['auc']:.4f}**

### Discrepancy 5: Negative Realism Gap (3-Tier Evaluation)
- **Tier 1 (Uniform Random Negatives):** AP = {negs['tier1_uniform_random']['ap']:.4f}, AUC = {negs['tier1_uniform_random']['auc']:.4f}
- **Tier 2 (Co-Active Region-Period):** AP = {negs['tier2_seasonal_meadow_active']['ap']:.4f}, AUC = {negs['tier2_seasonal_meadow_active']['auc']:.4f}
- **Realism Gap:** AP drop = **{negs['negative_realism_gap']['ap_drop']:.4f}**, AUC drop = **{negs['negative_realism_gap']['auc_drop']:.4f}**

### Discrepancy 6: Confidence-Weighted vs Unweighted BCE
- **Unweighted BCE Test AP:** {loss_cmp['unweighted_bce']['test_ap']:.4f} (Loss: {loss_cmp['unweighted_bce']['test_loss']:.4f})
- **Confidence-Weighted BCE Test AP:** {loss_cmp['confidence_weighted_bce']['test_ap']:.4f} (Loss: {loss_cmp['confidence_weighted_bce']['test_loss']:.4f})
- **AP Delta:** {loss_cmp['ap_delta']:+.4f}
"""
    out_path.write_text(md, encoding="utf-8")
    log.info("Saved markdown report to %s", out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out_dir", type=Path, default=Path("reports_and_figures"))
    parser.add_argument("--events_file", type=str, default="plant_pollinator_events.csv")
    parser.add_argument("--context_file", type=str, default="flw_conf.csv")
    parser.add_argument("--negatives_file", type=str, default="plant_pollinator_negative_events.csv")
    parser.add_argument("--epochs", type=int, default=2)
    add_audit_config_args(parser)
    args = parser.parse_args()

    cfg = config_from_args(args)
    device = torch.device("cpu")
    log.info("Running TGNN Discrepancy & Integrity Audit on %s...", args.processed_dir)

    events = pd.read_csv(args.processed_dir / args.events_file)
    train = pd.read_csv(args.processed_dir / "events_train.csv")
    val = pd.read_csv(args.processed_dir / "events_val.csv")
    test = pd.read_csv(args.processed_dir / "events_test.csv")
    context_conf = pd.read_csv(args.processed_dir / args.context_file)
    negs = pd.read_csv(args.processed_dir / args.negatives_file)

    src2idx, dst2idx, n_src, n_dst = build_bipartite_vocab(events, cfg)
    n_nodes = n_src + n_dst

    deg_res = measure_temporal_degeneracy(events, cfg=cfg)
    leakage_res = detect_split_boundary_leakage(train, val, test, cfg=cfg)
    turnover_res = analyze_node_and_edge_turnover(train, val, test, cfg=cfg)
    weight_res = analyze_weight_distribution(events, cfg=cfg)

    model_path = args.processed_dir / "tgnn_lite_state_dict.pt"
    model = TGNNLite(n_nodes, mem_dim=64, time_dim=16).to(device)
    if model_path.exists():
        log.info("Loading existing trained weights from %s", model_path)
        model.load_state_dict(torch.load(model_path, weights_only=True))
    else:
        log.info("Model weights not found; training baseline for %d epochs...", args.epochs)
        from pp_tgnn.train import run_epoch
        train_enc = encode_bipartite_events(train, src2idx, dst2idx, cfg)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(args.epochs):
            run_epoch(model, train_enc, n_src, n_dst, device, opt=opt)

    perm_res = evaluate_intraday_permutation_sensitivity(
        model, train, val, test, src2idx, dst2idx, device, cfg=cfg
    )
    hiatus_res = evaluate_hiatus_impact(
        model, train, val, test, src2idx, dst2idx, device, cfg=cfg
    )
    topo_eval_res = evaluate_topological_stratification(
        model, train, val, test, src2idx, dst2idx, device, cfg=cfg
    )
    neg_res = compare_negative_sampling_tiers(
        model, train, val, test, context_conf, negs, src2idx, dst2idx, device, cfg=cfg
    )
    loss_cmp_res = evaluate_weighted_vs_unweighted_training(
        train, val, test, src2idx, dst2idx, device, epochs=args.epochs, cfg=cfg
    )

    corrected_info = build_and_export_corrected_dataset(
        args.processed_dir / args.events_file,
        args.processed_dir / args.context_file,
        args.processed_dir / args.negatives_file,
        args.processed_dir / "corrected",
        cfg=cfg,
    )

    all_results = {
        "temporal_degeneracy": deg_res,
        "split_leakage": leakage_res,
        "node_turnover": turnover_res,
        "weight_analysis": weight_res,
        "permutation": perm_res,
        "hiatus": hiatus_res,
        "topology_eval": topo_eval_res,
        "negatives": neg_res,
        "weighted_loss_cmp": loss_cmp_res,
        "corrected_dataset": corrected_info,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "tgnn_discrepancy_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    log.info("Saved JSON report to %s", json_path)

    generate_figures(all_results, args.out_dir)
    generate_markdown_report(all_results, args.out_dir / "TGNN_DISCREPANCY_REPORT.md", cfg)
    log.info("Audit complete! Artifacts generated in %s", args.out_dir)


if __name__ == "__main__":
    main()
