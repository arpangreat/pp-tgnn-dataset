"""
Audit temporal dynamics, timestamp degeneracy (delta_tau = 0),
intra-day permutation sensitivity, and sampling hiatus impact.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pp_tgnn.model import TGNNLite
from pp_tgnn.train import negative_sample

from .config import AuditConfig, encode_bipartite_events

log = logging.getLogger("tgnn_discrepancy.temporal")


def detect_hiatus_boundary(
    df: pd.DataFrame,
    cfg: AuditConfig = AuditConfig(),
    min_gap_days: Optional[float] = None,
) -> Dict[str, Any]:
    """Auto-detects the largest unobserved temporal gap along `cfg.time_col`."""
    threshold = cfg.hiatus_min_gap_days if min_gap_days is None else min_gap_days
    unique_taus = np.sort(df[cfg.time_col].dropna().unique())
    if len(unique_taus) < 2:
        return {
            "hiatus_detected": False,
            "gap_days": 0.0,
            "cutoff_tau": None,
            "post_start_tau": None,
        }

    diffs = np.diff(unique_taus)
    max_idx = int(np.argmax(diffs))
    max_gap = float(diffs[max_idx])
    cutoff_tau = float(unique_taus[max_idx])
    post_start_tau = float(unique_taus[max_idx + 1])

    return {
        "hiatus_detected": bool(max_gap >= threshold),
        "gap_days": max_gap,
        "cutoff_tau": cutoff_tau,
        "post_start_tau": post_start_tau,
    }


def measure_temporal_degeneracy(
    events_df: pd.DataFrame, cfg: AuditConfig = AuditConfig()
) -> Dict[str, Any]:
    """Quantifies zero-interval timestamp collapse (events sharing identical time_col)."""
    tcol = cfg.time_col
    df = events_df.sort_values(tcol).reset_index(drop=True)
    n_events = len(df)
    unique_tau = df[tcol].nunique()
    tau_counts = df[tcol].value_counts()

    delta_tau = df[tcol].diff().fillna(0)
    zero_dt_count = int((delta_tau == 0).sum())
    zero_dt_frac = float(zero_dt_count / max(n_events, 1))

    return {
        "n_events": n_events,
        "n_unique_tau_days": unique_tau,
        "mean_events_per_active_day": float(n_events / max(unique_tau, 1)),
        "median_events_per_active_day": float(tau_counts.median()) if len(tau_counts) else 0.0,
        "max_events_on_single_day": int(tau_counts.max()) if len(tau_counts) else 0,
        "zero_delta_tau_events": zero_dt_count,
        "zero_delta_tau_fraction": zero_dt_frac,
        "inter_arrival_days_quantiles": {
            "25%": float(delta_tau.quantile(0.25)),
            "50%": float(delta_tau.quantile(0.50)),
            "75%": float(delta_tau.quantile(0.75)),
            "90%": float(delta_tau.quantile(0.90)),
            "99%": float(delta_tau.quantile(0.99)),
            "max": float(delta_tau.max()),
        },
    }


def evaluate_intraday_permutation_sensitivity(
    model: TGNNLite,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    src2idx: Dict[Any, int],
    dst2idx: Dict[Any, int],
    device: torch.device,
    seeds: Optional[List[int]] = None,
    batch_size: int = 200,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, Any]:
    """Tests TGNN stability under permutations of events sharing the exact same timestamp."""
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999]

    n_src = len(src2idx)
    n_dst = len(dst2idx)

    train_enc = encode_bipartite_events(train_df, src2idx, dst2idx, cfg)
    val_enc = encode_bipartite_events(val_df, src2idx, dst2idx, cfg)
    test_enc = encode_bipartite_events(test_df, src2idx, dst2idx, cfg)

    def _eval_sequence(eval_df: pd.DataFrame) -> Tuple[float, float]:
        model.reset_memory()
        with torch.no_grad():
            for df in [train_enc, val_enc]:
                for start in range(0, len(df), batch_size):
                    b = df.iloc[start : start + batch_size]
                    model.update(
                        torch.tensor(b["u"].values, dtype=torch.long, device=device),
                        torch.tensor(b["v"].values, dtype=torch.long, device=device),
                        torch.tensor(b["tau"].values, dtype=torch.float, device=device),
                        torch.tensor(b["c"].values, dtype=torch.float, device=device),
                    )

            all_scores, all_labels = [], []
            for start in range(0, len(eval_df), batch_size):
                b = eval_df.iloc[start : start + batch_size]
                u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
                v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
                t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
                c = torch.tensor(b["c"].values, dtype=torch.float, device=device)

                neg_v = negative_sample(u, n_src, n_dst, device)
                pos_s = torch.sigmoid(model.score(u, v, t)).cpu().numpy()
                neg_s = torch.sigmoid(model.score(u, neg_v, t)).cpu().numpy()

                all_scores.extend(pos_s)
                all_scores.extend(neg_s)
                all_labels.extend([1.0] * len(pos_s))
                all_labels.extend([0.0] * len(neg_s))

                model.update(u, v, t, c)

        ap = float(average_precision_score(all_labels, all_scores))
        auc = float(roc_auc_score(all_labels, all_scores))
        return ap, auc

    orig_ap, orig_auc = _eval_sequence(test_enc)
    results = [{"seed": "original", "ap": orig_ap, "auc": orig_auc}]

    perm_aps, perm_aucs = [], []
    for s in seeds:
        shuffled_test = (
            test_enc.sample(frac=1.0, random_state=s)
            .sort_values("tau", kind="stable")
            .reset_index(drop=True)
        )
        s_ap, s_auc = _eval_sequence(shuffled_test)
        results.append({"seed": s, "ap": s_ap, "auc": s_auc})
        perm_aps.append(s_ap)
        perm_aucs.append(s_auc)

    ap_range = max(perm_aps) - min(perm_aps)
    auc_range = max(perm_aucs) - min(perm_aucs)

    return {
        "original_ap": orig_ap,
        "original_auc": orig_auc,
        "permutation_runs": results,
        "ap_mean": float(np.mean(perm_aps)),
        "ap_std": float(np.std(perm_aps)),
        "ap_min": float(min(perm_aps)),
        "ap_max": float(max(perm_aps)),
        "ap_spread": float(ap_range),
        "auc_mean": float(np.mean(perm_aucs)),
        "auc_std": float(np.std(perm_aucs)),
        "auc_spread": float(auc_range),
    }


def evaluate_hiatus_impact(
    model: TGNNLite,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    src2idx: Dict[Any, int],
    dst2idx: Dict[Any, int],
    device: torch.device,
    hiatus_years: Optional[Tuple[int, int]] = None,
    batch_size: int = 200,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, Any]:
    """Measures TGNN performance collapse across an unobserved sampling hiatus.

    If `hiatus_years` is omitted (None), auto-detects the largest temporal gap
    along `cfg.time_col` in `test_df` without assuming calendar years or `YEAR`.
    """
    n_src = len(src2idx)
    n_dst = len(dst2idx)
    tcol = cfg.time_col
    pcol = cfg.period_col

    train_enc = encode_bipartite_events(train_df, src2idx, dst2idx, cfg)
    val_enc = encode_bipartite_events(val_df, src2idx, dst2idx, cfg)
    test_enc = encode_bipartite_events(test_df, src2idx, dst2idx, cfg).sort_values("tau").reset_index(drop=True)

    # Determine pre- vs post-hiatus mask in test_enc
    use_year_split = hiatus_years is not None and pcol in test_enc.columns
    hiatus_info = detect_hiatus_boundary(test_df, cfg)

    if use_year_split:
        is_pre_mask = test_enc[pcol].values < min(hiatus_years)
        is_post_mask = test_enc[pcol].values > max(hiatus_years)
        cutoff_tau = None
    elif hiatus_info["cutoff_tau"] is not None:
        cutoff_tau = hiatus_info["cutoff_tau"]
        is_pre_mask = test_enc["tau"].values <= cutoff_tau
        is_post_mask = test_enc["tau"].values > cutoff_tau
    else:
        is_pre_mask = np.ones(len(test_enc), dtype=bool)
        is_post_mask = np.zeros(len(test_enc), dtype=bool)
        cutoff_tau = None

    # Warm up memory
    model.reset_memory()
    with torch.no_grad():
        for df in [train_enc, val_enc]:
            for start in range(0, len(df), batch_size):
                b = df.iloc[start : start + batch_size]
                model.update(
                    torch.tensor(b["u"].values, dtype=torch.long, device=device),
                    torch.tensor(b["v"].values, dtype=torch.long, device=device),
                    torch.tensor(b["tau"].values, dtype=torch.float, device=device),
                    torch.tensor(b["c"].values, dtype=torch.float, device=device),
                )

        pre_scores, pre_labels = [], []
        post_scores, post_labels = [], []

        for start in range(0, len(test_enc), batch_size):
            end = min(start + batch_size, len(test_enc))
            b = test_enc.iloc[start:end]
            u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
            v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
            t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
            c = torch.tensor(b["c"].values, dtype=torch.float, device=device)

            neg_v = negative_sample(u, n_src, n_dst, device)
            pos_s = torch.sigmoid(model.score(u, v, t)).cpu().numpy()
            neg_s = torch.sigmoid(model.score(u, neg_v, t)).cpu().numpy()

            pre_slice = is_pre_mask[start:end]
            post_slice = is_post_mask[start:end]
            for i in range(len(u)):
                if pre_slice[i]:
                    pre_scores.extend([pos_s[i], neg_s[i]])
                    pre_labels.extend([1.0, 0.0])
                elif post_slice[i]:
                    post_scores.extend([pos_s[i], neg_s[i]])
                    post_labels.extend([1.0, 0.0])

            model.update(u, v, t, c)

    pre_ap = float(average_precision_score(pre_labels, pre_scores)) if pre_labels else 0.0
    pre_auc = float(roc_auc_score(pre_labels, pre_scores)) if pre_labels else 0.0
    post_ap = float(average_precision_score(post_labels, post_scores)) if post_labels else 0.0
    post_auc = float(roc_auc_score(post_labels, post_scores)) if post_labels else 0.0

    pre_sub = test_enc[is_pre_mask]
    post_sub = test_enc[is_post_mask]
    gap_days = (
        int(post_sub["tau"].min() - pre_sub["tau"].max())
        if len(pre_sub) > 0 and len(post_sub) > 0
        else 0
    )

    test_periods = (
        sorted([int(x) for x in test_df[pcol].unique()])
        if pcol in test_df.columns
        else []
    )

    return {
        "hiatus_detection_mode": "explicit_years" if use_year_split else "auto_tau_gap",
        "hiatus_detected": bool(hiatus_info["hiatus_detected"] or use_year_split),
        "hiatus_cutoff_tau": cutoff_tau,
        "test_years_present": test_periods,
        "hiatus_duration_days": gap_days,
        "pre_hiatus_n_events": len(pre_sub),
        "post_hiatus_n_events": len(post_sub),
        "pre_hiatus_ap": pre_ap,
        "pre_hiatus_auc": pre_auc,
        "post_hiatus_ap": post_ap,
        "post_hiatus_auc": post_auc,
        "ap_drop_absolute": pre_ap - post_ap,
        "ap_drop_percent": ((pre_ap - post_ap) / max(pre_ap, 1e-6)) * 100.0,
        "auc_drop_absolute": pre_auc - post_auc,
        "auc_drop_percent": ((pre_auc - post_auc) / max(pre_auc, 1e-6)) * 100.0,
    }
