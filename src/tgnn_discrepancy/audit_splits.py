"""
Audit train/val/test chronological partition boundaries for intra-day event splitting,
identical-pair leakage, and generate strictly leakage-free timestamp-boundary splits.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Set, Tuple

import numpy as np
import pandas as pd

from .config import AuditConfig

log = logging.getLogger("tgnn_discrepancy.splits")


def detect_split_boundary_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, Any]:
    """Detects timestamp/date collisions and active interaction pair leakage across boundaries."""
    tcol = cfg.time_col
    dcol = cfg.date_col if cfg.date_col in train_df.columns else tcol
    scol = cfg.src_col
    pcol = cfg.dst_col

    train_dates = set(train_df[dcol])
    val_dates = set(val_df[dcol])
    test_dates = set(test_df[dcol])

    train_val_shared_dates = sorted(list(train_dates.intersection(val_dates)))
    val_test_shared_dates = sorted(list(val_dates.intersection(test_dates)))

    train_tau_max = int(train_df[tcol].max())
    val_tau_min = int(val_df[tcol].min())
    val_tau_max = int(val_df[tcol].max())
    test_tau_min = int(test_df[tcol].min())

    # Check pair overlap on shared dates/timestamps
    tv_leakage_pairs: Set[Tuple[Any, Any]] = set()
    tv_events_train = 0
    tv_events_val = 0
    if train_val_shared_dates:
        t_sub = train_df[train_df[dcol].isin(train_val_shared_dates)]
        v_sub = val_df[val_df[dcol].isin(train_val_shared_dates)]
        tv_events_train = len(t_sub)
        tv_events_val = len(v_sub)
        pairs_t = set(zip(t_sub[scol], t_sub[pcol]))
        pairs_v = set(zip(v_sub[scol], v_sub[pcol]))
        tv_leakage_pairs = pairs_t.intersection(pairs_v)

    vt_leakage_pairs: Set[Tuple[Any, Any]] = set()
    vt_events_val = 0
    vt_events_test = 0
    if val_test_shared_dates:
        v_sub = val_df[val_df[dcol].isin(val_test_shared_dates)]
        t_sub = test_df[test_df[dcol].isin(val_test_shared_dates)]
        vt_events_val = len(v_sub)
        vt_events_test = len(t_sub)
        pairs_v = set(zip(v_sub[scol], v_sub[pcol]))
        pairs_t = set(zip(t_sub[scol], t_sub[pcol]))
        vt_leakage_pairs = pairs_v.intersection(pairs_t)

    has_leakage = bool(len(train_val_shared_dates) > 0 or len(val_test_shared_dates) > 0)

    return {
        "has_leakage": has_leakage,
        "train_tau_range": [int(train_df[tcol].min()), train_tau_max],
        "val_tau_range": [val_tau_min, val_tau_max],
        "test_tau_range": [test_tau_min, int(test_df[tcol].max())],
        "train_val_boundary": {
            "date_collision": len(train_val_shared_dates) > 0,
            "shared_dates": [str(x) for x in train_val_shared_dates],
            "train_tau_max": train_tau_max,
            "val_tau_min": val_tau_min,
            "train_events_on_shared_dates": tv_events_train,
            "val_events_on_shared_dates": tv_events_val,
            "shared_pair_count": len(tv_leakage_pairs),
            "sample_shared_pairs": [f"{p}->{q}" for p, q in list(tv_leakage_pairs)[:10]],
        },
        "val_test_boundary": {
            "date_collision": len(val_test_shared_dates) > 0,
            "shared_dates": [str(x) for x in val_test_shared_dates],
            "val_tau_max": val_tau_max,
            "test_tau_min": test_tau_min,
            "val_events_on_shared_dates": vt_events_val,
            "test_events_on_shared_dates": vt_events_test,
            "shared_pair_count": len(vt_leakage_pairs),
            "sample_shared_pairs": [f"{p}->{q}" for p, q in list(vt_leakage_pairs)[:10]],
        },
    }


def generate_leakage_free_splits(
    events_df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    cfg: AuditConfig = AuditConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Partitions events by whole timestamps/calendar dates so that tau_train < tau_val < tau_test strictly.

    Guarantees that no unique timestamp (calendar day) is split across partitions,
    eliminating intra-day leakage for any continuous-time bipartite dataset.
    """
    tcol = cfg.time_col
    has_date = cfg.date_col in events_df.columns
    sort_cols = [tcol, cfg.date_col] if has_date else [tcol]
    group_cols = [tcol, cfg.date_col] if has_date else [tcol]

    df = events_df.sort_values(sort_cols).reset_index(drop=True)
    total_events = len(df)
    target_train_n = int(round(total_events * train_frac))
    target_val_n = int(round(total_events * val_frac))

    # Daily / per-timestamp event counts sorted chronologically
    daily = (
        df.groupby(group_cols)
        .size()
        .reset_index(name="count")
        .sort_values(tcol)
        .reset_index(drop=True)
    )
    daily["cum_count"] = daily["count"].cumsum()
    n_days = len(daily)
    if n_days < 3:
        raise ValueError(f"Need at least 3 distinct timestamps/dates to split train/val/test, got {n_days}")

    # Find cutoff for train (must leave at least 1 timestamp for val and 1 for test)
    candidate_train_indices = np.arange(0, n_days - 2)
    diffs_train = (daily.loc[candidate_train_indices, "cum_count"] - target_train_n).abs()
    best_train_idx = int(candidate_train_indices[diffs_train.argmin()])
    train_cutoff_tau = daily.loc[best_train_idx, tcol]

    # Find cutoff for val (must leave at least 1 timestamp for test)
    target_train_val_n = target_train_n + target_val_n
    candidate_val_indices = np.arange(best_train_idx + 1, n_days - 1)
    diffs_val = (daily.loc[candidate_val_indices, "cum_count"] - target_train_val_n).abs()
    best_val_idx = int(candidate_val_indices[diffs_val.argmin()])
    val_cutoff_tau = daily.loc[best_val_idx, tcol]

    train_mask = df[tcol] <= train_cutoff_tau
    val_mask = (df[tcol] > train_cutoff_tau) & (df[tcol] <= val_cutoff_tau)
    test_mask = df[tcol] > val_cutoff_tau

    train_clean = df[train_mask].reset_index(drop=True)
    val_clean = df[val_mask].reset_index(drop=True)
    test_clean = df[test_mask].reset_index(drop=True)

    # Verification: assert strict inequality
    assert train_clean[tcol].max() < val_clean[tcol].min(), "Train/val strict separation failed!"
    assert val_clean[tcol].max() < test_clean[tcol].min(), "Val/test strict separation failed!"

    dcol = cfg.date_col if has_date else tcol
    split_info = {
        "train_n": len(train_clean),
        "train_pct": len(train_clean) / total_events,
        "train_date_range": [str(train_clean[dcol].min()), str(train_clean[dcol].max())],
        "train_tau_max": int(train_clean[tcol].max()),
        "val_n": len(val_clean),
        "val_pct": len(val_clean) / total_events,
        "val_date_range": [str(val_clean[dcol].min()), str(val_clean[dcol].max())],
        "val_tau_min": int(val_clean[tcol].min()),
        "val_tau_max": int(val_clean[tcol].max()),
        "test_n": len(test_clean),
        "test_pct": len(test_clean) / total_events,
        "test_date_range": [str(test_clean[dcol].min()), str(test_clean[dcol].max())],
        "test_tau_min": int(test_clean[tcol].min()),
    }

    return train_clean, val_clean, test_clean, split_info
