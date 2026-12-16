"""
Audit negative sampling protocols: implement the 3-Tier Negative Evaluation Protocol
(Uniform Random vs Spatiotemporal Co-Active vs Grounded Structural Negatives).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pp_tgnn.model import TGNNLite
from pp_tgnn.train import negative_sample

from .config import AuditConfig, encode_bipartite_events, extract_region_series

log = logging.getLogger("tgnn_discrepancy.negatives")


def build_region_period_pool(
    events_df: pd.DataFrame,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[Tuple[Any, Any], List[Any]]:
    """Builds a lookup table of destination nodes active within each (region, period)."""
    df = events_df.copy()
    df["_region"] = extract_region_series(df, cfg)
    pcol = cfg.period_col
    if pcol not in df.columns:
        df["_period"] = "ALL"
        pcol_eff = "_period"
    else:
        pcol_eff = pcol
    grouped = df.groupby(["_region", pcol_eff])[cfg.dst_col].unique().to_dict()
    return {k: list(v) for k, v in grouped.items()}


def build_meadow_seasonal_pollinator_pool(
    events_df: pd.DataFrame,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[Tuple[Any, Any], List[Any]]:
    """Backward-compatible alias for `build_region_period_pool`."""
    return build_region_period_pool(events_df, cfg=cfg)


def materialize_grounded_structural_negatives(
    negative_events_df: pd.DataFrame,
    context_conf_df: pd.DataFrame,
    events_df: pd.DataFrame,
    max_samples_per_session: int = 5,
    seed: int = 42,
    cfg: AuditConfig = AuditConfig(),
) -> pd.DataFrame:
    """Grounds empty watch/survey sessions into concrete candidate negative edges.

    Pairs available source entities present at that site/session (from `context_conf_df`)
    with destination entities co-active in that region-period that did not interact.
    """
    rng = np.random.default_rng(seed)

    site_col = cfg.site_col
    period_col = cfg.period_col
    session_col = cfg.session_col
    dcol = cfg.date_col if cfg.date_col in negative_events_df.columns else cfg.time_col
    src_in_ctx = cfg.raw_src_col if cfg.raw_src_col in context_conf_df.columns else cfg.src_col

    join_keys = [c for c in [site_col, period_col, session_col] if c in negative_events_df.columns and c in context_conf_df.columns]
    if not join_keys:
        log.warning("No shared session keys found between negative_events_df and context_conf_df.")
        return pd.DataFrame(columns=[dcol, cfg.src_col, cfg.dst_col])

    ctx = context_conf_df[join_keys + [src_in_ctx]].drop_duplicates()
    ctx = ctx.rename(columns={src_in_ctx: cfg.src_col})

    neg_cols = join_keys + ([dcol] if dcol in negative_events_df.columns else [])
    neg_sessions = negative_events_df[neg_cols].drop_duplicates()

    joined = pd.merge(neg_sessions, ctx, on=join_keys, how="inner")
    if len(joined) == 0:
        log.warning("No context records matched negative sessions; returning empty candidate table.")
        return pd.DataFrame(columns=[dcol, cfg.src_col, cfg.dst_col] + join_keys)

    joined["_region"] = extract_region_series(joined, cfg)
    active_pool = build_region_period_pool(events_df, cfg=cfg)
    has_period = period_col in joined.columns and period_col in events_df.columns
    if has_period:
        period_pool = events_df.groupby(period_col)[cfg.dst_col].unique().to_dict()
    else:
        period_pool = {}
    global_pool = events_df[cfg.dst_col].unique().tolist()

    grounded_rows = []
    for _, row in joined.iterrows():
        p_val = row[period_col] if has_period else "ALL"
        cands = active_pool.get((row["_region"], p_val), [])
        if not cands and has_period:
            cands = list(period_pool.get(p_val, []))
        if not cands:
            cands = global_pool
        if not cands:
            continue

        sample_size = min(max_samples_per_session, len(cands))
        chosen_dsts = rng.choice(cands, size=sample_size, replace=False)
        for dst_val in chosen_dsts:
            rec = {
                cfg.src_col: row[cfg.src_col],
                cfg.dst_col: dst_val,
            }
            if dcol in row:
                rec[dcol] = row[dcol]
            for jk in join_keys:
                rec[jk] = row[jk]
            grounded_rows.append(rec)

    res = pd.DataFrame(grounded_rows).drop_duplicates()
    log.info("Materialized %d grounded structural negative candidate edges.", len(res))
    return res


def compare_negative_sampling_tiers(
    model: TGNNLite,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    context_conf_df: pd.DataFrame,
    negative_events_df: pd.DataFrame,
    src2idx: Dict[Any, int],
    dst2idx: Dict[Any, int],
    device: torch.device,
    seed: int = 42,
    batch_size: int = 200,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, Any]:
    """Evaluates link prediction under Tier 1 (Uniform Random), Tier 2 (Co-Active Region-Period),
    and Tier 3 (Grounded Structural Absences).
    """
    rng = np.random.default_rng(seed)
    n_src = len(src2idx)
    n_dst = len(dst2idx)
    pcol = cfg.period_col

    train_enc = encode_bipartite_events(train_df, src2idx, dst2idx, cfg)
    val_enc = encode_bipartite_events(val_df, src2idx, dst2idx, cfg)
    test_enc = encode_bipartite_events(test_df, src2idx, dst2idx, cfg).sort_values("tau").reset_index(drop=True)

    test_enc["_region"] = extract_region_series(test_enc, cfg)
    all_events = pd.concat([train_df, val_df, test_df], ignore_index=True)
    active_pool = build_region_period_pool(all_events, cfg=cfg)
    has_period = pcol in test_enc.columns and pcol in all_events.columns
    period_dst_pool = (
        all_events.groupby(pcol)[cfg.dst_col].unique().to_dict() if has_period else {}
    )

    # Replay memory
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

        tier1_scores, tier2_scores = [], []
        pos_scores_all = []

        for start in range(0, len(test_enc), batch_size):
            b = test_enc.iloc[start : start + batch_size]
            u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
            v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
            t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
            c = torch.tensor(b["c"].values, dtype=torch.float, device=device)

            # Tier 1: Uniform Random Negatives
            neg_v_tier1 = negative_sample(u, n_src, n_dst, device)

            # Tier 2: Co-Active Region-Period Negatives
            neg_v_tier2_list = []
            for _, r in b.iterrows():
                p_val = r[pcol] if has_period else "ALL"
                cands = [dst2idx[d] for d in active_pool.get((r["_region"], p_val), []) if d in dst2idx]
                if not cands and has_period:
                    cands = [dst2idx[d] for d in period_dst_pool.get(p_val, []) if d in dst2idx]
                if not cands:
                    cands = list(range(n_src, n_src + n_dst))
                neg_v_tier2_list.append(rng.choice(cands))
            neg_v_tier2 = torch.tensor(neg_v_tier2_list, dtype=torch.long, device=device)

            pos_s = torch.sigmoid(model.score(u, v, t)).cpu().numpy()
            neg_s1 = torch.sigmoid(model.score(u, neg_v_tier1, t)).cpu().numpy()
            neg_s2 = torch.sigmoid(model.score(u, neg_v_tier2, t)).cpu().numpy()

            pos_scores_all.extend(pos_s)
            tier1_scores.extend(neg_s1)
            tier2_scores.extend(neg_s2)

            model.update(u, v, t, c)

    labels = np.concatenate([np.ones(len(pos_scores_all)), np.zeros(len(pos_scores_all))])
    t1_all = np.concatenate([pos_scores_all, tier1_scores])
    t2_all = np.concatenate([pos_scores_all, tier2_scores])

    t1_ap = float(average_precision_score(labels, t1_all))
    t1_auc = float(roc_auc_score(labels, t1_all))
    t2_ap = float(average_precision_score(labels, t2_all))
    t2_auc = float(roc_auc_score(labels, t2_all))

    # Tier 3: Score Grounded Structural Absences
    grounded_df = materialize_grounded_structural_negatives(
        negative_events_df, context_conf_df, all_events, seed=seed, cfg=cfg
    )
    t3_stats: Dict[str, Any] = {}
    if len(grounded_df) > 0:
        grounded_df = grounded_df[
            grounded_df[cfg.src_col].isin(src2idx) & grounded_df[cfg.dst_col].isin(dst2idx)
        ].copy()
        if len(grounded_df) > 0:
            if cfg.time_col in grounded_df.columns:
                grounded_df["tau"] = grounded_df[cfg.time_col]
            elif cfg.date_col in all_events.columns and cfg.date_col in grounded_df.columns:
                t0 = pd.to_datetime(all_events[cfg.date_col]).min()
                grounded_df["tau"] = (pd.to_datetime(grounded_df[cfg.date_col]) - t0).dt.days
            else:
                grounded_df["tau"] = float(all_events[cfg.time_col].median())

            grounded_enc = encode_bipartite_events(grounded_df, src2idx, dst2idx, cfg)
            u3 = torch.tensor(grounded_enc["u"].values[:500], dtype=torch.long, device=device)
            v3 = torch.tensor(grounded_enc["v"].values[:500], dtype=torch.long, device=device)
            t3 = torch.tensor(grounded_enc["tau"].values[:500], dtype=torch.float, device=device)
            with torch.no_grad():
                scores3 = torch.sigmoid(model.score(u3, v3, t3)).cpu().numpy()
            t3_stats = {
                "n_grounded_evaluated": len(scores3),
                "mean_predicted_absence_score": float(np.mean(scores3)),
                "median_predicted_absence_score": float(np.median(scores3)),
            }

    return {
        "tier1_uniform_random": {
            "ap": t1_ap,
            "auc": t1_auc,
            "description": f"Standard benchmark: uniform random sampling over all {n_dst} target nodes",
        },
        "tier2_seasonal_meadow_active": {
            "ap": t2_ap,
            "auc": t2_auc,
            "description": "Ecological partner choice: sampled only from destination nodes co-active in same region-period",
        },
        "negative_realism_gap": {
            "ap_drop": t1_ap - t2_ap,
            "auc_drop": t1_auc - t2_auc,
        },
        "tier3_grounded_structural_absences": t3_stats,
    }
