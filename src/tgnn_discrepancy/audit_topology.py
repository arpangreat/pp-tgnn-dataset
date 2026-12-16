"""
Audit graph topology, bipartite turnover, transductive vs inductive node availability,
and recurrent vs novel link prediction performance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pp_tgnn.model import TGNNLite
from pp_tgnn.train import negative_sample

from .config import AuditConfig, encode_bipartite_events

log = logging.getLogger("tgnn_discrepancy.topology")


def analyze_node_and_edge_turnover(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, Any]:
    """Analyzes bipartite node and pair overlap and inductive drift across splits."""
    scol = cfg.src_col
    dcol = cfg.dst_col

    train_src = set(train_df[scol].unique())
    train_dst = set(train_df[dcol].unique())
    train_pairs = set(zip(train_df[scol], train_df[dcol]))

    val_src = set(val_df[scol].unique())
    val_dst = set(val_df[dcol].unique())

    test_src = set(test_df[scol].unique())
    test_dst = set(test_df[dcol].unique())

    unseen_src_val = val_src - train_src
    unseen_dst_val = val_dst - train_dst

    unseen_src_test = test_src - train_src
    unseen_dst_test = test_dst - train_dst

    test_records = list(zip(test_df[scol], test_df[dcol]))
    recurrent_count = 0
    semi_novel_count = 0
    inductive_count = 0

    for u_id, v_id in test_records:
        if (u_id, v_id) in train_pairs:
            recurrent_count += 1
        elif u_id in train_src and v_id in train_dst:
            semi_novel_count += 1
        else:
            inductive_count += 1

    n_test = len(test_df)

    return {
        "train": {
            "n_events": len(train_df),
            "n_plants": len(train_src),
            "n_polls": len(train_dst),
            "n_src": len(train_src),
            "n_dst": len(train_dst),
            "n_pairs": len(train_pairs),
        },
        "val": {
            "n_events": len(val_df),
            "n_plants": len(val_src),
            "n_polls": len(val_dst),
            "n_src": len(val_src),
            "n_dst": len(val_dst),
            "unseen_plants": len(unseen_src_val),
            "unseen_plants_pct": len(unseen_src_val) / max(len(val_src), 1) * 100.0,
            "unseen_polls": len(unseen_dst_val),
            "unseen_polls_pct": len(unseen_dst_val) / max(len(val_dst), 1) * 100.0,
        },
        "test": {
            "n_events": n_test,
            "n_plants": len(test_src),
            "n_polls": len(test_dst),
            "n_src": len(test_src),
            "n_dst": len(test_dst),
            "unseen_plants": len(unseen_src_test),
            "unseen_plants_pct": len(unseen_src_test) / max(len(test_src), 1) * 100.0,
            "unseen_polls": len(unseen_dst_test),
            "unseen_polls_pct": len(unseen_dst_test) / max(len(test_dst), 1) * 100.0,
            "recurrent_events": recurrent_count,
            "recurrent_events_pct": (recurrent_count / max(n_test, 1)) * 100.0,
            "semi_novel_events": semi_novel_count,
            "semi_novel_events_pct": (semi_novel_count / max(n_test, 1)) * 100.0,
            "inductive_events": inductive_count,
            "inductive_events_pct": (inductive_count / max(n_test, 1)) * 100.0,
        },
    }


def evaluate_topological_stratification(
    model: TGNNLite,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    src2idx: Dict[Any, int],
    dst2idx: Dict[Any, int],
    device: torch.device,
    batch_size: int = 200,
    cfg: AuditConfig = AuditConfig(),
) -> Dict[str, Any]:
    """Evaluates TGNN link prediction accuracy separately on recurrent, semi-novel, and inductive edges."""
    n_src = len(src2idx)
    n_dst = len(dst2idx)
    scol = cfg.src_col
    dcol = cfg.dst_col

    train_src = set(train_df[scol].unique())
    train_dst = set(train_df[dcol].unique())
    train_pairs = set(zip(train_df[scol], train_df[dcol]))

    train_enc = encode_bipartite_events(train_df, src2idx, dst2idx, cfg)
    val_enc = encode_bipartite_events(val_df, src2idx, dst2idx, cfg)
    test_enc = encode_bipartite_events(test_df, src2idx, dst2idx, cfg).sort_values("tau").reset_index(drop=True)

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

        rec_scores, rec_labels = [], []
        semi_scores, semi_labels = [], []
        ind_scores, ind_labels = [], []

        for start in range(0, len(test_enc), batch_size):
            b = test_enc.iloc[start : start + batch_size]
            u = torch.tensor(b["u"].values, dtype=torch.long, device=device)
            v = torch.tensor(b["v"].values, dtype=torch.long, device=device)
            t = torch.tensor(b["tau"].values, dtype=torch.float, device=device)
            c = torch.tensor(b["c"].values, dtype=torch.float, device=device)

            pairs = list(zip(b[scol], b[dcol]))

            neg_v = negative_sample(u, n_src, n_dst, device)
            pos_s = torch.sigmoid(model.score(u, v, t)).cpu().numpy()
            neg_s = torch.sigmoid(model.score(u, neg_v, t)).cpu().numpy()

            for i in range(len(u)):
                u_id, v_id = pairs[i]
                if (u_id, v_id) in train_pairs:
                    rec_scores.extend([pos_s[i], neg_s[i]])
                    rec_labels.extend([1.0, 0.0])
                elif u_id in train_src and v_id in train_dst:
                    semi_scores.extend([pos_s[i], neg_s[i]])
                    semi_labels.extend([1.0, 0.0])
                else:
                    ind_scores.extend([pos_s[i], neg_s[i]])
                    ind_labels.extend([1.0, 0.0])

            model.update(u, v, t, c)

    def _safe_metrics(labels: List[float], scores: List[float]) -> Tuple[float, float]:
        if len(labels) == 0:
            return 0.0, 0.0
        return float(average_precision_score(labels, scores)), float(roc_auc_score(labels, scores))

    rec_ap, rec_auc = _safe_metrics(rec_labels, rec_scores)
    semi_ap, semi_auc = _safe_metrics(semi_labels, semi_scores)
    ind_ap, ind_auc = _safe_metrics(ind_labels, ind_scores)

    return {
        "recurrent_edges": {
            "n_pairs": len(rec_labels) // 2,
            "ap": rec_ap,
            "auc": rec_auc,
        },
        "semi_novel_edges": {
            "n_pairs": len(semi_labels) // 2,
            "ap": semi_ap,
            "auc": semi_auc,
        },
        "inductive_edges": {
            "n_pairs": len(ind_labels) // 2,
            "ap": ind_ap,
            "auc": ind_auc,
        },
        "recurrent_vs_inductive_ap_gap": rec_ap - ind_ap,
        "recurrent_vs_inductive_auc_gap": rec_auc - ind_auc,
    }
