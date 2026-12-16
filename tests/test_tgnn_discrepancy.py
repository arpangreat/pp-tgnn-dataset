"""
Unit and regression tests for the TGNN Discrepancy & Integrity Audit toolkit.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from pp_tgnn.config import PipelineConfig
from pp_tgnn.model import TGNNLite
from tgnn_discrepancy.audit_temporal import (
    detect_hiatus_boundary,
    evaluate_hiatus_impact,
    evaluate_intraday_permutation_sensitivity,
    measure_temporal_degeneracy,
)
from tgnn_discrepancy.audit_splits import (
    detect_split_boundary_leakage,
    generate_leakage_free_splits,
)
from tgnn_discrepancy.audit_topology import (
    analyze_node_and_edge_turnover,
    evaluate_topological_stratification,
)
from tgnn_discrepancy.audit_negatives import (
    build_meadow_seasonal_pollinator_pool,
    compare_negative_sampling_tiers,
    materialize_grounded_structural_negatives,
)
from tgnn_discrepancy.audit_weights import analyze_weight_distribution
from tgnn_discrepancy.config import AuditConfig, build_bipartite_vocab


@pytest.fixture
def synthetic_events():
    """Small synthetic event stream with known temporal, split, and topological properties."""
    dates = ["2015-06-01", "2015-06-01", "2015-06-02", "2015-06-10", "2015-06-10", "2015-06-10"]
    taus = [0, 0, 1, 9, 9, 9]
    plants = ["PL1", "PL2", "PL1", "PL3", "PL1", "PL2"]
    polls = ["PO1", "PO2", "PO1", "PO3", "PO2", "PO1"]
    return pd.DataFrame({
        "tau": taus,
        "date": dates,
        "plant_id": plants,
        "pollinator_id": polls,
        "NO_INT": [1, 2, 1, 3, 1, 2],
        "confidence_posterior": [0.4, 0.5, 0.3, 0.8, 0.2, 0.6],
        "confidence_flowering": [0.5, 0.6, 0.4, 0.9, 0.3, 0.7],
        "c": [0.20, 0.30, 0.12, 0.72, 0.06, 0.42],
        "is_imputed_flowering": [False, False, False, False, False, True],
        "PLOT_ID": ["CPR01", "CPR01", "CPR02", "BGD01", "BGD01", "BGD02"],
        "YEAR": [2015, 2015, 2015, 2015, 2015, 2015],
        "WATCH": [1, 1, 1, 2, 2, 2],
    })


def test_measure_temporal_degeneracy(synthetic_events):
    res = measure_temporal_degeneracy(synthetic_events)
    assert res["n_events"] == 6
    assert res["n_unique_tau_days"] == 3
    # Consecutive events with dt=0: (index 1 is 0, index 4 is 9, index 5 is 9) -> 3 out of 6
    assert res["zero_delta_tau_events"] >= 3
    assert 0.0 < res["zero_delta_tau_fraction"] <= 1.0


def test_detect_split_boundary_leakage():
    # Construct splits where train and val share 2015-06-02
    train = pd.DataFrame({
        "tau": [0, 1], "date": ["2015-06-01", "2015-06-02"],
        "plant_id": ["PL1", "PL2"], "pollinator_id": ["PO1", "PO2"],
    })
    val = pd.DataFrame({
        "tau": [1, 5], "date": ["2015-06-02", "2015-06-06"],
        "plant_id": ["PL2", "PL3"], "pollinator_id": ["PO2", "PO3"],
    })
    test = pd.DataFrame({
        "tau": [10, 11], "date": ["2015-06-11", "2015-06-12"],
        "plant_id": ["PL3", "PL4"], "pollinator_id": ["PO3", "PO4"],
    })

    leakage = detect_split_boundary_leakage(train, val, test)
    assert leakage["has_leakage"] is True
    assert leakage["train_val_boundary"]["date_collision"] is True
    assert leakage["train_val_boundary"]["shared_pair_count"] == 1  # ('PL2', 'PO2')
    assert leakage["val_test_boundary"]["date_collision"] is False


def test_generate_leakage_free_splits(synthetic_events):
    train_c, val_c, test_c, info = generate_leakage_free_splits(
        synthetic_events, train_frac=0.5, val_frac=0.25
    )
    assert len(train_c) + len(val_c) + len(test_c) == len(synthetic_events)
    # Assert strict temporal separation without intra-day overlap
    assert train_c["tau"].max() < val_c["tau"].min()
    assert val_c["tau"].max() < test_c["tau"].min()


def test_analyze_node_and_edge_turnover():
    train = pd.DataFrame({
        "plant_id": ["P1", "P2"], "pollinator_id": ["Q1", "Q2"],
    })
    val = pd.DataFrame({
        "plant_id": ["P1", "P3"], "pollinator_id": ["Q1", "Q3"],
    })
    test = pd.DataFrame({
        "plant_id": ["P1", "P2", "P4"], "pollinator_id": ["Q1", "Q1", "Q4"],
    })

    res = analyze_node_and_edge_turnover(train, val, test)
    assert res["val"]["unseen_plants"] == 1  # P3
    assert res["val"]["unseen_polls"] == 1   # Q3
    assert res["test"]["recurrent_events"] == 1  # (P1, Q1)
    assert res["test"]["semi_novel_events"] == 1 # (P2, Q1)
    assert res["test"]["inductive_events"] == 1  # (P4, Q4)


def test_materialize_grounded_structural_negatives(synthetic_events):
    flw_conf = pd.DataFrame({
        "PLOT_ID": ["CPR01", "CPR01"],
        "YEAR": [2015, 2015],
        "WATCH": [1, 1],
        "PLTSP_CODE": ["PL1", "PL2"],
    })
    neg_events = pd.DataFrame({
        "PLOT_ID": ["CPR01"],
        "YEAR": [2015],
        "WATCH": [1],
        "date": ["2015-06-01"],
    })

    grounded = materialize_grounded_structural_negatives(
        neg_events, flw_conf, synthetic_events, max_samples_per_session=2, seed=42
    )
    assert len(grounded) > 0
    assert "plant_id" in grounded.columns
    assert "pollinator_id" in grounded.columns
    assert set(grounded["plant_id"]).issubset({"PL1", "PL2"})


def test_analyze_weight_distribution(synthetic_events):
    res = analyze_weight_distribution(synthetic_events)
    assert res["n_events"] == 6
    assert 0.0 <= res["c_summary"]["median"] <= 1.0
    assert res["imputed_flowering_count"] == 1


def test_audit_config_from_pipeline_config():
    pcfg = PipelineConfig(
        plant_col="HOST_SP",
        poll_col="PARASITE_SP",
        plot_col="SITE_ID",
        year_col="SEASON",
        watch_col="SURVEY_NO",
        no_int_col="OBS_COUNT",
    )
    acfg = AuditConfig.from_pipeline_config(pcfg, src_col="host_id", dst_col="parasite_id")
    assert acfg.site_col == "SITE_ID"
    assert acfg.period_col == "SEASON"
    assert acfg.session_col == "SURVEY_NO"
    assert acfg.raw_src_col == "HOST_SP"
    assert acfg.raw_count_col == "OBS_COUNT"
    assert acfg.src_col == "host_id"
    assert acfg.dst_col == "parasite_id"


def test_dataset_agnostic_host_parasite_end_to_end():
    """Verify every audit + split + hiatus + negative-grounding step works on a
    non-flower host-parasite schema without `YEAR`, `date`, or `NO_INT` columns."""
    cfg = AuditConfig(
        time_col="t_day",
        date_col="obs_date",  # intentionally absent -> tests graceful fallback to time_col
        src_col="host_id",
        dst_col="parasite_id",
        weight_col="edge_w",
        site_col="SITE",
        period_col="SEASON",
        session_col="ROUND",
        raw_src_col="HOST_CODE",
        region_col="REGION",
        region_prefix_len=None,
        hiatus_min_gap_days=200.0,
    )

    # Create host-parasite events spanning two early seasons + a 400-day hiatus in test
    events = pd.DataFrame({
        "t_day":    [0, 0, 1, 2, 2, 10, 10, 15, 20, 450, 450, 455],
        "host_id":  ["H1", "H2", "H1", "H2", "H3", "H1", "H2", "H3", "H1", "H4", "H2", "H1"],
        "parasite_id": ["P1", "P2", "P1", "P3", "P2", "P1", "P2", "P4", "P1", "P5", "P2", "P6"],
        "edge_w":   [0.2, 0.5, 0.3, 0.4, 0.6, 0.7, 0.1, 0.8, 0.9, 0.5, 0.4, 0.3],
        "SITE":     ["S1", "S1", "S1", "S2", "S2", "S1", "S2", "S2", "S1", "S1", "S2", "S1"],
        "REGION":   ["NORTH", "NORTH", "NORTH", "SOUTH", "SOUTH", "NORTH", "SOUTH", "SOUTH", "NORTH", "NORTH", "SOUTH", "NORTH"],
        "SEASON":   [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4],
        "ROUND":    [1, 1, 2, 1, 1, 1, 2, 2, 3, 1, 1, 2],
    })

    # 1. Temporal degeneracy & hiatus auto-detection
    deg = measure_temporal_degeneracy(events, cfg=cfg)
    assert deg["n_events"] == 12
    assert deg["inter_arrival_days_quantiles"]["max"] == 430.0

    # 2. Leakage-free splitting without date column
    train_df, val_df, test_df, split_info = generate_leakage_free_splits(
        events, train_frac=0.5, val_frac=0.17, cfg=cfg
    )
    assert train_df["t_day"].max() < val_df["t_day"].min()
    assert val_df["t_day"].max() < test_df["t_day"].min()
    leakage = detect_split_boundary_leakage(train_df, val_df, test_df, cfg=cfg)
    assert leakage["has_leakage"] is False

    # 3. Auto-detect hiatus inside test_df (20 -> 450 = 430-day gap)
    h_info = detect_hiatus_boundary(test_df, cfg=cfg)
    assert h_info["hiatus_detected"] is True
    assert h_info["gap_days"] == 430.0
    assert h_info["cutoff_tau"] == 20.0

    # 4. Topology & weights (missing optional raw_count_col handled cleanly)
    turnover = analyze_node_and_edge_turnover(train_df, val_df, test_df, cfg=cfg)
    assert turnover["test"]["inductive_events"] > 0
    w_res = analyze_weight_distribution(events, cfg=cfg)
    assert w_res["pearson_corr_c_vs_raw_visits"] is None

    # 5. Grounded structural negatives using REGION column directly
    host_survey = pd.DataFrame({
        "SITE": ["S1", "S2"],
        "REGION": ["NORTH", "SOUTH"],
        "SEASON": [1, 2],
        "ROUND": [1, 2],
        "HOST_CODE": ["H1", "H3"],
    })
    empty_sessions = pd.DataFrame({
        "SITE": ["S1"],
        "REGION": ["NORTH"],
        "SEASON": [1],
        "ROUND": [1],
        "t_day": [0],
    })
    grounded = materialize_grounded_structural_negatives(
        empty_sessions, host_survey, events, max_samples_per_session=2, seed=0, cfg=cfg
    )
    assert len(grounded) > 0
    assert "host_id" in grounded.columns and "parasite_id" in grounded.columns

    # 6. Model-based audits (permutation, hiatus, topology, 3-tier negatives)
    src2idx, dst2idx, n_src, n_dst = build_bipartite_vocab(events, cfg=cfg)
    model = TGNNLite(n_src + n_dst, mem_dim=16, time_dim=8)
    device = torch.device("cpu")

    perm = evaluate_intraday_permutation_sensitivity(
        model, train_df, val_df, test_df, src2idx, dst2idx, device, seeds=[1, 2], cfg=cfg
    )
    assert "ap_spread" in perm

    hiatus_eval = evaluate_hiatus_impact(
        model, train_df, val_df, test_df, src2idx, dst2idx, device, cfg=cfg
    )
    assert hiatus_eval["hiatus_detection_mode"] == "auto_tau_gap"
    assert hiatus_eval["hiatus_detected"] is True
    assert hiatus_eval["hiatus_duration_days"] == 430

    topo_eval = evaluate_topological_stratification(
        model, train_df, val_df, test_df, src2idx, dst2idx, device, cfg=cfg
    )
    assert topo_eval["inductive_edges"]["n_pairs"] > 0

    neg_eval = compare_negative_sampling_tiers(
        model, train_df, val_df, test_df, host_survey, empty_sessions,
        src2idx, dst2idx, device, cfg=cfg
    )
    assert "tier2_seasonal_meadow_active" in neg_eval
