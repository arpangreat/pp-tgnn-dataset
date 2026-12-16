"""
Dataset-agnostic schema and audit configuration for `tgnn_discrepancy`.

Defaults match the H.J. Andrews LTER processed schema emitted by `pp_tgnn.pipeline`,
while allowing any bipartite temporal event stream (e.g., host-parasite,
plant-frugivore, predator-prey, user-item) to be audited via `AuditConfig(...)`
or `AuditConfig.from_pipeline_config(pipeline_cfg)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from pp_tgnn.config import PipelineConfig


@dataclass
class AuditConfig:
    # --- primary processed event-stream columns ---
    time_col: str = "tau"
    date_col: str = "date"
    src_col: str = "plant_id"
    dst_col: str = "pollinator_id"
    weight_col: str = "c"

    # --- optional intermediate / provenance columns ---
    raw_count_col: str = "NO_INT"
    posterior_conf_col: str = "confidence_posterior"
    context_conf_col: str = "confidence_flowering"
    imputed_flag_col: str = "is_imputed_flowering"

    site_col: str = "PLOT_ID"
    period_col: str = "YEAR"
    session_col: str = "WATCH"
    raw_src_col: str = "PLTSP_CODE"

    # --- spatial/regional grouping for Tier 2 & Tier 3 negative pools ---
    # If region_col is provided and present in the DataFrame, it is used directly.
    # Otherwise, if region_prefix_len is positive, site_col[:region_prefix_len] is used;
    # otherwise the full site_col value is used.
    region_col: Optional[str] = None
    region_prefix_len: Optional[int] = 3

    # --- temporal hiatus auto-detection ---
    # Minimum gap (in units of time_col) required to classify an inter-event
    # break inside a split as an unobserved sampling hiatus.
    hiatus_min_gap_days: float = 180.0

    @classmethod
    def from_pipeline_config(cls, pcfg: PipelineConfig, **overrides: Any) -> "AuditConfig":
        """Build an AuditConfig aligned with a custom `pp_tgnn.config.PipelineConfig`."""
        kwargs: Dict[str, Any] = {
            "raw_count_col": pcfg.no_int_col,
            "site_col": pcfg.plot_col,
            "period_col": pcfg.year_col,
            "session_col": pcfg.watch_col,
            "raw_src_col": pcfg.plant_col,
        }
        kwargs.update(overrides)
        return cls(**kwargs)


def build_bipartite_vocab(
    events_df: pd.DataFrame, cfg: AuditConfig = AuditConfig()
) -> Tuple[Dict[Any, int], Dict[Any, int], int, int]:
    """Fit a contiguous bipartite node vocabulary across an event stream."""
    srcs = sorted(events_df[cfg.src_col].unique())
    dsts = sorted(events_df[cfg.dst_col].unique())
    src2idx = {s: i for i, s in enumerate(srcs)}
    dst2idx = {d: i + len(srcs) for i, d in enumerate(dsts)}
    return src2idx, dst2idx, len(srcs), len(dsts)


def encode_bipartite_events(
    df: pd.DataFrame,
    src2idx: Dict[Any, int],
    dst2idx: Dict[Any, int],
    cfg: AuditConfig = AuditConfig(),
) -> pd.DataFrame:
    """Map source/destination columns to contiguous integer IDs `u`, `v` and standardize
    `tau` / `c` view columns when custom column names are configured."""
    out = df.copy()
    out["u"] = out[cfg.src_col].map(src2idx)
    out["v"] = out[cfg.dst_col].map(dst2idx)
    if cfg.time_col != "tau" and cfg.time_col in out.columns:
        out["tau"] = out[cfg.time_col]
    if cfg.weight_col != "c":
        out["c"] = out[cfg.weight_col] if cfg.weight_col in out.columns else 1.0
    elif "c" not in out.columns:
        out["c"] = 1.0
    return out


def extract_region_series(df: pd.DataFrame, cfg: AuditConfig = AuditConfig()) -> pd.Series:
    """Derive a region/stratum key per row for ecologically grounded negative sampling."""
    if cfg.region_col and cfg.region_col in df.columns:
        return df[cfg.region_col].astype(str)
    if cfg.site_col in df.columns:
        s = df[cfg.site_col].astype(str)
        if cfg.region_prefix_len and cfg.region_prefix_len > 0:
            return s.str[: cfg.region_prefix_len]
        return s
    return pd.Series(["GLOBAL"] * len(df), index=df.index)
