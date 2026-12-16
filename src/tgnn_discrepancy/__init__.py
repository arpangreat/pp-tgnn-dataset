"""
tgnn_discrepancy: Dataset-Agnostic Audit & Remediation Toolkit for Preprocessed
Temporal Graph Event Streams.
"""

from __future__ import annotations

from .config import AuditConfig, build_bipartite_vocab, encode_bipartite_events

__version__ = "0.2.0"

__all__ = [
    "AuditConfig",
    "build_bipartite_vocab",
    "encode_bipartite_events",
]
