"""
TGNN Architectural Paradigms Benchmark Package:
- TGNModel / JODIEModel: Continuous-time memory-based model
- TGATModel: Continuous-time memoryless attention model
- DyRepModel: Continuous-time point-process dynamic graph model
- EvolveGCNModel: Discrete-time evolving graph snapshot model
- StaticGCNModel: Topological control baseline
"""

from __future__ import annotations

from .dyrep import DyRepModel
from .evolvegcn import EvolveGCNModel
from .static_gcn import StaticGCNModel
from .tgat import TGATModel
from .tgn_jodie import TGNJodieModel

__all__ = [
    "TGNJodieModel",
    "TGATModel",
    "DyRepModel",
    "EvolveGCNModel",
    "StaticGCNModel",
]
