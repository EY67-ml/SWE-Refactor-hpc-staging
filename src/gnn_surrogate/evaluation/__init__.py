# gnn_surrogate/src/gnn_surrogate/evaluation/__init__.py


"""Evaluation and diagnostic tools for the GNN surrogate."""

from .water_balance import (
    WaterBalance,
    calculate_water_balance,
    compare_water_volumes,
)

__all__ = [
    "WaterBalance",
    "calculate_water_balance",
    "compare_water_volumes",
]
