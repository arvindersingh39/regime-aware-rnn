"""Regime-aware RNN package: data loading and KNS variance-switching model."""

from __future__ import annotations

from regrnn.data import load_returns
from regrnn.kns import (
    KNSParams,
    apply_min_spell,
    brute_force_posterior,
    counted_chain,
    fit_kns,
    hamilton_filter,
    kim_smoother,
    kns_forward,
    simulate_kns,
    smoothed_labels,
    stationary_distribution,
)

__all__ = [
    "KNSParams",
    "apply_min_spell",
    "brute_force_posterior",
    "counted_chain",
    "fit_kns",
    "hamilton_filter",
    "kim_smoother",
    "kns_forward",
    "load_returns",
    "simulate_kns",
    "smoothed_labels",
    "stationary_distribution",
]
