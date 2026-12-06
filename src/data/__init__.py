"""Synthetic 64D distributions and zero-leakage dataset splitting utilities."""

from .synthetic import (
    GMMCrossDistribution,
    GaussLowRankDistribution,
    GaussSpecDistribution,
    NonGauss4thPairDistribution,
    SyntheticDistribution,
    build_synthetic_splits,
    compute_split_checksums,
    make_synthetic_distribution,
    partition_pool_indices,
)

__all__ = [
    "GMMCrossDistribution",
    "GaussLowRankDistribution",
    "GaussSpecDistribution",
    "NonGauss4thPairDistribution",
    "SyntheticDistribution",
    "build_synthetic_splits",
    "compute_split_checksums",
    "make_synthetic_distribution",
    "partition_pool_indices",
]
