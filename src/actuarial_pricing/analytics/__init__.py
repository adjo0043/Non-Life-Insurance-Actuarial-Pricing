"""Outils d'analyse statistique : corrélation, colinéarité et valeurs extrêmes."""

from .correlation import (
    CorrelationMatrixResult,
    compute_cramers_v_matrix,
    compute_spearman_matrix,
    run_pca_diagnostics,
)
from .extremes import (
    ExtremeThresholdDiagnostics,
    select_extreme_claim_threshold,
)

__all__ = [
    "CorrelationMatrixResult",
    "ExtremeThresholdDiagnostics",
    "compute_cramers_v_matrix",
    "compute_spearman_matrix",
    "run_pca_diagnostics",
    "select_extreme_claim_threshold",
]
