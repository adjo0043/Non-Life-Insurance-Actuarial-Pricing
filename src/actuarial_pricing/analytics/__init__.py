"""Outils d'analyse statistique : corrélation, colinéarité et valeurs extrêmes."""

from .correlation import (
    DEFAULT_CRAMERS_CATEGORICAL_FEATURES,
    DEFAULT_CRAMERS_NUMERIC_FEATURES,
    DEFAULT_NUMERICAL_FEATURES,
    DEFAULT_PCA_FEATURES,
    CorrelationMatrixResult,
    audit_driver_age_by_year,
    compute_correlation_matrix,
    compute_cramers_v_matrix,
    compute_pca_diagnostics,
    compute_pearson_matrix,
    compute_spearman_matrix,
)
from .extremes import (
    CameronTrivediTestResult,
    ExtremeThresholdDiagnostics,
    audit_claim_to_value_ratio,
    cameron_trivedi_test,
    compute_hill_estimator,
    compute_mean_excess,
    select_extreme_claim_threshold,
)

__all__ = [
    "CameronTrivediTestResult",
    "CorrelationMatrixResult",
    "DEFAULT_CRAMERS_CATEGORICAL_FEATURES",
    "DEFAULT_CRAMERS_NUMERIC_FEATURES",
    "DEFAULT_NUMERICAL_FEATURES",
    "DEFAULT_PCA_FEATURES",
    "ExtremeThresholdDiagnostics",
    "audit_claim_to_value_ratio",
    "audit_driver_age_by_year",
    "cameron_trivedi_test",
    "compute_correlation_matrix",
    "compute_cramers_v_matrix",
    "compute_hill_estimator",
    "compute_mean_excess",
    "compute_pca_diagnostics",
    "compute_pearson_matrix",
    "compute_spearman_matrix",
    "select_extreme_claim_threshold",
]
