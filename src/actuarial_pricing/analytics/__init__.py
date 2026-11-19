"""Outils d'analyse statistique : exposition, corrélation, colinéarité et valeurs extrêmes."""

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
from .exposure import (
    DEFAULT_EXPOSURE_BAND_EDGES,
    ExposureProportionalityAudit,
    GroupedClaimsTable,
    audit_exposure_proportionality,
    claims_by_year_and_level,
    one_way_claims_table,
    severity_inflation_index,
    summarize_claims_by_group,
)
from .extremes import (
    CameronTrivediTestResult,
    audit_claim_to_value_ratio,
    cameron_trivedi_test,
    compute_hill_estimator,
    compute_mean_excess,
)

__all__ = [
    "CameronTrivediTestResult",
    "CorrelationMatrixResult",
    "DEFAULT_CRAMERS_CATEGORICAL_FEATURES",
    "DEFAULT_CRAMERS_NUMERIC_FEATURES",
    "DEFAULT_EXPOSURE_BAND_EDGES",
    "DEFAULT_NUMERICAL_FEATURES",
    "DEFAULT_PCA_FEATURES",
    "ExposureProportionalityAudit",
    "GroupedClaimsTable",
    "audit_claim_to_value_ratio",
    "audit_driver_age_by_year",
    "audit_exposure_proportionality",
    "cameron_trivedi_test",
    "claims_by_year_and_level",
    "compute_correlation_matrix",
    "compute_cramers_v_matrix",
    "compute_hill_estimator",
    "compute_mean_excess",
    "compute_pca_diagnostics",
    "compute_pearson_matrix",
    "compute_spearman_matrix",
    "one_way_claims_table",
    "severity_inflation_index",
    "summarize_claims_by_group",
]
