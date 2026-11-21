"""Module de modélisation actuarielle (fréquence, sévérité et validation croisée)."""

from . import frequency, severity
from .base import (
    ALL_RATING_FEATURES,
    CATEGORICAL_FEATURES,
    CONTROL_AND_INDICATOR_FEATURES,
    NUMERIC_FEATURES,
    PHASE_1_DRIVER_VEHICLE_FEATURES,
    PHASE_2_CONTRACT_HISTORY_FEATURES,
    PHASE_3_GEOGRAPHIC_FEATURES,
    PHASE_FEATURES,
    ActuarialModel,
    FrequencyModel,
    ModelingPhase,
    SeverityModel,
    cumulative_phase_features,
)
from .families import (
    BaselineExposureFrequencyModel,
    BaselineMeanSeverityModel,
    GAMFrequencyModel,
    GAMSeverityModel,
    GammaGLMSeverityModel,
    GBMFrequencyModel,
    GBMSeverityModel,
    NeuralNetFrequencyModel,
    NeuralNetSeverityModel,
    PoissonGAMFrequencyModel,
    PoissonGLMFrequencyModel,
    RandomForestFrequencyModel,
    RandomForestSeverityModel,
)
from .frequency.gam import DEFAULT_SMOOTH_TERMS, SmoothTerm
from .validation import (
    CrossValidationReport,
    build_cv_report,
    cross_validate_frequency_with_oof,
    cross_validate_model,
    oof_calibration_table,
    oof_deviance_by_year,
    out_of_fold_predictions,
    prepare_cv_folds,
)

__all__ = [
    # sous-packages en binôme
    "frequency",
    "severity",
    # registres de variables par phase
    "ALL_RATING_FEATURES",
    "CATEGORICAL_FEATURES",
    "CONTROL_AND_INDICATOR_FEATURES",
    "NUMERIC_FEATURES",
    "PHASE_1_DRIVER_VEHICLE_FEATURES",
    "PHASE_2_CONTRACT_HISTORY_FEATURES",
    "PHASE_3_GEOGRAPHIC_FEATURES",
    "PHASE_FEATURES",
    "cumulative_phase_features",
    # classes de base
    "ActuarialModel",
    "FrequencyModel",
    "ModelingPhase",
    "SeverityModel",
    # modèles de référence
    "BaselineExposureFrequencyModel",
    "BaselineMeanSeverityModel",
    # familles de modèles
    "GAMFrequencyModel",
    "GAMSeverityModel",
    "GBMFrequencyModel",
    "GBMSeverityModel",
    "GammaGLMSeverityModel",
    "NeuralNetFrequencyModel",
    "NeuralNetSeverityModel",
    "PoissonGAMFrequencyModel",
    "PoissonGLMFrequencyModel",
    "RandomForestFrequencyModel",
    "RandomForestSeverityModel",
    "DEFAULT_SMOOTH_TERMS",
    "SmoothTerm",
    # validation croisée
    "CrossValidationReport",
    "build_cv_report",
    "cross_validate_frequency_with_oof",
    "cross_validate_model",
    "oof_calibration_table",
    "oof_deviance_by_year",
    "out_of_fold_predictions",
    "prepare_cv_folds",
]
