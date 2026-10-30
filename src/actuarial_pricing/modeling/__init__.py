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
    PoissonGLMFrequencyModel,
    RandomForestFrequencyModel,
    RandomForestSeverityModel,
)
from .validation import (
    CrossValidationReport,
    LiftMetricsResult,
    OrderedLorenzResult,
    compute_lift_metrics,
    compute_ordered_lorenz_curve,
    cross_validate_model,
    evaluate_temporal_stability,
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
    "PoissonGLMFrequencyModel",
    "RandomForestFrequencyModel",
    "RandomForestSeverityModel",
    # validation et courbes de concentration
    "CrossValidationReport",
    "LiftMetricsResult",
    "OrderedLorenzResult",
    "compute_lift_metrics",
    "compute_ordered_lorenz_curve",
    "cross_validate_model",
    "evaluate_temporal_stability",
]
