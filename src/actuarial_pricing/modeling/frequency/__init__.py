"""Sous-package regroupant les modèles de fréquence de sinistres."""

from .a_posteriori import (
    AEstimate,
    BOUNDARY_LR_CRIT_95,
    ExposureRecalibration,
    LOG_A_BOUNDS,
    aggregate_policy_history,
    apply_exposure_recalibration,
    estimate_a,
    exposure_recalibration,
    fit_exposure_recalibration,
    loglik_a,
    posterior_factor,
    posterior_factor_panel,
)
from .baseline import BaselineExposureFrequencyModel
from .boosted_glm import BoostedGLMFrequencyModel
from .gam import GAMFrequencyModel, PoissonGAMFrequencyModel, smooth_variables
from .gbm import GBMFrequencyModel
from .glm import (
    GLMSpec,
    GLMTerm,
    PhasedGLMSelection,
    PoissonGLMFrequencyModel,
    SelectionConfig,
    SelectionResult,
    annual_stability,
    closest_pair_stat,
    learn_fusion,
    learn_spec_fusions,
    load_glm,
    merge_groups,
    phase_variables,
)
from .neural_network import (
    NeuralNetFrequencyModel,
    PoissonNeuralNetworkFrequencyModel,
)
from .random_forest import PoissonRandomForestFrequencyModel, RandomForestFrequencyModel

__all__ = [
    "AEstimate",
    "BOUNDARY_LR_CRIT_95",
    "BaselineExposureFrequencyModel",
    "BoostedGLMFrequencyModel",
    "ExposureRecalibration",
    "GAMFrequencyModel",
    "GBMFrequencyModel",
    "GLMSpec",
    "GLMTerm",
    "LOG_A_BOUNDS",
    "NeuralNetFrequencyModel",
    "PhasedGLMSelection",
    "PoissonGAMFrequencyModel",
    "PoissonGLMFrequencyModel",
    "PoissonNeuralNetworkFrequencyModel",
    "PoissonRandomForestFrequencyModel",
    "RandomForestFrequencyModel",
    "SelectionConfig",
    "SelectionResult",
    "aggregate_policy_history",
    "annual_stability",
    "apply_exposure_recalibration",
    "closest_pair_stat",
    "estimate_a",
    "exposure_recalibration",
    "fit_exposure_recalibration",
    "learn_fusion",
    "learn_spec_fusions",
    "load_glm",
    "loglik_a",
    "merge_groups",
    "phase_variables",
    "posterior_factor",
    "posterior_factor_panel",
    "smooth_variables",
]
