"""Sous-package regroupant les modèles de fréquence de sinistres."""

from .a_posteriori import (
    AEstimate,
    LOG_A_BOUNDS,
    estimate_a,
    exposure_recalibration,
    loglik_a,
    posterior_factor,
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
    NeuralNetworkFrequencyModel,
    PoissonNeuralNetworkFrequencyModel,
)
from .random_forest import PoissonRandomForestFrequencyModel, RandomForestFrequencyModel

__all__ = [
    "AEstimate",
    "BaselineExposureFrequencyModel",
    "BoostedGLMFrequencyModel",
    "GAMFrequencyModel",
    "GBMFrequencyModel",
    "GLMSpec",
    "GLMTerm",
    "LOG_A_BOUNDS",
    "NeuralNetFrequencyModel",
    "NeuralNetworkFrequencyModel",
    "PhasedGLMSelection",
    "PoissonGAMFrequencyModel",
    "PoissonGLMFrequencyModel",
    "PoissonNeuralNetworkFrequencyModel",
    "PoissonRandomForestFrequencyModel",
    "RandomForestFrequencyModel",
    "SelectionConfig",
    "SelectionResult",
    "annual_stability",
    "closest_pair_stat",
    "estimate_a",
    "exposure_recalibration",
    "learn_fusion",
    "learn_spec_fusions",
    "load_glm",
    "loglik_a",
    "merge_groups",
    "phase_variables",
    "posterior_factor",
    "smooth_variables",
]
