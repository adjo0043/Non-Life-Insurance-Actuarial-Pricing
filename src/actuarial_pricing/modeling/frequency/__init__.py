"""Sous-package regroupant les modèles de fréquence de sinistres (Étudiant 1)."""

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
    load_glm,
    phase_variables,
)
from .neural_network import (
    NeuralNetFrequencyModel,
    NeuralNetworkFrequencyModel,
    PoissonNeuralNetworkFrequencyModel,
)
from .random_forest import PoissonRandomForestFrequencyModel, RandomForestFrequencyModel

__all__ = [
    "BaselineExposureFrequencyModel",
    "BoostedGLMFrequencyModel",
    "GAMFrequencyModel",
    "GBMFrequencyModel",
    "GLMSpec",
    "GLMTerm",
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
    "load_glm",
    "phase_variables",
    "smooth_variables",
]
