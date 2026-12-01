"""Sous-package regroupant les modèles de sévérité (coût moyen) des sinistres."""

from .baseline import BaselineMeanSeverityModel
from .composite import (
    AttritionalSeverityModel,
    CompositeSplicedSeverityModel,
    ExceedancePropensityModel,
    GPDExcessSeverityModel,
)
from .gam import GAMSeverityModel
from .gbm import GBMSeverityModel
from .glm import GammaGLMSeverityModel, load_severity_glm
from .neural_net import NeuralNetSeverityModel
from .random_forest import RandomForestSeverityModel

__all__ = [
    "AttritionalSeverityModel",
    "BaselineMeanSeverityModel",
    "CompositeSplicedSeverityModel",
    "ExceedancePropensityModel",
    "GAMSeverityModel",
    "GBMSeverityModel",
    "GPDExcessSeverityModel",
    "GammaGLMSeverityModel",
    "NeuralNetSeverityModel",
    "RandomForestSeverityModel",
    "load_severity_glm",
]
