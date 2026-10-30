"""Sous-package regroupant les modèles de sévérité (coût moyen) des sinistres (Étudiant 2)."""

from .baseline import BaselineMeanSeverityModel
from .gam import GAMSeverityModel
from .gbm import GBMSeverityModel
from .glm import GammaGLMSeverityModel
from .neural_net import NeuralNetSeverityModel
from .random_forest import RandomForestSeverityModel

__all__ = [
    "BaselineMeanSeverityModel",
    "GAMSeverityModel",
    "GBMSeverityModel",
    "GammaGLMSeverityModel",
    "NeuralNetSeverityModel",
    "RandomForestSeverityModel",
]

