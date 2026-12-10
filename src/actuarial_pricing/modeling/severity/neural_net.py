"""Squelette du modèle de réseau de neurones pour la sévérité (coût moyen) des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

__all__ = ["NeuralNetSeverityModel"]

_NN_ACTIVATIONS: Final[frozenset[str]] = frozenset({"relu", "tanh", "elu", "gelu"})

def _is_int(x: object, minimum: int = 0) -> bool:
    """Vérifie que `x` est un entier (hors booléen) supérieur ou égal à `minimum`."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum

def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    """Vérifie que `x` est un réel fini compris dans l'intervalle spécifié."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high

class NeuralNetSeverityModel(SeverityModel):
    """Modèle de réseau de neurones multicouches pour la sévérité des sinistres."""

    loss: ClassVar[str] = "gamma_deviance"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        hidden_layers: Sequence[int] = (32, 16),
        activation: str = "relu",
        dropout_rate: float = 0.1,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 100,
        embedding_dim: int = 4,
        early_stopping_patience: int = 10,
        random_state: Optional[int] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
        min_severity_floor: float = 0.0,
    ) -> None:
        """Initialise un réseau de neurones de sévérité non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            hidden_layers: Tailles des couches cachées successives (au moins une couche >= 1).
            activation: Fonction d'activation (`"relu"`, `"tanh"`, `"elu"` ou `"gelu"`).
            dropout_rate: Taux de dropout dans [0.0, 1.0).
            learning_rate: Pas d'apprentissage (> 0.0).
            batch_size: Taille des mini-lots (>= 1).
            epochs: Nombre maximal d'époques (>= 1).
            embedding_dim: Dimension d'embedding des variables catégorielles (>= 1).
            early_stopping_patience: Patience d'arrêt anticipé (>= 0).
            random_state: Graine aléatoire (>= 0 ou None).
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction sur `game`.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux prédictions de sévérité.

        Raises:
            ValueError: Si un hyperparamètre est invalide.
        """
        super().__init__(
            phase, features, include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year, base_model=base_model,
            model_value_ratio=model_value_ratio, min_severity_floor=min_severity_floor,
        )
        self._hidden_layers = tuple(hidden_layers) if isinstance(hidden_layers, Sequence) and not isinstance(hidden_layers, (str, bytes)) else hidden_layers
        self._activation = activation
        self._dropout_rate = dropout_rate
        self._learning_rate = learning_rate
        self._batch_size = batch_size
        self._epochs = epochs
        self._embedding_dim = embedding_dim
        self._early_stopping_patience = early_stopping_patience
        self._random_state = random_state
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for NeuralNetSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au réseau de neurones."""
        return {"hidden_layers": self._hidden_layers, "activation": self._activation, "dropout_rate": self._dropout_rate, "learning_rate": self._learning_rate, "batch_size": self._batch_size, "epochs": self._epochs, "embedding_dim": self._embedding_dim, "early_stopping_patience": self._early_stopping_patience, "random_state": self._random_state}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Entraîne le réseau de neurones sur les polices sinistrées (`claim_number >= 1`) pondérées par `claim_number`."""
        raise NotImplementedError("Modèle réservé hors périmètre d'exécution actuel.")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        raise NotImplementedError("Modèle réservé hors périmètre d'exécution actuel.")

    def _rep_ok(self) -> bool:
        """Vérifie la validité de l'architecture et des hyperparamètres du réseau."""
        return super()._rep_ok() and isinstance(self._hidden_layers, tuple) and len(self._hidden_layers) >= 1 and all(_is_int(h, 1) for h in self._hidden_layers) and self._activation in _NN_ACTIVATIONS and _is_real(self._dropout_rate, 0.0, 1.0) and float(self._dropout_rate) < 1.0 and _is_real(self._learning_rate, 0.0, low_open=True) and _is_int(self._batch_size, 1) and _is_int(self._epochs, 1) and _is_int(self._embedding_dim, 1) and _is_int(self._early_stopping_patience, 0) and (self._random_state is None or _is_int(self._random_state, 0))
