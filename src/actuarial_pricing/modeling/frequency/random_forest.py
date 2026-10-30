"""Squelette du modèle de forêt aléatoire pour la fréquence des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, FrequencyModel

__all__ = ["RandomForestFrequencyModel"]

_RF_CRITERIA: Final[frozenset[str]] = frozenset({"poisson", "squared_error"})


def _is_int(x: object, minimum: int = 0) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


class RandomForestFrequencyModel(FrequencyModel):
    """Modèle de forêt aléatoire (Random Forest) pour la fréquence des sinistres."""

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 500,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 500,
        max_features: float = 0.33,
        bootstrap: bool = True,
        criterion: str = "poisson",
        random_state: Optional[int] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
    ) -> None:
        """Initialise une forêt aléatoire de fréquence non entraînée.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            n_estimators: Nombre d'arbres dans la forêt (>= 1).
            max_depth: Profondeur maximale des arbres (>= 1 ou None).
            min_samples_leaf: Nombre minimal d'observations par feuille (>= 1).
            max_features: Proportion de variables considérées à chaque coupure dans (0.0, 1.0].
            bootstrap: Active le ré-échantillonnage bootstrap si True.
            criterion: Critère de coupure (``"poisson"`` ou ``"squared_error"``).
            random_state: Graine aléatoire (>= 0 ou None).
            include_risk_year: Inclut ``admi_risk_year`` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction sur ``game``.
            base_model: Modèle d'une phase précédente utilisé en offset.

        Raises:
            ValueError: Si un hyperparamètre est invalide.
        """
        super().__init__(
            phase, features, include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year, base_model=base_model,
        )
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._min_samples_leaf = min_samples_leaf
        self._max_features = max_features
        self._bootstrap = bootstrap
        self._criterion = criterion
        self._random_state = random_state
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for RandomForestFrequencyModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {"n_estimators": self._n_estimators, "max_depth": self._max_depth, "min_samples_leaf": self._min_samples_leaf, "max_features": self._max_features, "bootstrap": self._bootstrap, "criterion": self._criterion, "random_state": self._random_state}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste la forêt aléatoire sur la fréquence annualisée en tenant compte de log(exposition)."""
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres en multipliant par exp(log(exposition))."""
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _rep_ok(self) -> bool:
        """Vérifie la validité des hyperparamètres de la forêt aléatoire."""
        return super()._rep_ok() and _is_int(self._n_estimators, 1) and (self._max_depth is None or _is_int(self._max_depth, 1)) and _is_int(self._min_samples_leaf, 1) and _is_real(self._max_features, 0.0, 1.0, low_open=True) and isinstance(self._bootstrap, bool) and self._criterion in _RF_CRITERIA and (self._random_state is None or _is_int(self._random_state, 0))
