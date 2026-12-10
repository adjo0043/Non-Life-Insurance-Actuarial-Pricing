"""Squelette du modèle de forêt aléatoire pour la sévérité (coût moyen) des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

__all__ = ["RandomForestSeverityModel"]

_RF_CRITERIA: Final[frozenset[str]] = frozenset({"gamma", "poisson", "squared_error"})

def _is_int(x: object, minimum: int = 0) -> bool:
    """Vérifie que `x` est un entier (hors booléen) supérieur ou égal à `minimum`."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum

def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    """Vérifie que `x` est un réel fini compris dans l'intervalle spécifié."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high

class RandomForestSeverityModel(SeverityModel):
    """Modèle de forêt aléatoire (Random Forest) pour la sévérité des sinistres."""

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 500,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 50,
        max_features: float = 0.33,
        bootstrap: bool = True,
        criterion: str = "squared_error",
        random_state: Optional[int] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
        min_severity_floor: float = 0.0,
    ) -> None:
        """Initialise une forêt aléatoire de sévérité non entraînée.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            n_estimators: Nombre d'arbres dans la forêt (>= 1).
            max_depth: Profondeur maximale des arbres (>= 1 ou None).
            min_samples_leaf: Nombre minimal d'observations par feuille (>= 1).
            max_features: Proportion de variables considérées à chaque coupure dans (0.0, 1.0].
            bootstrap: Active le ré-échantillonnage bootstrap si True.
            criterion: Critère de coupure (`"gamma"`, `"squared_error"` ou `"poisson"`).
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
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._min_samples_leaf = min_samples_leaf
        self._max_features = max_features
        self._bootstrap = bootstrap
        self._criterion = criterion
        self._random_state = random_state
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for RandomForestSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques à la forêt aléatoire."""
        return {"n_estimators": self._n_estimators, "max_depth": self._max_depth, "min_samples_leaf": self._min_samples_leaf, "max_features": self._max_features, "bootstrap": self._bootstrap, "criterion": self._criterion, "random_state": self._random_state}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste la forêt aléatoire sur les polices sinistrées (`claim_number >= 1`) pondérées par `claim_number`."""
        raise NotImplementedError("Modèle réservé hors périmètre d'exécution actuel.")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        raise NotImplementedError("Modèle réservé hors périmètre d'exécution actuel.")

    def _rep_ok(self) -> bool:
        """Vérifie la validité des hyperparamètres de la forêt aléatoire."""
        return super()._rep_ok() and _is_int(self._n_estimators, 1) and (self._max_depth is None or _is_int(self._max_depth, 1)) and _is_int(self._min_samples_leaf, 1) and _is_real(self._max_features, 0.0, 1.0, low_open=True) and isinstance(self._bootstrap, bool) and self._criterion in _RF_CRITERIA and (self._random_state is None or _is_int(self._random_state, 0))
