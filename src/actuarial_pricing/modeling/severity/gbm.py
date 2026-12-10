"""Squelette du modèle Gradient Boosting (GBM) Gamma pour la sévérité des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, NUMERIC_FEATURES, SeverityModel

__all__ = ["GBMSeverityModel"]

def _is_int(x: object, minimum: int = 0) -> bool:
    """Vérifie que `x` est un entier (hors booléen) supérieur ou égal à `minimum`."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum

def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    """Vérifie que `x` est un réel fini compris dans l'intervalle spécifié."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and (low < x if low_open else low <= x) and x <= high

class GBMSeverityModel(SeverityModel):
    """Modèle de Gradient Boosting (GBM) Gamma à lien logarithmique pour la sévérité."""

    objective: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        max_depth: int = -1,
        interaction_depth: Optional[int] = None,
        min_child_samples: int = 50,
        subsample: float = 0.8,
        subsample_freq: int = 1,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        monotone_constraints: Optional[Mapping[str, int]] = None,
        random_state: Optional[int] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
        min_severity_floor: float = 0.0,
    ) -> None:
        """Initialise un modèle GBM de sévérité non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            n_estimators: Nombre d'arbres de boosting (>= 1).
            learning_rate: Pas d'apprentissage dans (0.0, 1.0].
            num_leaves: Nombre maximal de feuilles par arbre (>= 2).
            max_depth: Profondeur maximale des arbres (-1 pour illimitée, ou >= 1).
            interaction_depth: Alias optionnel pour `max_depth`.
            min_child_samples: Effectif minimal dans une feuille (>= 1).
            subsample: Fraction de sous-échantillonnage des lignes dans (0.0, 1.0].
            subsample_freq: Fréquence du sous-échantillonnage (>= 0).
            colsample_bytree: Fraction de colonnes tirées par arbre dans (0.0, 1.0].
            reg_lambda: Régularisation L2 sur les feuilles (>= 0.0).
            monotone_constraints: Contraintes de monotonie (-1, 0, +1) par variable numérique.
            random_state: Graine aléatoire (>= 0 ou None).
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction sur `game`.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux prédictions de sévérité.

        Raises:
            ValueError: Si un hyperparamètre ou une contrainte de monotonie est invalide.
        """
        super().__init__(phase, features, include_risk_year=include_risk_year, reference_prediction_year=reference_prediction_year, base_model=base_model, model_value_ratio=model_value_ratio, min_severity_floor=min_severity_floor)
        self._n_estimators = n_estimators
        self._learning_rate = learning_rate
        self._num_leaves = num_leaves
        self._max_depth = interaction_depth if interaction_depth is not None else max_depth
        self._min_child_samples = min_child_samples
        self._subsample = subsample
        self._subsample_freq = subsample_freq
        self._colsample_bytree = colsample_bytree
        self._reg_lambda = reg_lambda
        self._monotone_constraints = MappingProxyType({}) if monotone_constraints is None else (MappingProxyType(dict(monotone_constraints)) if isinstance(monotone_constraints, Mapping) else monotone_constraints)
        self._random_state = random_state
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GBMSeverityModel")
        assert self._rep_ok()

    @property
    def interaction_depth(self) -> int:
        """Renvoie la profondeur d'interaction maximale des arbres."""
        return self._max_depth

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au GBM."""
        return {"n_estimators": self._n_estimators, "learning_rate": self._learning_rate, "num_leaves": self._num_leaves, "max_depth": self._max_depth, "min_child_samples": self._min_child_samples, "subsample": self._subsample, "subsample_freq": self._subsample_freq, "colsample_bytree": self._colsample_bytree, "reg_lambda": self._reg_lambda, "monotone_constraints": self._monotone_constraints, "random_state": self._random_state}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Entraîne le GBM Gamma sur les polices sinistrées (`claim_number >= 1`) pondérées par `claim_number`."""
        raise NotImplementedError("Modèle réservé hors périmètre d'exécution actuel.")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        raise NotImplementedError("Modèle réservé hors périmètre d'exécution actuel.")

    def _rep_ok(self) -> bool:
        """Vérifie la validité des hyperparamètres et des contraintes de monotonie du GBM."""
        if not super()._rep_ok() or not isinstance(self._monotone_constraints, MappingProxyType):
            return False
        numeric = frozenset(self._features) & NUMERIC_FEATURES
        if not all(k in numeric and isinstance(v, int) and not isinstance(v, bool) and v in (-1, 0, 1) for k, v in self._monotone_constraints.items()):
            return False
        return _is_int(self._n_estimators, 1) and _is_real(self._learning_rate, 0.0, 1.0, low_open=True) and _is_int(self._num_leaves, 2) and (self._max_depth == -1 or _is_int(self._max_depth, 1)) and _is_int(self._min_child_samples, 1) and _is_real(self._subsample, 0.0, 1.0, low_open=True) and _is_int(self._subsample_freq, 0) and _is_real(self._colsample_bytree, 0.0, 1.0, low_open=True) and _is_real(self._reg_lambda, 0.0) and (self._random_state is None or _is_int(self._random_state, 0))
