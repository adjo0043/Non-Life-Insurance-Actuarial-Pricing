"""Squelette du modèle GAM Gamma pour la sévérité (coût moyen) des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, NUMERIC_FEATURES, SeverityModel

__all__ = ["GAMSeverityModel"]


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _freeze_tuple(x: object) -> object:
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
        return x
    return tuple(tuple(e) if isinstance(e, list) else e for e in x)


class GAMSeverityModel(SeverityModel):
    """Modèle additif généralisé (GAM) Gamma à splines pénalisées pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        spline_terms: Optional[Sequence[str]] = None,
        tensor_terms: Optional[Sequence[tuple[str, str]]] = None,
        n_splines: int = 10,
        spline_order: int = 3,
        smoothing_lambda: float = 1.0,
        by_interactions: Optional[Mapping[str, str]] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
    ) -> None:
        """Initialise un modèle GAM de sévérité non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            spline_terms: Variables numériques modélisées par splines univariées.
            tensor_terms: Paires de variables numériques pour les splines bivariées.
            n_splines: Nombre de fonctions de base par spline (> spline_order).
            spline_order: Degré des B-splines (entre 1 et 5).
            smoothing_lambda: Paramètre de pénalisation de rugosité (> 0.0).
            by_interactions: Dictionnaire optionnel d'interactions entre spline et indicateur.
            include_risk_year: Inclut ``admi_risk_year`` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction sur ``game``.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Si True, modélise le ratio ``severite / veh_value``.

        Raises:
            ValueError: Si les termes de splines ou hyperparamètres sont invalides.
        """
        super().__init__(
            phase, features, include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year, base_model=base_model,
            model_value_ratio=model_value_ratio,
        )
        self._tensor_terms = () if tensor_terms is None else _freeze_tuple(tensor_terms)
        in_tensor = {f for pair in self._tensor_terms for f in pair} if isinstance(self._tensor_terms, tuple) else set()
        default_splines = tuple(f for f in self._features if f in NUMERIC_FEATURES and f not in in_tensor)
        self._spline_terms = default_splines if spline_terms is None else _freeze_tuple(spline_terms)
        self._n_splines = n_splines
        self._spline_order = spline_order
        self._smoothing_lambda = smoothing_lambda
        self._by_interactions = MappingProxyType(dict(by_interactions or {}))
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GAMSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {"spline_terms": self._spline_terms, "tensor_terms": self._tensor_terms, "n_splines": self._n_splines, "spline_order": self._spline_order, "smoothing_lambda": self._smoothing_lambda}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GAM Gamma sur les polices sinistrées (claim_number >= 1) pondérées par claim_number."""
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _rep_ok(self) -> bool:
        """Vérifie la validité des termes de lissage et des hyperparamètres du GAM."""
        if not super()._rep_ok():
            return False
        numeric = frozenset(self._features) & NUMERIC_FEATURES
        if not (isinstance(self._spline_terms, tuple) and all(isinstance(t, str) and t in numeric for t in self._spline_terms)):
            return False
        if not isinstance(self._tensor_terms, tuple) or not all(isinstance(p, tuple) and len(p) == 2 and all(isinstance(t, str) and t in numeric for t in p) for p in self._tensor_terms):
            return False
        smoothed = list(self._spline_terms) + [t for pair in self._tensor_terms for t in pair]
        if (numeric and not smoothed) or len(set(smoothed)) != len(smoothed):
            return False
        return _is_int(self._spline_order, 1) and self._spline_order <= 5 and _is_int(self._n_splines, self._spline_order + 1) and _is_real(self._smoothing_lambda, 0.0, low_open=True)
