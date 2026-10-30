"""Modèle de référence de sévérité constante (coût moyen par sinistre du portefeuille)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

__all__ = ["BaselineMeanSeverityModel"]


class BaselineMeanSeverityModel(SeverityModel):
    """Modèle de sévérité constante égal au coût moyen observé par sinistre.

    Calcule ``severity_bar = sum(claim_amount) / sum(claim_number)`` sur le sous-ensemble
    des polices sinistrées (``claim_number >= 1``) et prédit ``severity_bar`` pour chaque police.
    """

    _severity_bar: Optional[float]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
    ) -> None:
        """Initialise le modèle de sévérité constante non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives.
            include_risk_year: Si True, inclut ``admi_risk_year`` comme variable de contrôle.
            reference_prediction_year: Année de référence utilisée en prédiction sur ``game``.
            base_model: Modèle d'une phase précédente servant d'offset séquentiel.
            model_value_ratio: Indique si la cible est rapportée à ``veh_value``.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
            model_value_ratio=model_value_ratio,
        )
        self._severity_bar = None
        if not self._rep_ok():
            raise ValueError("Invalid configuration for BaselineMeanSeverityModel")
        assert self._rep_ok()

    @property
    def severity_bar(self) -> float:
        """Renvoie le coût moyen par sinistre estimé sur le portefeuille (en euros)."""
        if self._severity_bar is None:
            raise UnfittedModelError("BaselineMeanSeverityModel is not fitted")
        return self._severity_bar

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Calcule ``severity_bar = sum(claim_amount) / sum(claim_number)`` sur les polices avec ``claim_number >= 1``.

        Args:
            prepared_dataset: Sous-ensemble des polices ayant au moins un sinistre.

        Returns:
            Nouvelle instance ajustée de BaselineMeanSeverityModel.

        Raises:
            ValueError: Si le coût total observé des sinistres est nul ou négatif.
        """
        total_cost = math.fsum(self._claim_amounts(prepared_dataset))
        total_claims = math.fsum(self._severity_weights(prepared_dataset))
        if total_cost <= 0.0:
            raise ValueError(
                "total claim cost is zero: "
                "the severity estimate would not be strictly positive"
            )
        return self._fitted_copy(prepared_dataset, _severity_bar=total_cost / total_claims)

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie un tableau constant égal à ``severity_bar`` pour chaque police.

        Args:
            dataset: Jeu de données à prédire.

        Returns:
            Tableau NumPy 1D des coûts moyens prédits.
        """
        assert self._severity_bar is not None
        return np.full(dataset.size(), self._severity_bar, dtype=np.float64)

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence de ``_severity_bar`` avec l'état d'entraînement."""
        if not super()._rep_ok():
            return False
        if not self._is_fitted:
            return self._severity_bar is None
        return (
            isinstance(self._severity_bar, (int, float))
            and not isinstance(self._severity_bar, bool)
            and math.isfinite(self._severity_bar)
            and float(self._severity_bar) > 0.0
        )

