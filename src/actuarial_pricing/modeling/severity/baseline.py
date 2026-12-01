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
    """Modèle de sévérité constante ou relative à la valeur et au modèle de base.

    Estime le facteur multiplicatif ``severity_bar = sum(claim_amount) / sum(claim_number * echelle)``
    sur le sous-ensemble des polices sinistrées (``claim_number >= 1``), où ``echelle`` vaut ``1``,
    ``veh_value``, ``exp(offset)`` ou ``veh_value * exp(offset)`` selon ``base_model`` et
    ``model_value_ratio``, et prédit ``severity_bar * echelle`` pour chaque police.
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
        min_severity_floor: float = 0.0,
    ) -> None:
        """Initialise le modèle de sévérité constante non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives.
            include_risk_year: Si True, inclut ``admi_risk_year`` comme variable de contrôle.
            reference_prediction_year: Année de référence utilisée en prédiction sur ``game``.
            base_model: Modèle d'une phase précédente servant d'offset séquentiel.
            model_value_ratio: Indique si la cible est rapportée à ``veh_value``.
            min_severity_floor: Plancher en euros par sinistre appliqué à l'ajustement (0.0 par défaut).
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
            model_value_ratio=model_value_ratio,
            min_severity_floor=min_severity_floor,
        )
        self._severity_bar = None
        if not self._rep_ok():
            raise ValueError("Invalid configuration for BaselineMeanSeverityModel")
        assert self._rep_ok()

    @property
    def severity_bar(self) -> float:
        """Renvoie le niveau moyen de sévérité (ou du ratio) estimé sur le portefeuille."""
        if self._severity_bar is None:
            raise UnfittedModelError("BaselineMeanSeverityModel is not fitted")
        return self._severity_bar

    def _unit_scale(self, dataset: PolicyDataset) -> np.ndarray | float:
        """Renvoie l'échelle unitaire par police associée à ``base_model`` et ``model_value_ratio``."""
        has_base = getattr(self, "_base_model", None) is not None
        use_ratio = bool(getattr(self, "_model_value_ratio", False))
        if not has_base and not use_ratio:
            return 1.0
        if not has_base:
            return np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        exp_off = np.exp(np.clip(self._total_log_offset(dataset), -30.0, 30.0))
        if not use_ratio:
            return exp_off
        return np.asarray(dataset.column_array("veh_value"), dtype=np.float64) * exp_off

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Calcule ``severity_bar`` sur les polices ayant ``claim_number >= 1``.

        Args:
            prepared_dataset: Sous-ensemble des polices ayant au moins un sinistre.

        Returns:
            Nouvelle instance ajustée de BaselineMeanSeverityModel.

        Raises:
            ValueError: Si le coût total observé des sinistres est nul ou négatif.
        """
        weights = self._severity_weights(prepared_dataset)
        effective_amounts = self._training_average_severity(prepared_dataset) * weights
        total_cost = math.fsum(effective_amounts.tolist())
        if total_cost <= 0.0:
            raise ValueError(
                "total claim cost is zero: "
                "the severity estimate would not be strictly positive"
            )
        scale = self._unit_scale(prepared_dataset)
        total_weighted = math.fsum(weights) if isinstance(scale, float) else math.fsum((weights * scale).tolist())
        return self._fitted_copy(prepared_dataset, _severity_bar=total_cost / total_weighted)

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie ``severity_bar`` modulé le cas échéant par ``veh_value`` et ``base_model``.

        Args:
            dataset: Jeu de données à prédire.

        Returns:
            Tableau NumPy 1D des coûts moyens prédits.
        """
        assert self._severity_bar is not None
        scale = self._unit_scale(dataset)
        if isinstance(scale, float):
            return np.full(dataset.size(), self._severity_bar, dtype=np.float64)
        return np.asarray(self._severity_bar * scale, dtype=np.float64)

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

