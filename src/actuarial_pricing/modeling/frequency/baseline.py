"""Modèle de référence de fréquence constante proportionnelle à l'exposition."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, FrequencyModel

__all__ = ["BaselineExposureFrequencyModel"]


class BaselineExposureFrequencyModel(FrequencyModel):
    """Modèle de fréquence constante proportionnelle à l'exposition.

    Estime la fréquence annuelle moyenne du portefeuille
    ``lambda_bar = sum(claim_number) / sum(exposition)`` et prédit
    ``lambda_bar * exposition`` pour chaque police.
    """

    _lambda_bar: Optional[float]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
    ) -> None:
        """Initialise le modèle de fréquence constante non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives.
            include_risk_year: Si True, inclut ``admi_risk_year`` comme variable de contrôle.
            reference_prediction_year: Année de référence utilisée en prédiction sur ``game``.
            base_model: Modèle d'une phase précédente servant d'offset séquentiel.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
        )
        self._lambda_bar = None
        if not self._rep_ok():
            raise ValueError("Invalid configuration for BaselineExposureFrequencyModel")
        assert self._rep_ok()

    @property
    def lambda_bar(self) -> float:
        """Renvoie la fréquence annuelle moyenne ajustée sur le portefeuille."""
        if self._lambda_bar is None:
            raise UnfittedModelError("BaselineExposureFrequencyModel is not fitted")
        return self._lambda_bar

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Calcule la fréquence moyenne ``lambda_bar = sum(claim_number) / sum(exp(offset))``.

        Args:
            prepared_dataset: Jeu de données d'entraînement contenant toutes les polices.

        Returns:
            Nouvelle instance ajustée de BaselineExposureFrequencyModel.

        Raises:
            ValueError: Si aucun sinistre n'est observé dans l'échantillon d'entraînement.
        """
        total_claims = math.fsum(self._claim_counts(prepared_dataset))
        if getattr(self, "_base_model", None) is None:
            total_volume = math.fsum(self._exposure(prepared_dataset))
        else:
            total_volume = math.fsum(np.exp(np.clip(self._total_log_offset(prepared_dataset), -30.0, 30.0)).tolist())
        if total_claims <= 0.0:
            raise ValueError(
                "no claim in the training sample: "
                "the claim frequency estimate would not be strictly positive"
            )
        return self._fitted_copy(prepared_dataset, _lambda_bar=total_claims / total_volume)

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres ``lambda_bar * exp(offset)`` pour chaque police.

        Args:
            dataset: Jeu de données à prédire.

        Returns:
            Tableau NumPy 1D des nombres de sinistres attendus.
        """
        assert self._lambda_bar is not None
        if getattr(self, "_base_model", None) is None:
            return self._lambda_bar * self._exposure(dataset)
        return self._lambda_bar * np.exp(np.clip(self._total_log_offset(dataset), -30.0, 30.0))

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence de ``_lambda_bar`` avec l'état d'entraînement."""
        if not super()._rep_ok():
            return False
        if not self._is_fitted:
            return self._lambda_bar is None
        return (
            isinstance(self._lambda_bar, (int, float))
            and not isinstance(self._lambda_bar, bool)
            and math.isfinite(self._lambda_bar)
            and float(self._lambda_bar) > 0.0
        )

