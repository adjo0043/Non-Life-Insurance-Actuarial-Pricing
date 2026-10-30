"""Squelette du modèle GLM Gamma pour la sévérité (coût moyen) des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

__all__ = ["GammaGLMSeverityModel"]


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


class GammaGLMSeverityModel(SeverityModel):
    """Modèle linéaire généralisé (GLM) Gamma à lien logarithmique pour la sévérité.

    Modélise le coût moyen par sinistre ``claim_amount / claim_number`` sur le sous-ensemble
    des polices sinistrées (``claim_number >= 1``), pondéré par ``claim_number``.
    """

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        alpha: float = 0.0,
        l1_ratio: float = 0.0,
        max_iter: int = 100,
        tol: float = 1e-8,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
    ) -> None:
        """Initialise un modèle GLM Gamma pour la sévérité.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            alpha: Coefficient de régularisation (>= 0.0).
            l1_ratio: Part de pénalisation L1 dans [0.0, 1.0].
            max_iter: Nombre maximal d'itérations (>= 1).
            tol: Tolérance de convergence (> 0.0).
            include_risk_year: Inclut ``admi_risk_year`` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction sur ``game``.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Si True, modélise le ratio ``severite / veh_value``.

        Raises:
            ValueError: Si un hyperparamètre est hors bornes.
        """
        super().__init__(
            phase, features, include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year, base_model=base_model,
            model_value_ratio=model_value_ratio,
        )
        self._alpha = alpha
        self._l1_ratio = l1_ratio
        self._max_iter = max_iter
        self._tol = tol
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GammaGLMSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {"alpha": self._alpha, "l1_ratio": self._l1_ratio, "max_iter": self._max_iter, "tol": self._tol}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GLM Gamma sur les polices sinistrées (``claim_number >= 1``).

        À coder dans la phase de modélisation :
        - ``prepared_dataset`` est déjà filtré sur ``claim_number >= 1`` par ``SeverityModel``.
        - Extraire la cible ``self._observed_target(prepared_dataset)`` (coût moyen
          ``claim_amount / claim_number``) et les poids ``self._severity_weights(prepared_dataset)``
          égaux à ``claim_number``, puis retourner une copie ajustée via ``self._fitted_copy(...)``.
        """
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police.

        À coder dans la phase de modélisation :
        - Évaluer ``exp(eta + self._total_log_offset(dataset))`` sur ``dataset`` (multiplié par
          ``veh_value`` si ``self.model_value_ratio`` est True).
        """
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _rep_ok(self) -> bool:
        """Vérifie la validité des hyperparamètres du GLM Gamma."""
        return (
            super()._rep_ok()
            and _is_real(self._alpha, 0.0)
            and _is_real(self._l1_ratio, 0.0, 1.0)
            and _is_int(self._max_iter, 1)
            and _is_real(self._tol, 0.0, low_open=True)
        )
