"""Squelette du modèle GLM de Poisson pour la fréquence des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, FrequencyModel

__all__ = ["PoissonGLMFrequencyModel"]


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


class PoissonGLMFrequencyModel(FrequencyModel):
    """Modèle linéaire généralisé (GLM) de Poisson à lien logarithmique pour la fréquence.

    Modélise ``log(nb_attendu) = log(exposition) + beta_0 + sum(beta_j * x_ij)`` sur
    l'ensemble des polices observées.
    """

    distribution: ClassVar[str] = "poisson"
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
    ) -> None:
        """Initialise un modèle GLM de Poisson pour la fréquence.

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

        Raises:
            ValueError: Si un hyperparamètre est hors bornes.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
        )
        self._alpha = alpha
        self._l1_ratio = l1_ratio
        self._max_iter = max_iter
        self._tol = tol
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for PoissonGLMFrequencyModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {"alpha": self._alpha, "l1_ratio": self._l1_ratio, "max_iter": self._max_iter, "tol": self._tol}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GLM de Poisson sur toutes les polices d'entraînement.

        À coder dans la phase de modélisation :
        - Construire la matrice de régression à partir de ``self.features`` (en choisissant
          la modalité la plus exposée comme catégorie de référence pour les variables catégorielles).
        - Passer ``offset = log(exposition)`` via ``self._total_log_offset(prepared_dataset)``.
        - Estimer les coefficients ``beta`` par maximum de vraisemblance de Poisson sur la cible
          ``claim_number`` et retourner une instance marquée comme entraînée via ``self._fitted_copy(...)``.
        """
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police.

        À coder dans la phase de modélisation :
        - Évaluer le prédicteur linéaire ``eta = beta_0 + sum(beta_j * x_ij)`` sur ``dataset``.
        - Ajouter ``offset = log(exposition)`` via ``self._total_log_offset(dataset)`` et retourner
          ``exp(eta + offset)`` pour obtenir un nombre attendu de sinistres strictement positif.
        """
        raise NotImplementedError("À implémenter dans la phase de modélisation")

    def _rep_ok(self) -> bool:
        """Vérifie la validité des hyperparamètres du GLM de Poisson."""
        return (
            super()._rep_ok()
            and _is_real(self._alpha, 0.0)
            and _is_real(self._l1_ratio, 0.0, 1.0)
            and _is_int(self._max_iter, 1)
            and _is_real(self._tol, 0.0, low_open=True)
        )

