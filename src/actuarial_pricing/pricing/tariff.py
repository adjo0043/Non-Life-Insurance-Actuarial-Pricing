"""Assemblage des modèles de fréquence et de sévérité pour le calcul de la prime technique."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import (
    EmptyDatasetError,
    UnfittedModelError,
)
from actuarial_pricing.modeling.base import (
    ActuarialModel,
    FrequencyModel,
    SeverityModel,
)

__all__ = ["TechnicalTariffEngine"]


class _UnfittedTariffModelError(UnfittedModelError, ValueError):
    """Erreur levée lorsqu'un modèle non entraîné est fourni à TechnicalTariffEngine."""


class _TariffTypeError(TypeError, ValueError):
    """Erreur levée lorsqu'un composant tarifaire n'a pas le type attendu."""


def _is_positive_finite_real(x: object) -> bool:
    """Renvoie True si x est un nombre réel fini strictement positif (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and float(x) > 0.0


@dataclass(frozen=True)
class TechnicalTariffEngine:
    """Moteur de tarification combinant un modèle de fréquence et un modèle de sévérité.

    Formules appliquées pour chaque police :
    - ``frequence = freq_model.predict(dataset)``
    - ``severite = sev_model.predict(dataset)`` (ou ``sev_model + propensity_model * excess_sev_model``
      lorsqu'une couche de grands sinistres est renseignée)
    - ``prime_pure = frequence * severite``
    - ``prime_technique = calibration_factor * prime_pure``

    Args:
        freq_model: Modèle de fréquence entraîné.
        sev_model: Modèle de sévérité (de base / attritionnelle) entraîné.
        propensity_model: Modèle optionnel de propension à dépasser le seuil de grand sinistre.
        excess_sev_model: Modèle optionnel de sévérité d'excès au-delà du seuil de grand sinistre.
        calibration_factor: Facteur multiplicatif d'équilibre global (> 0.0, par défaut 1.0).
    """

    freq_model: FrequencyModel
    sev_model: SeverityModel
    propensity_model: Optional[ActuarialModel] = None
    excess_sev_model: Optional[SeverityModel] = None
    calibration_factor: float = 1.0

    def __post_init__(self) -> None:
        """Convertit ``calibration_factor`` en flottant et vérifie la validité des composants."""
        if isinstance(self.calibration_factor, int) and not isinstance(self.calibration_factor, bool):
            object.__setattr__(self, "calibration_factor", float(self.calibration_factor))
        if not self._rep_ok():
            self._raise_rep_violation()

    def _raise_rep_violation(self) -> None:
        """Lève l'exception correspondant au premier paramètre invalide détecté."""
        required_models = (
            ("freq_model", self.freq_model, FrequencyModel),
            ("sev_model", self.sev_model, SeverityModel),
        )
        for name, model, expected_cls in required_models:
            if not isinstance(model, expected_cls):
                raise _TariffTypeError(
                    f"{name} must be an instance of {expected_cls.__name__}, got {type(model).__name__}"
                )
            if not model.is_fitted:
                raise _UnfittedTariffModelError(f"{name} ({type(model).__name__}) must be fitted before tariff assembly")
            if not model._rep_ok():
                raise ValueError(f"{name} violates its internal representation invariant _rep_ok()")

        if (self.propensity_model is None) != (self.excess_sev_model is None):
            raise ValueError(
                "propensity_model and excess_sev_model must either both be None or both be provided; "
                f"got propensity_model={self.propensity_model!r}, excess_sev_model={self.excess_sev_model!r}"
            )

        if self.propensity_model is not None and self.excess_sev_model is not None:
            if not isinstance(self.propensity_model, ActuarialModel):
                raise _TariffTypeError(
                    f"propensity_model must be an ActuarialModel, got {type(self.propensity_model).__name__}"
                )
            if not self.propensity_model.is_fitted:
                raise _UnfittedTariffModelError("propensity_model must be fitted before tariff assembly")
            if not self.propensity_model._rep_ok():
                raise ValueError("propensity_model violates its internal representation invariant _rep_ok()")

            if not isinstance(self.excess_sev_model, SeverityModel):
                raise _TariffTypeError(
                    f"excess_sev_model must be a SeverityModel, got {type(self.excess_sev_model).__name__}"
                )
            if not self.excess_sev_model.is_fitted:
                raise _UnfittedTariffModelError("excess_sev_model must be fitted before tariff assembly")
            if not self.excess_sev_model._rep_ok():
                raise ValueError("excess_sev_model violates its internal representation invariant _rep_ok()")

        if not isinstance(self.calibration_factor, (int, float)) or isinstance(self.calibration_factor, bool):
            raise _TariffTypeError(
                f"calibration_factor must be a finite float > 0.0, got {type(self.calibration_factor).__name__}"
            )
        if not _is_positive_finite_real(self.calibration_factor):
            raise ValueError(
                f"calibration_factor must be a finite real > 0.0, got {self.calibration_factor!r}"
            )

    def _rep_ok(self) -> bool:
        """Vérifie que tous les modèles fournis sont entraînés et que le facteur de calibration est > 0."""
        if not (
            isinstance(self.freq_model, FrequencyModel)
            and self.freq_model.is_fitted
            and self.freq_model._rep_ok()
        ):
            return False
        if not (
            isinstance(self.sev_model, SeverityModel)
            and self.sev_model.is_fitted
            and self.sev_model._rep_ok()
        ):
            return False
        if (self.propensity_model is None) != (self.excess_sev_model is None):
            return False
        if self.propensity_model is not None and self.excess_sev_model is not None:
            if not (
                isinstance(self.propensity_model, ActuarialModel)
                and self.propensity_model.is_fitted
                and self.propensity_model._rep_ok()
            ):
                return False
            if not (
                isinstance(self.excess_sev_model, SeverityModel)
                and self.excess_sev_model.is_fitted
                and self.excess_sev_model._rep_ok()
            ):
                return False
        return _is_positive_finite_real(self.calibration_factor)

    @staticmethod
    def _validate_dataset(dataset: PolicyDataset) -> None:
        """Vérifie que ``dataset`` est un PolicyDataset non vide."""
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("cannot predict premiums on an empty PolicyDataset")

    def predict_frequency(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police du jeu de données.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D de fréquences prédites strictement positives.

        Raises:
            TypeError: Si ``dataset`` n'est pas un PolicyDataset.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_dataset(dataset)
        assert self._rep_ok(), "TechnicalTariffEngine rep invariant violated before predict_frequency()"
        freq_preds = np.asarray(self.freq_model.predict(dataset), dtype=np.float64)
        assert freq_preds.shape == (dataset.size(),) and bool(np.all(np.isfinite(freq_preds) & (freq_preds > 0.0)))
        return freq_preds

    def predict_severity(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre attendu pour chaque police du jeu de données.

        Si une couche de grands sinistres est présente, renvoie
        ``severite_base + propension * severite_exces``.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D de sévérités prédites strictement positives.

        Raises:
            TypeError: Si ``dataset`` n'est pas un PolicyDataset.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_dataset(dataset)
        assert self._rep_ok(), "TechnicalTariffEngine rep invariant violated before predict_severity()"
        sev_preds = self.sev_model.predict(dataset)
        if self.propensity_model is not None and self.excess_sev_model is not None:
            prop_preds = self.propensity_model.predict(dataset)
            excess_preds = self.excess_sev_model.predict(dataset)
            total_sev = np.asarray(sev_preds + prop_preds * excess_preds, dtype=np.float64)
        else:
            total_sev = np.asarray(sev_preds, dtype=np.float64)
        assert total_sev.shape == (dataset.size(),) and bool(np.all(np.isfinite(total_sev) & (total_sev > 0.0)))
        return total_sev

    def predict_technical_premium(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit la prime technique calibrée ``calibration_factor * frequence * severite``.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D des primes techniques prédites (en euros).

        Raises:
            TypeError: Si ``dataset`` n'est pas un PolicyDataset.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_dataset(dataset)
        assert self._rep_ok(), "TechnicalTariffEngine rep invariant violated before predict_technical_premium()"
        tech_premium = np.asarray(
            self.calibration_factor * (self.predict_frequency(dataset) * self.predict_severity(dataset)),
            dtype=np.float64,
        )
        assert tech_premium.shape == (dataset.size(),) and bool(
            np.all(np.isfinite(tech_premium) & (tech_premium > 0.0))
        )
        return tech_premium

    def predict_annual_technical_premium(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit la prime technique annuelle, c'est-à-dire pour une exposition d'un an (``e_i = 1``).

        ``predict_technical_premium`` renvoie la prime de la période observée ``e_i``. Avec un
        coefficient d'exposition estimé (``beta_e != 1``), la prime de la période n'est pas
        proportionnelle à ``e_i`` : ``prime(e) = prime(1) * e ** beta_e``.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D des primes techniques annuelles (en euros).
        """
        self._validate_dataset(dataset)
        return self.predict_technical_premium(dataset.with_exposure(1.0))

    def with_recalibrated_factor(self, new_factor: float) -> "TechnicalTariffEngine":
        """Renvoie un nouveau moteur tarifaire avec un facteur de calibration mis à jour.

        Args:
            new_factor: Nouveau facteur multiplicatif strictement positif.

        Returns:
            Nouvelle instance de TechnicalTariffEngine.

        Raises:
            TypeError: Si ``new_factor`` n'est pas un nombre réel.
            ValueError: Si ``new_factor <= 0.0`` ou est non fini.
        """
        assert self._rep_ok(), "TechnicalTariffEngine rep invariant violated before with_recalibrated_factor()"
        recalibrated = dataclasses.replace(self, calibration_factor=new_factor)
        assert recalibrated._rep_ok(), "TechnicalTariffEngine rep invariant violated after with_recalibrated_factor()"
        return recalibrated
