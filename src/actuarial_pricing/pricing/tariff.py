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

__all__ = ["MultiPerilTariffEngine", "TechnicalTariffEngine"]

class _UnfittedTariffModelError(UnfittedModelError, ValueError):
    """Erreur levée lorsqu'un modèle non entraîné est fourni à `TechnicalTariffEngine`."""

class _TariffTypeError(TypeError, ValueError):
    """Erreur levée lorsqu'un composant tarifaire n'a pas le type attendu."""

def _is_positive_finite_real(x: object) -> bool:
    """Renvoie `True` si `x` est un réel fini strictement positif hors booléen."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and float(x) > 0.0

@dataclass(frozen=True)
class TechnicalTariffEngine:
    """Combine un modèle de fréquence, un modèle de sévérité et un facteur d'équilibre pour calculer la prime technique.

    Args:
        freq_model: Modèle de fréquence entraîné.
        sev_model: Modèle de sévérité de base entraîné.
        propensity_model: Modèle optionnel de propension à dépasser le seuil de grand sinistre.
        excess_sev_model: Modèle optionnel de sévérité d'excès au-delà du seuil de grand sinistre.
        calibration_factor: Facteur multiplicatif d'équilibre global strictement positif (1.0 par défaut).
    """

    freq_model: FrequencyModel
    sev_model: SeverityModel
    propensity_model: Optional[ActuarialModel] = None
    excess_sev_model: Optional[SeverityModel] = None
    calibration_factor: float = 1.0

    def __post_init__(self) -> None:
        """Convertit `calibration_factor` en flottant et vérifie la validité des composants."""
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
        """Vérifie que les modèles fournis sont entraînés et que `calibration_factor` est strictement positif."""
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
        """Vérifie que `dataset` est un `PolicyDataset` non vide."""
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
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_dataset(dataset)
        assert self._rep_ok(), "TechnicalTariffEngine rep invariant violated before predict_frequency()"
        freq_preds = np.asarray(self.freq_model.predict(dataset), dtype=np.float64)
        assert freq_preds.shape == (dataset.size(),) and bool(np.all(np.isfinite(freq_preds) & (freq_preds > 0.0)))
        return freq_preds

    def predict_severity(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre attendu pour chaque police, en intégrant la couche d'excès si présente.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D de sévérités prédites strictement positives.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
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
        """Prédit la prime technique calibrée (`calibration_factor * frequence * severite`).

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D des primes techniques prédites en euros.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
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
        """Prédit la prime technique annualisée en évaluant le moteur pour une exposition unitaire (`e_i = 1`).

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D des primes techniques annuelles en euros.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_dataset(dataset)
        return self.predict_technical_premium(dataset.with_exposure(1.0))

    def with_recalibrated_factor(self, new_factor: float) -> "TechnicalTariffEngine":
        """Renvoie un nouveau moteur tarifaire avec un facteur de calibration mis à jour.

        Args:
            new_factor: Nouveau facteur multiplicatif strictement positif.

        Returns:
            Nouvelle instance de `TechnicalTariffEngine`.

        Raises:
            TypeError: Si `new_factor` n'est pas un nombre réel.
            ValueError: Si `new_factor` est inférieur ou égal à 0 ou non fini.
        """
        assert self._rep_ok(), "TechnicalTariffEngine rep invariant violated before with_recalibrated_factor()"
        recalibrated = dataclasses.replace(self, calibration_factor=new_factor)
        assert recalibrated._rep_ok(), "TechnicalTariffEngine rep invariant violated after with_recalibrated_factor()"
        return recalibrated

@dataclass(frozen=True)
class MultiPerilTariffEngine:
    """Assemble les moteurs tarifaires des garanties RC matérielle (`MD`) et RC corporelle (`BI`).

    Args:
        md_engine: Moteur tarifaire entraîné pour les dommages matériels (`TPL_MD`).
        bi_engine: Moteur tarifaire optionnel entraîné pour les dommages corporels (`TPL_BI`).
    """

    md_engine: TechnicalTariffEngine
    bi_engine: Optional[TechnicalTariffEngine] = None

    def __post_init__(self) -> None:
        """Vérifie que les moteurs de périls fournis sont valides et entraînés."""
        if not self._rep_ok():
            if not isinstance(self.md_engine, TechnicalTariffEngine) or not self.md_engine._rep_ok():
                raise _TariffTypeError(
                    f"md_engine must be a valid fitted TechnicalTariffEngine, got {self.md_engine!r}"
                )
            if self.bi_engine is not None and (
                not isinstance(self.bi_engine, TechnicalTariffEngine) or not self.bi_engine._rep_ok()
            ):
                raise _TariffTypeError(
                    f"bi_engine must be None or a valid fitted TechnicalTariffEngine, got {self.bi_engine!r}"
                )

    def _rep_ok(self) -> bool:
        """Vérifie la validité des moteurs tarifaires `md_engine` et `bi_engine`."""
        md_ok = isinstance(self.md_engine, TechnicalTariffEngine) and self.md_engine._rep_ok()
        bi_ok = self.bi_engine is None or (
            isinstance(self.bi_engine, TechnicalTariffEngine) and self.bi_engine._rep_ok()
        )
        return md_ok and bi_ok

    def predict_technical_premium_components(self, dataset: PolicyDataset) -> dict[str, np.ndarray]:
        """Prédit les composantes `md`, `bi` et `total` de la prime technique sur la période observée.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Dictionnaire contenant les tableaux NumPy 1D associés aux clés `md`, `bi` et `total`.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        TechnicalTariffEngine._validate_dataset(dataset)
        assert self._rep_ok(), "MultiPerilTariffEngine rep invariant violated"
        prem_md = self.md_engine.predict_technical_premium(dataset)
        prem_bi = (
            self.bi_engine.predict_technical_premium(dataset)
            if self.bi_engine is not None
            else np.zeros(dataset.size(), dtype=np.float64)
        )
        total = np.asarray(prem_md + prem_bi, dtype=np.float64)
        assert bool(np.all(np.isfinite(total) & (total > 0.0)))
        return {"md": prem_md, "bi": prem_bi, "total": total}

    def predict_technical_premium(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit la prime technique totale (`MD + BI`) sur la période d'exposition observée.

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D des primes techniques totales en euros.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        return self.predict_technical_premium_components(dataset)["total"]

    def predict_annual_technical_premium_components(
        self,
        dataset: PolicyDataset,
        *,
        risk_year: Optional[int] = None,
    ) -> dict[str, np.ndarray]:
        """Prédit les composantes `md`, `bi` et `total` de la prime technique pour une exposition d'un an.

        Args:
            dataset: Jeu de données non vide.
            risk_year: Année de risque cible optionnelle appliquée avant prédiction.

        Returns:
            Dictionnaire contenant les tableaux NumPy 1D associés aux clés `md`, `bi` et `total`.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        TechnicalTariffEngine._validate_dataset(dataset)
        eval_ds = dataset.with_exposure(1.0)
        if risk_year is not None:
            eval_ds = eval_ds.with_risk_year(risk_year)
        return self.predict_technical_premium_components(eval_ds)

    def predict_annual_technical_premium(
        self,
        dataset: PolicyDataset,
        *,
        risk_year: Optional[int] = None,
    ) -> np.ndarray:
        """Prédit la prime technique annuelle totale (`MD + BI`) pour une exposition d'un an.

        Args:
            dataset: Jeu de données non vide.
            risk_year: Année de risque cible optionnelle appliquée avant prédiction.

        Returns:
            Tableau NumPy 1D des primes techniques annuelles totales en euros.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        return self.predict_annual_technical_premium_components(dataset, risk_year=risk_year)["total"]

    def with_recalibrated_factors(
        self,
        *,
        md_factor: Optional[float] = None,
        bi_factor: Optional[float] = None,
    ) -> "MultiPerilTariffEngine":
        """Renvoie une nouvelle instance avec les facteurs d'équilibre `MD` et/ou `BI` mis à jour.

        Args:
            md_factor: Nouveau facteur de calibration pour `md_engine`, ou `None` pour le conserver.
            bi_factor: Nouveau facteur de calibration pour `bi_engine`, ou `None` pour le conserver.

        Returns:
            Nouvelle instance de `MultiPerilTariffEngine`.

        Raises:
            ValueError: Si `bi_factor` est fourni alors que `bi_engine` est `None`, ou si un facteur est invalide.
        """
        assert self._rep_ok()
        new_md = self.md_engine if md_factor is None else self.md_engine.with_recalibrated_factor(md_factor)
        if self.bi_engine is None:
            if bi_factor is not None:
                raise ValueError("cannot set bi_factor when bi_engine is None")
            new_bi = None
        else:
            new_bi = self.bi_engine if bi_factor is None else self.bi_engine.with_recalibrated_factor(bi_factor)
        out = MultiPerilTariffEngine(md_engine=new_md, bi_engine=new_bi)
        assert out._rep_ok()
        return out
