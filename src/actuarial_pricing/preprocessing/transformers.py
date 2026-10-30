"""Transformateurs de variables pour préparer les données avant la modélisation."""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError, UnfittedModelError
from actuarial_pricing.domain.policy import PolicyRecord
from actuarial_pricing.domain.primitives import DRIVER_AGE_RANGE

__all__ = [
    "UNSEEN_CATEGORY_TOKEN",
    "CategoryHarmonizer",
    "DriverAgeCapper",
    "FeatureTransformer",
    "MissingValueImputer",
    "extract_capping_and_missingness_indicators",
    "extract_flg_driv_m_age",
    "extract_flg_missing_ycf",
    "extract_flg_veh_age",
]

# Modalité par défaut attribuée aux catégories jamais vues à l'entraînement.
UNSEEN_CATEGORY_TOKEN: Final[str] = "_OTHER_OR_UNSEEN_"


def _is_int(x: object) -> bool:
    """Renvoie True si x est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_real(x: object) -> bool:
    """Renvoie True si x est un nombre réel fini (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_clean_str(x: object) -> bool:
    """Renvoie True si x est une chaîne non vide sans espaces superflus aux extrémités."""
    return isinstance(x, str) and bool(x) and x == x.strip()


def _is_valid_category_set(categories: object) -> bool:
    """Renvoie True si categories est un frozenset de chaînes propres."""
    return isinstance(categories, frozenset) and all(_is_clean_str(item) for item in categories)


class FeatureTransformer(ABC):
    """Classe de base pour les transformateurs de variables."""

    _is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Indique si le transformateur a déjà été ajusté sur un jeu d'entraînement."""
        return self._is_fitted

    def fit(self, dataset: PolicyDataset) -> Self:
        """Ajuste les paramètres du transformateur sur un jeu de données.

        Args:
            dataset: Jeu de données d'entraînement non vide.

        Returns:
            Une nouvelle instance ajustée du transformateur.

        Raises:
            TypeError: Si dataset n'est pas un PolicyDataset.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("Cannot fit FeatureTransformer on an empty PolicyDataset.")
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated prior to fit()."
        fitted = self._fit_impl(dataset)
        assert fitted._is_fitted, f"{type(self).__name__}._fit_impl() must set _is_fitted=True."
        assert fitted._rep_ok(), f"{type(self).__name__} rep invariant violated after fit()."
        return fitted

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Applique la transformation à toutes les polices d'un jeu de données.

        Args:
            dataset: Jeu de données non vide à transformer.

        Returns:
            Un nouveau PolicyDataset contenant les polices transformées.

        Raises:
            UnfittedModelError: Si le transformateur n'a pas encore été ajusté.
            TypeError: Si dataset n'est pas un PolicyDataset.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        if not self._is_fitted:
            raise UnfittedModelError(
                f"{type(self).__name__} must be fitted via fit() before calling transform_dataset()."
            )
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("Cannot transform an empty PolicyDataset.")
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated prior to transform_dataset()."
        pre_missing_ycf = np.array(dataset.column_array("flg_missing_ycf"), dtype=np.float64, copy=True)
        pre_missing_ycf.flags.writeable = False
        transformed_records = [self.transform_record(record) for record in dataset]
        result = PolicyDataset(transformed_records)
        result._col_cache["flg_missing_ycf"] = pre_missing_ycf
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated after transform_dataset()."
        return result

    @abstractmethod
    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Implémentation interne de l'ajustement propre à chaque sous-classe."""
        raise NotImplementedError

    @abstractmethod
    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Transforme une police individuelle et renvoie une nouvelle instance."""
        raise NotImplementedError

    @abstractmethod
    def _rep_ok(self) -> bool:
        """Vérifie la cohérence interne des attributs du transformateur."""
        raise NotImplementedError


@dataclass(frozen=True)
class DriverAgeCapper(FeatureTransformer):
    """Transformateur plafonnant l'âge des conducteurs dans l'intervalle [min_age, max_age].

    Args:
        min_age: Âge minimum (par défaut 18 ans).
        max_age: Âge maximum (par défaut 80 ans).
    """

    min_age: int = 18
    max_age: int = 80
    _is_fitted: bool = False

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Marque le transformateur comme ajusté."""
        return dataclasses.replace(self, _is_fitted=True)

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Renvoie une nouvelle police avec les âges des conducteurs ramenés dans [min_age, max_age].

        Args:
            record: Police à transformer.

        Returns:
            Police avec profil conducteur mis à jour.

        Raises:
            TypeError: Si record n'est pas un PolicyRecord.
            ValueError: Si min_age > max_age.
        """
        if not isinstance(record, PolicyRecord):
            raise TypeError(f"record must be a PolicyRecord, got {type(record).__name__}")
        capped_driver = record.driver.with_capped_age(min_age=self.min_age, max_age=self.max_age)
        if capped_driver == record.driver:
            return record
        return dataclasses.replace(record, driver=capped_driver)

    def _rep_ok(self) -> bool:
        """Vérifie que les bornes d'âge sont cohérentes."""
        if not isinstance(self._is_fitted, bool):
            return False
        if not (_is_int(self.min_age) and _is_int(self.max_age)):
            return False
        lo, hi = DRIVER_AGE_RANGE
        return lo <= self.min_age <= self.max_age <= hi


@dataclass(frozen=True)
class CategoryHarmonizer(FeatureTransformer):
    """Transformateur mémorisant les modalités des variables catégorielles du véhicule.

    Lors de la transformation, toute modalité absente de l'entraînement est remplacée
    par ``"_OTHER_OR_UNSEEN_"`` pour éviter les erreurs de prédiction.
    """

    known_veh_make: frozenset[str] = field(default_factory=frozenset)
    known_veh_fuel: frozenset[str] = field(default_factory=frozenset)
    known_veh_type: frozenset[str] = field(default_factory=frozenset)
    known_veh_use: frozenset[str] = field(default_factory=frozenset)
    _is_fitted: bool = False

    UNSEEN_TOKEN: Final[str] = UNSEEN_CATEGORY_TOKEN

    @property
    def known_categories(self) -> Mapping[str, frozenset[str]]:
        """Renvoie un dictionnaire en lecture seule des modalités connues par variable."""
        return MappingProxyType(
            {
                "veh_make": self.known_veh_make,
                "veh_fuel": self.known_veh_fuel,
                "veh_type": self.known_veh_type,
                "veh_use": self.known_veh_use,
            }
        )

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Relève les modalités observées pour la marque, le carburant, le type et l'usage."""
        makes = frozenset(r.vehicle.veh_make for r in dataset)
        fuels = frozenset(r.vehicle.veh_fuel for r in dataset)
        types = frozenset(r.vehicle.veh_type for r in dataset)
        uses = frozenset(r.vehicle.veh_use for r in dataset)
        return dataclasses.replace(
            self,
            known_veh_make=makes,
            known_veh_fuel=fuels,
            known_veh_type=types,
            known_veh_use=uses,
            _is_fitted=True,
        )

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Remplace toute modalité véhicule inconnue par ``"_OTHER_OR_UNSEEN_"``.

        Args:
            record: Police à harmoniser.

        Returns:
            Nouvelle police dont les modalités inconnues ont été regroupées.

        Raises:
            UnfittedModelError: Si le transformateur n'a pas été ajusté.
            TypeError: Si record n'est pas un PolicyRecord.
        """
        if not self._is_fitted:
            raise UnfittedModelError(
                "CategoryHarmonizer must be fitted before calling transform_record()."
            )
        if not isinstance(record, PolicyRecord):
            raise TypeError(f"record must be a PolicyRecord, got {type(record).__name__}")

        veh = record.vehicle
        new_make = veh.veh_make if veh.veh_make in self.known_veh_make else UNSEEN_CATEGORY_TOKEN
        new_fuel = veh.veh_fuel if veh.veh_fuel in self.known_veh_fuel else UNSEEN_CATEGORY_TOKEN
        new_type = veh.veh_type if veh.veh_type in self.known_veh_type else UNSEEN_CATEGORY_TOKEN
        new_use = veh.veh_use if veh.veh_use in self.known_veh_use else UNSEEN_CATEGORY_TOKEN

        if (
            new_make == veh.veh_make
            and new_fuel == veh.veh_fuel
            and new_type == veh.veh_type
            and new_use == veh.veh_use
        ):
            return record

        harmonized_vehicle = dataclasses.replace(
            veh,
            veh_make=new_make,
            veh_fuel=new_fuel,
            veh_type=new_type,
            veh_use=new_use,
        )
        return dataclasses.replace(record, vehicle=harmonized_vehicle)

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des ensembles de modalités connues."""
        if not isinstance(self._is_fitted, bool):
            return False
        sets = (
            self.known_veh_make,
            self.known_veh_fuel,
            self.known_veh_type,
            self.known_veh_use,
        )
        if not all(_is_valid_category_set(s) for s in sets):
            return False
        if self._is_fitted:
            return all(len(s) > 0 for s in sets)
        return all(len(s) == 0 for s in sets)


@dataclass(frozen=True)
class MissingValueImputer(FeatureTransformer):
    """Transformateur imputant les valeurs manquantes par la médiane observée à l'entraînement."""

    median_claim_free_years: Optional[float] = None
    median_young_driver_age: Optional[float] = None
    _is_fitted: bool = False

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Calcule les médianes de ``veh_years_claim_free`` et ``driv_y_age`` sur le jeu de données."""
        ycf_arr = dataset.column_array("veh_years_claim_free")
        valid_ycf = ycf_arr[~np.isnan(ycf_arr)]
        med_ycf = float(np.median(valid_ycf)) if valid_ycf.size > 0 else 0.0
        med_ycf = max(0.0, med_ycf)

        ya_arr = dataset.column_array("driv_y_age")
        valid_ya = ya_arr[~np.isnan(ya_arr)]
        lo, hi = DRIVER_AGE_RANGE
        med_ya = float(np.clip(np.median(valid_ya), float(lo), float(hi))) if valid_ya.size > 0 else 20.0

        return dataclasses.replace(
            self,
            median_claim_free_years=med_ycf,
            median_young_driver_age=med_ya,
            _is_fitted=True,
        )

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Remplace les valeurs manquantes de ``veh_years_claim_free`` et ``driv_y_age`` par les médianes.

        Args:
            record: Police à imputer.

        Returns:
            Nouvelle police avec les valeurs manquantes complétées.

        Raises:
            UnfittedModelError: Si l'imputeur n'est pas ajusté.
            TypeError: Si record n'est pas un PolicyRecord.
        """
        if not self._is_fitted:
            raise UnfittedModelError(
                "MissingValueImputer must be fitted before calling transform_record()."
            )
        if not isinstance(record, PolicyRecord):
            raise TypeError(f"record must be a PolicyRecord, got {type(record).__name__}")
        assert self.median_claim_free_years is not None
        assert self.median_young_driver_age is not None

        veh = record.vehicle
        drv = record.driver
        new_veh = veh
        new_drv = drv

        if veh.veh_years_claim_free is None:
            imputed_ycf = max(0, int(round(float(self.median_claim_free_years))))
            new_veh = dataclasses.replace(veh, veh_years_claim_free=imputed_ycf)

        if drv.driv_y_add_flg is True and drv.driv_y_age is None:
            lo, hi = DRIVER_AGE_RANGE
            imputed_ya = min(max(int(round(float(self.median_young_driver_age))), lo), hi)
            new_drv = dataclasses.replace(drv, driv_y_age=imputed_ya)

        if new_veh is veh and new_drv is drv:
            return record
        return dataclasses.replace(record, vehicle=new_veh, driver=new_drv)

    def _rep_ok(self) -> bool:
        """Vérifie la validité des médianes stockées."""
        if not isinstance(self._is_fitted, bool):
            return False
        if not self._is_fitted:
            return self.median_claim_free_years is None and self.median_young_driver_age is None
        if not (_is_finite_real(self.median_claim_free_years) and self.median_claim_free_years >= 0.0):
            return False
        lo, hi = DRIVER_AGE_RANGE
        if not (_is_finite_real(self.median_young_driver_age) and float(lo) <= self.median_young_driver_age <= float(hi)):
            return False
        return True


def _validate_nonempty_dataset(dataset: PolicyDataset) -> None:
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot extract indicator features from an empty PolicyDataset.")


def extract_flg_driv_m_age(
    dataset: PolicyDataset,
    *,
    min_age: int = 18,
    max_age: int = 80,
) -> np.ndarray:
    """Construit l'indicateur ``flg_driv_m_age`` (1.0 si âge <= min_age ou >= max_age, 0.0 sinon).

    Args:
        dataset: Jeu de données non vide.
        min_age: Borne d'âge inférieure.
        max_age: Borne d'âge supérieure.

    Returns:
        Tableau NumPy float64 en lecture seule.
    """
    _validate_nonempty_dataset(dataset)
    if not (_is_int(min_age) and _is_int(max_age)) or min_age > max_age:
        raise ValueError(f"require int min_age <= max_age, got [{min_age!r}, {max_age!r}]")
    ages = dataset.column_array("driv_m_age")
    flg = np.where((ages <= min_age) | (ages >= max_age), 1.0, 0.0).astype(np.float64)
    flg.flags.writeable = False
    return flg


def extract_flg_veh_age(
    dataset: PolicyDataset,
    *,
    max_veh_age: int = 20,
) -> np.ndarray:
    """Construit l'indicateur ``flg_veh_age`` (1.0 si veh_age >= max_veh_age, 0.0 sinon).

    Args:
        dataset: Jeu de données non vide.
        max_veh_age: Seuil d'âge du véhicule.

    Returns:
        Tableau NumPy float64 en lecture seule.
    """
    _validate_nonempty_dataset(dataset)
    if not _is_int(max_veh_age) or max_veh_age < 0:
        raise ValueError(f"max_veh_age must be an int >= 0, got {max_veh_age!r}")
    veh_ages = dataset.column_array("veh_age")
    flg = np.where(veh_ages >= max_veh_age, 1.0, 0.0).astype(np.float64)
    flg.flags.writeable = False
    return flg


def extract_flg_missing_ycf(dataset: PolicyDataset) -> np.ndarray:
    """Construit l'indicateur ``flg_missing_ycf`` (1.0 si veh_years_claim_free était manquant, 0.0 sinon).

    Args:
        dataset: Jeu de données non vide.

    Returns:
        Tableau NumPy float64 en lecture seule.
    """
    _validate_nonempty_dataset(dataset)
    return dataset.column_array("flg_missing_ycf")


def extract_capping_and_missingness_indicators(
    dataset: PolicyDataset,
    *,
    min_driver_age: int = 18,
    max_driver_age: int = 80,
    max_veh_age: int = 20,
) -> Mapping[str, np.ndarray]:
    """Extrait l'ensemble des indicateurs de plafonnement et de valeurs manquantes.

    Args:
        dataset: Jeu de données non vide.
        min_driver_age: Borne inférieure d'âge conducteur.
        max_driver_age: Borne supérieure d'âge conducteur.
        max_veh_age: Seuil d'âge du véhicule.

    Returns:
        Dictionnaire en lecture seule contenant ``flg_driv_m_age``, ``flg_veh_age`` et ``flg_missing_ycf``.
    """
    _validate_nonempty_dataset(dataset)
    return MappingProxyType(
        {
            "flg_driv_m_age": extract_flg_driv_m_age(dataset, min_age=min_driver_age, max_age=max_driver_age),
            "flg_veh_age": extract_flg_veh_age(dataset, max_veh_age=max_veh_age),
            "flg_missing_ycf": extract_flg_missing_ycf(dataset),
        }
    )
