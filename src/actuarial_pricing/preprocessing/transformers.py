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
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError, UnfittedModelError
from actuarial_pricing.domain.policy import PolicyRecord
from actuarial_pricing.domain.primitives import (
    DRIVER_AGE_CAPPING_BOUNDS,
    DRIVER_AGE_RANGE,
    VEHICLE_AGE_CAP,
    DriverProfile,
)

__all__ = [
    "QuantileClipper",
    "UNSEEN_CATEGORY_TOKEN",
    "CategoryHarmonizer",
    "DriverAgeCapper",
    "FeatureTransformer",
    "MissingValueImputer",
    "UpperBoundCapper",
    "extract_capping_and_missingness_indicators",
    "extract_flg_driv_m_age",
    "extract_flg_driv_y_age",
    "extract_flg_missing_ycf",
    "extract_flg_veh_age",
]

# Modalité de remplacement pour les catégories rares ou inconnues à l'entraînement.
UNSEEN_CATEGORY_TOKEN: Final[str] = "_OTHER_OR_UNSEEN_"

def _is_int(x: object) -> bool:
    """Renvoie `True` si `x` est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)

def _is_finite_real(x: object) -> bool:
    """Renvoie `True` si `x` est un réel fini hors booléen."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _is_clean_str(x: object) -> bool:
    """Renvoie `True` si `x` est une chaîne non vide sans espaces en bordure."""
    return isinstance(x, str) and bool(x) and x == x.strip()

def _is_valid_category_set(categories: object) -> bool:
    """Renvoie `True` si `categories` est un `frozenset` de chaînes propres."""
    return isinstance(categories, frozenset) and all(_is_clean_str(item) for item in categories)

class FeatureTransformer(ABC):
    """Classe de base abstraite pour les transformateurs de variables."""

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
            Nouvelle instance ajustée du transformateur.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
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

    def _validate_transform_dataset(self, dataset: PolicyDataset) -> None:
        """Valide l'état du transformateur et du jeu de données avant transformation."""
        if not self._is_fitted:
            raise UnfittedModelError(
                f"{type(self).__name__} must be fitted via fit() before calling transform_dataset()."
            )
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("Cannot transform an empty PolicyDataset.")
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated prior to transform_dataset()."

    def _build_transformed_dataset(
        self,
        source: PolicyDataset,
        records: list[PolicyRecord],
        modified_cols: Mapping[str, np.ndarray],
        extra_indicators: Optional[Mapping[str, Optional[np.ndarray]]] = None,
    ) -> PolicyDataset:
        """Construit le jeu transformé en propageant les colonnes inchangées et les indicateurs."""
        pre_missing_ycf = source._col_cache.get("flg_missing_ycf")
        if pre_missing_ycf is None:
            source.column_array("flg_missing_ycf")
            pre_missing_ycf = source._col_cache["flg_missing_ycf"]
        result = PolicyDataset._from_trusted(records, id_set=source._id_set, check_rep=False)
        result._propagate_unchanged_from(source, frozenset(modified_cols))
        for col, arr in modified_cols.items():
            out_arr = np.array(arr, copy=True) if (arr.base is not None or arr is source._col_cache.get(col)) else np.asarray(arr)
            out_arr.flags.writeable = False
            result._col_cache[col] = out_arr
        result._col_cache["flg_missing_ycf"] = pre_missing_ycf
        if extra_indicators:
            for col, ind_arr in extra_indicators.items():
                if ind_arr is not None:
                    if ind_arr.flags.writeable:
                        ind_arr = np.array(ind_arr, copy=True)
                        ind_arr.flags.writeable = False
                    result._col_cache[col] = ind_arr
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated after transform_dataset()."
        return result

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Applique la transformation à toutes les polices d'un jeu de données.

        Args:
            dataset: Jeu de données non vide à transformer.

        Returns:
            Nouveau `PolicyDataset` contenant les polices transformées.

        Raises:
            UnfittedModelError: Si le transformateur n'a pas encore été ajusté.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_transform_dataset(dataset)
        pre_missing_ycf = np.array(dataset.column_array("flg_missing_ycf"), dtype=np.float64, copy=True)
        pre_missing_ycf.flags.writeable = False
        pre_flg_driv_age = dataset._col_cache.get("flg_driv_m_age")
        pre_flg_driv_y_age = dataset._col_cache.get("flg_driv_y_age")
        pre_flg_veh_age = dataset._col_cache.get("flg_veh_age")
        transformed_records = [self.transform_record(record) for record in dataset]
        result = PolicyDataset._from_trusted(transformed_records, id_set=dataset._id_set, check_rep=False)
        result._col_cache["flg_missing_ycf"] = pre_missing_ycf
        if pre_flg_driv_age is not None:
            result._col_cache["flg_driv_m_age"] = pre_flg_driv_age
        if pre_flg_driv_y_age is not None:
            result._col_cache["flg_driv_y_age"] = pre_flg_driv_y_age
        if pre_flg_veh_age is not None:
            result._col_cache["flg_veh_age"] = pre_flg_veh_age
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated after transform_dataset()."
        return result

    @abstractmethod
    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Implémente l'ajustement interne propre à chaque sous-classe."""
        raise NotImplementedError

    @abstractmethod
    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Transforme une police individuelle et renvoie une nouvelle instance.

        Args:
            record: Police à transformer.

        Returns:
            Nouvelle police transformée.
        """
        raise NotImplementedError

    @abstractmethod
    def _rep_ok(self) -> bool:
        """Vérifie la cohérence interne des attributs du transformateur."""
        raise NotImplementedError

# Colonnes numériques explicatives pour lesquelles des médianes de secours sont calculées.
_FALLBACK_NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "driv_m_age",
    "veh_age",
    "veh_power",
    "veh_value",
    "veh_weight",
    "veh_seats",
    "cont_seniority",
)

# Variables plafonnables par UpperBoundCapper et sous-objet porteur sur la police.
_CAPPABLE_FEATURES: Final[Mapping[str, Optional[str]]] = MappingProxyType({"veh_age": "vehicle", "cont_seniority": None})

@dataclass(frozen=True)
class UpperBoundCapper(FeatureTransformer):
    """Plafonne des variables entières à une borne supérieure en conservant leurs indicateurs pré-plafonnement.

    Args:
        bounds: Borne supérieure de chaque variable plafonnée (`veh_age`, `cont_seniority`).
    """

    bounds: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({"veh_age": VEHICLE_AGE_CAP}))
    _is_fitted: bool = False

    def __post_init__(self) -> None:
        """Fige les bornes en lecture seule et vérifie l'invariant de représentation."""
        if isinstance(self.bounds, Mapping) and not isinstance(self.bounds, MappingProxyType):
            object.__setattr__(self, "bounds", MappingProxyType(dict(self.bounds)))
        if not self._rep_ok():
            raise ValueError(f"bounds must map {sorted(_CAPPABLE_FEATURES)} to integers >= 0, got {dict(self.bounds)!r}")

    def _rep_ok(self) -> bool:
        """Vérifie que chaque variable est plafonnable avec une borne entière positive ou nulle."""
        return isinstance(self.bounds, Mapping) and len(self.bounds) > 0 and all(
            k in _CAPPABLE_FEATURES and isinstance(v, int) and not isinstance(v, bool) and v >= 0 for k, v in self.bounds.items()
        )

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Marque le transformateur comme ajusté sans modifier les bornes prédéfinies."""
        return dataclasses.replace(self, _is_fitted=True)

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Plafonne les variables et conserve l'indicateur d'âge du véhicule calculé avant plafonnement.

        Args:
            dataset: Jeu de données non vide à transformer.

        Returns:
            Nouveau `PolicyDataset` plafonné.

        Raises:
            UnfittedModelError: Si le transformateur n'est pas ajusté.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_transform_dataset(dataset)
        veh_cap = int(self.bounds.get("veh_age", VEHICLE_AGE_CAP))
        pre_flg_veh = dataset._col_cache.get("flg_veh_age") if veh_cap == VEHICLE_AGE_CAP else None
        if pre_flg_veh is None:
            pre_flg_veh = extract_flg_veh_age(dataset, max_veh_age=veh_cap)
        src_records = dataset._records
        n = len(src_records)
        changed_mask = np.zeros(n, dtype=bool)
        modified_cols: dict[str, np.ndarray] = {}
        for feature, bound in self.bounds.items():
            arr = dataset.column_array(feature)
            feat_changed = arr > bound
            if bool(np.any(feat_changed)):
                changed_mask |= feat_changed
                modified_cols[feature] = np.minimum(arr, bound).astype(np.int64, copy=False)
        records = list(src_records)
        if bool(np.any(changed_mask)):
            tr_rec = self.transform_record
            for idx in np.flatnonzero(changed_mask).tolist():
                records[idx] = tr_rec(src_records[idx])
        return self._build_transformed_dataset(
            dataset,
            records,
            modified_cols,
            extra_indicators={"flg_veh_age": pre_flg_veh},
        )

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Renvoie la police avec ses variables ramenées sous leur borne supérieure.

        Args:
            record: Police à transformer.

        Returns:
            Police plafonnée, ou la même instance si aucune valeur ne dépasse sa borne.

        Raises:
            TypeError: Si `record` n'est pas un `PolicyRecord`.
        """
        if not isinstance(record, PolicyRecord):
            raise TypeError(f"record must be a PolicyRecord, got {type(record).__name__}")
        out = record
        for feature, bound in self.bounds.items():
            part = _CAPPABLE_FEATURES[feature]
            holder = out if part is None else getattr(out, part)
            value = getattr(holder, feature)
            if value is None or value <= bound:
                continue
            if part is None:
                out = dataclasses.replace(out, **{feature: bound})
            else:
                out = dataclasses.replace(out, **{part: dataclasses.replace(holder, **{feature: bound})})
        return out

_CLIPPABLE_VEHICLE_FEATURES: Final[tuple[str, ...]] = ("veh_power", "veh_value", "veh_weight")

@dataclass(frozen=True)
class QuantileClipper(FeatureTransformer):
    """Écrête des caractéristiques du véhicule entre deux quantiles appris à l'entraînement.

    Args:
        features: Variables traitées parmi `veh_power`, `veh_value` et `veh_weight`.
        lower: Niveau du quantile inférieur dans [0, 0.5[.
        upper: Niveau du quantile supérieur dans ]0.5, 1].
    """

    features: tuple[str, ...] = _CLIPPABLE_VEHICLE_FEATURES
    lower: float = 0.005
    upper: float = 0.995
    _bounds: Optional[Mapping[str, tuple[float, float]]] = None
    _is_fitted: bool = False

    def __post_init__(self) -> None:
        """Vérifie la validité des paramètres d'écrêtement."""
        if not self._rep_ok():
            raise ValueError(f"invalid QuantileClipper: features={self.features!r}, lower={self.lower!r}, upper={self.upper!r}")

    def _rep_ok(self) -> bool:
        """Vérifie les variables, l'ordre des quantiles et la cohérence des bornes apprises."""
        ok = (isinstance(self.features, tuple) and len(self.features) > 0 and len(set(self.features)) == len(self.features)
              and all(f in _CLIPPABLE_VEHICLE_FEATURES for f in self.features)
              and isinstance(self.lower, float) and isinstance(self.upper, float) and 0.0 <= self.lower < 0.5 < self.upper <= 1.0)
        if ok and self._is_fitted:
            ok = self._bounds is not None and set(self._bounds) == set(self.features) and all(lo <= hi for lo, hi in self._bounds.values())
        return ok

    @property
    def bounds(self) -> Mapping[str, tuple[float, float]]:
        """Renvoie les bornes apprises par variable.

        Returns:
            Dictionnaire en lecture seule associant chaque variable au couple `(borne_basse, borne_haute)`.

        Raises:
            UnfittedModelError: Si le transformateur n'est pas ajusté.
        """
        if not self._is_fitted or self._bounds is None:
            raise UnfittedModelError("QuantileClipper must be fitted before reading its bounds")
        return self._bounds

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Apprend les quantiles inférieur et supérieur de chaque variable sur le jeu d'entraînement."""
        bounds = {}
        for feature in self.features:
            values = np.asarray(dataset.column_array(feature), dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size == 0:
                raise EmptyDatasetError(f"no finite value for {feature}")
            bounds[feature] = (float(np.quantile(values, self.lower)), float(np.quantile(values, self.upper)))
        return dataclasses.replace(self, _bounds=MappingProxyType(bounds), _is_fitted=True)

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Ramène les caractéristiques du véhicule entre les quantiles appris.

        Args:
            dataset: Jeu de données non vide à transformer.

        Returns:
            Nouveau `PolicyDataset` écrêté aux quantiles appris.

        Raises:
            UnfittedModelError: Si le transformateur n'est pas ajusté.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_transform_dataset(dataset)
        src_records = dataset._records
        n = len(src_records)
        changed_mask = np.zeros(n, dtype=bool)
        modified_cols: dict[str, np.ndarray] = {}
        for feature, (lo, hi) in self.bounds.items():
            arr = dataset.column_array(feature)
            finite = np.isfinite(arr)
            below = finite & (arr < lo)
            above = finite & (arr > hi)
            feat_changed = below | above
            if bool(np.any(feat_changed)):
                changed_mask |= feat_changed
                modified_cols[feature] = np.where(below, lo, np.where(above, hi, arr))
        records = list(src_records)
        if bool(np.any(changed_mask)):
            tr_rec = self.transform_record
            for idx in np.flatnonzero(changed_mask).tolist():
                records[idx] = tr_rec(src_records[idx])
        return self._build_transformed_dataset(dataset, records, modified_cols)

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Renvoie la police avec ses caractéristiques ramenées entre les bornes apprises.

        Args:
            record: Police à transformer.

        Returns:
            Police corrigée, ou la même instance si aucune valeur ne sort des bornes.

        Raises:
            TypeError: Si `record` n'est pas un `PolicyRecord`.
            UnfittedModelError: Si le transformateur n'est pas ajusté.
        """
        if not isinstance(record, PolicyRecord):
            raise TypeError(f"record must be a PolicyRecord, got {type(record).__name__}")
        vehicle, changes = record.vehicle, {}
        for feature, (lo, hi) in self.bounds.items():
            value = getattr(vehicle, feature)
            if value is None or not math.isfinite(value):
                continue
            clipped = min(max(value, lo), hi)
            if clipped != value:
                changes[feature] = type(value)(clipped)
        return record if not changes else dataclasses.replace(record, vehicle=dataclasses.replace(vehicle, **changes))

@dataclass(frozen=True)
class DriverAgeCapper(FeatureTransformer):
    """Plafonne l'âge des conducteurs dans l'intervalle `[min_age, max_age]`.

    Args:
        min_age: Âge minimal autorisé (18 ans par défaut).
        max_age: Âge maximal autorisé (80 ans par défaut).
    """

    min_age: int = DRIVER_AGE_CAPPING_BOUNDS[0]
    max_age: int = DRIVER_AGE_CAPPING_BOUNDS[1]
    _is_fitted: bool = False

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Marque le transformateur comme ajusté."""
        return dataclasses.replace(self, _is_fitted=True)

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Applique l'écrêtement de l'âge aux polices et conserve les indicateurs pré-écrêtement.

        Args:
            dataset: Jeu de données non vide à transformer.

        Returns:
            Nouveau `PolicyDataset` avec les âges plafonnés et les indicateurs `flg_driv_m_age` et `flg_driv_y_age` calculés avant écrêtement.

        Raises:
            UnfittedModelError: Si le transformateur n'est pas ajusté.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_transform_dataset(dataset)
        default_bounds = (self.min_age, self.max_age) == DRIVER_AGE_CAPPING_BOUNDS
        pre_flg = dataset._col_cache.get("flg_driv_m_age") if default_bounds else None
        if pre_flg is None:
            pre_flg = extract_flg_driv_m_age(dataset, min_age=self.min_age, max_age=self.max_age)
        pre_flg_y = dataset._col_cache.get("flg_driv_y_age") if default_bounds else None
        if pre_flg_y is None:
            pre_flg_y = extract_flg_driv_y_age(dataset, min_age=self.min_age, max_age=self.max_age)
        pre_flg_veh = dataset._col_cache.get("flg_veh_age")
        if pre_flg_veh is None:
            pre_flg_veh = extract_flg_veh_age(dataset)
        ages_m = dataset.column_array("driv_m_age")
        ages_y = dataset.column_array("driv_y_age")
        lo, hi = self.min_age, self.max_age
        mask_m = (ages_m < lo) | (ages_m > hi)
        finite_y = np.isfinite(ages_y)
        mask_y = finite_y & ((ages_y < lo) | (ages_y > hi))
        changed_mask = mask_m | mask_y
        src_records = dataset._records
        records = list(src_records)
        modified_cols: dict[str, np.ndarray] = {}
        if bool(np.any(changed_mask)):
            tr_rec = self.transform_record
            for idx in np.flatnonzero(changed_mask).tolist():
                records[idx] = tr_rec(src_records[idx])
            if bool(np.any(mask_m)):
                modified_cols["driv_m_age"] = np.clip(ages_m, lo, hi).astype(np.int64, copy=False)
            if bool(np.any(mask_y)):
                modified_cols["driv_y_age"] = np.where(
                    finite_y, np.clip(ages_y, float(lo), float(hi)), ages_y
                )
        return self._build_transformed_dataset(
            dataset,
            records,
            modified_cols,
            extra_indicators={
                "flg_driv_m_age": pre_flg,
                "flg_driv_y_age": pre_flg_y,
                "flg_veh_age": pre_flg_veh,
            },
        )

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Renvoie une nouvelle police avec les âges des conducteurs ramenés dans `[min_age, max_age]`.

        Args:
            record: Police à transformer.

        Returns:
            Police avec profil conducteur mis à jour, ou la même instance si rien ne change.

        Raises:
            TypeError: Si `record` n'est pas un `PolicyRecord`.
            ValueError: Si `min_age` dépasse `max_age`.
        """
        if not isinstance(record, PolicyRecord):
            raise TypeError(f"record must be a PolicyRecord, got {type(record).__name__}")
        capped_driver = record.driver.with_capped_age(min_age=self.min_age, max_age=self.max_age)
        if capped_driver == record.driver:
            return record
        return dataclasses.replace(record, driver=capped_driver)

    def _rep_ok(self) -> bool:
        """Vérifie que les bornes d'âge sont entières et ordonnées dans la plage autorisée."""
        if not isinstance(self._is_fitted, bool):
            return False
        if not (_is_int(self.min_age) and _is_int(self.max_age)):
            return False
        lo, hi = DRIVER_AGE_RANGE
        return lo <= self.min_age <= self.max_age <= hi

def _select_frequent_categories(
    values: object,
    exposures: np.ndarray,
    *,
    min_exposure: float,
    min_frequency: float,
    min_count: int,
    precomputed: Optional[tuple[np.ndarray, tuple[str, ...]]] = None,
) -> frozenset[str]:
    """Sélectionne les modalités respectant les seuils d'effectif, d'exposition et de fréquence."""
    if precomputed is not None:
        codes, uniques_tup = precomputed
        uniques_list = list(uniques_tup)
        n_u = len(uniques_list)
    else:
        codes, uniques = pd.factorize(values, sort=False)
        n_u = len(uniques)
        uniques_list = [str(u) for u in uniques.tolist()]
    if n_u == 0:
        return frozenset()
    n = max(len(codes), 1)
    cnts = np.bincount(codes, minlength=n_u)
    exp_sums = np.bincount(codes, weights=exposures, minlength=n_u)
    kept = frozenset(
        cat
        for cat, cnt, exp_s in zip(uniques_list, cnts.tolist(), exp_sums.tolist())
        if cnt > 0 and cnt >= min_count and exp_s >= min_exposure and (cnt / float(n)) >= min_frequency
    )
    if kept:
        return kept
    # Repli sur la modalité principale présente dans l'échantillon si les seuils excluent tout.
    present = [i for i in range(n_u) if int(cnts[i]) > 0]
    if not present:
        return frozenset()
    top_idx = max(present, key=lambda i: (float(exp_sums[i]), int(cnts[i])))
    return frozenset({uniques_list[top_idx]})

@dataclass(frozen=True)
class CategoryHarmonizer(FeatureTransformer):
    """Harmonise les modalités catégorielles du véhicule en regroupant les catégories rares ou inconnues sous `_OTHER_OR_UNSEEN_`.

    Args:
        known_veh_make: Marques de véhicules retenues à l'entraînement.
        known_veh_fuel: Types de carburant retenus à l'entraînement.
        known_veh_type: Types de carrosserie retenus à l'entraînement.
        known_veh_use: Types d'usage retenus à l'entraînement.
        min_exposure: Exposition cumulée minimale pour conserver une modalité.
        min_frequency: Fréquence relative minimale pour conserver une modalité.
        min_count: Effectif minimal de polices pour conserver une modalité.
    """

    known_veh_make: frozenset[str] = field(default_factory=frozenset)
    known_veh_fuel: frozenset[str] = field(default_factory=frozenset)
    known_veh_type: frozenset[str] = field(default_factory=frozenset)
    known_veh_use: frozenset[str] = field(default_factory=frozenset)
    min_exposure: float = 0.0
    min_frequency: float = 0.0
    min_count: int = 1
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
        """Relève les modalités suffisamment fréquentes pour la marque, le carburant, le type et l'usage."""
        exposures = dataset.column_array("admi_risk_exposure")
        makes = _select_frequent_categories(
            None,
            exposures,
            min_exposure=self.min_exposure,
            min_frequency=self.min_frequency,
            min_count=self.min_count,
            precomputed=dataset.factorized_column("veh_make"),
        )
        fuels = _select_frequent_categories(
            None,
            exposures,
            min_exposure=self.min_exposure,
            min_frequency=self.min_frequency,
            min_count=self.min_count,
            precomputed=dataset.factorized_column("veh_fuel"),
        )
        types = _select_frequent_categories(
            None,
            exposures,
            min_exposure=self.min_exposure,
            min_frequency=self.min_frequency,
            min_count=self.min_count,
            precomputed=dataset.factorized_column("veh_type"),
        )
        uses = _select_frequent_categories(
            None,
            exposures,
            min_exposure=self.min_exposure,
            min_frequency=self.min_frequency,
            min_count=self.min_count,
            precomputed=dataset.factorized_column("veh_use"),
        )
        return dataclasses.replace(
            self,
            known_veh_make=makes,
            known_veh_fuel=fuels,
            known_veh_type=types,
            known_veh_use=uses,
            _is_fitted=True,
        )

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Remplace par lot les modalités véhicule rares ou inconnues par `_OTHER_OR_UNSEEN_`.

        Args:
            dataset: Jeu de données non vide à harmoniser.

        Returns:
            Nouveau `PolicyDataset` dont les modalités inconnues ont été regroupées.

        Raises:
            UnfittedModelError: Si le transformateur n'est pas ajusté.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_transform_dataset(dataset)
        cat_specs = (
            ("veh_make", self.known_veh_make),
            ("veh_fuel", self.known_veh_fuel),
            ("veh_type", self.known_veh_type),
            ("veh_use", self.known_veh_use),
        )
        src_records = dataset._records
        n = len(src_records)
        changed_mask = np.zeros(n, dtype=bool)
        modified_cols: dict[str, np.ndarray] = {}
        for col, known in cat_specs:
            inv, uniq_list = dataset.factorized_column(col)
            unknown_flags = np.array([c not in known for c in uniq_list], dtype=bool)
            if bool(np.any(unknown_flags)):
                col_changed = unknown_flags[inv]
                if bool(np.any(col_changed)):
                    changed_mask |= col_changed
                    mapped = np.array(
                        [c if c in known else UNSEEN_CATEGORY_TOKEN for c in uniq_list],
                        dtype=np.str_,
                    )
                    modified_cols[col] = mapped[inv]
        records = list(src_records)
        if bool(np.any(changed_mask)):
            tr_rec = self.transform_record
            for idx in np.flatnonzero(changed_mask).tolist():
                records[idx] = tr_rec(src_records[idx])
        return self._build_transformed_dataset(dataset, records, modified_cols)

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Remplace toute modalité véhicule rare ou inconnue par `_OTHER_OR_UNSEEN_`.

        Args:
            record: Police à harmoniser.

        Returns:
            Nouvelle police dont les modalités inconnues ont été regroupées, ou la même instance si rien ne change.

        Raises:
            UnfittedModelError: Si le transformateur n'a pas été ajusté.
            TypeError: Si `record` n'est pas un `PolicyRecord`.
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
        """Vérifie la cohérence des ensembles de modalités connues et des seuils de sélection."""
        if not isinstance(self._is_fitted, bool):
            return False
        if not (_is_finite_real(self.min_exposure) and self.min_exposure >= 0.0):
            return False
        if not (_is_finite_real(self.min_frequency) and 0.0 <= self.min_frequency < 1.0):
            return False
        if not (_is_int(self.min_count) and self.min_count >= 1):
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
    """Impute les valeurs manquantes selon les règles métier du portefeuille, calibrées sur l'échantillon d'entraînement.

    Args:
        median_claim_free_years: Médiane d'années sans sinistre apprise à l'entraînement.
        median_young_driver_age: Médiane d'âge des seconds conducteurs déclarés apprise à l'entraînement.
        fallback_medians: Médianes de secours des autres variables numériques explicatives.
        impute_claim_free_years: Indique s'il faut imputer `veh_years_claim_free` par sa médiane (`False` par défaut, l'absence étant portée par `flg_missing_ycf`).
    """

    median_claim_free_years: Optional[float] = None
    median_young_driver_age: Optional[float] = None
    fallback_medians: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    impute_claim_free_years: bool = False
    _is_fitted: bool = False

    def __post_init__(self) -> None:
        """Fige le dictionnaire des médianes de secours en lecture seule."""
        if isinstance(self.fallback_medians, Mapping) and not isinstance(self.fallback_medians, MappingProxyType):
            object.__setattr__(self, "fallback_medians", MappingProxyType(dict(self.fallback_medians)))

    def _fit_impl(self, dataset: PolicyDataset) -> Self:
        """Calcule les médianes d'imputation sur le jeu d'entraînement fourni."""
        ycf_arr = dataset.column_array("veh_years_claim_free")
        valid_ycf = ycf_arr[~np.isnan(ycf_arr)]
        med_ycf = float(np.median(valid_ycf)) if valid_ycf.size > 0 else 0.0
        med_ycf = max(0.0, med_ycf)

        ya_arr = dataset.column_array("driv_y_age")
        flg_arr = dataset.column_array("driv_y_add_flg")
        cond_ya = ya_arr[(flg_arr == 1.0) & (~np.isnan(ya_arr))]
        if cond_ya.size == 0:
            cond_ya = ya_arr[~np.isnan(ya_arr)]
        lo, hi = DRIVER_AGE_RANGE
        med_ya = float(np.clip(np.median(cond_ya), float(lo), float(hi))) if cond_ya.size > 0 else 20.0

        fb_medians: dict[str, float] = {}
        for col in _FALLBACK_NUMERIC_COLUMNS:
            arr = dataset.column_array(col)
            valid = arr[~np.isnan(arr)]
            fb_medians[col] = float(np.median(valid)) if valid.size > 0 else 0.0

        return dataclasses.replace(
            self,
            median_claim_free_years=med_ycf,
            median_young_driver_age=med_ya,
            fallback_medians=MappingProxyType(fb_medians),
            _is_fitted=True,
        )

    def transform_dataset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Impute par lot les valeurs manquantes de `driv_y_age` et optionnellement de `veh_years_claim_free`.

        Args:
            dataset: Jeu de données non vide à imputer.

        Returns:
            Nouveau `PolicyDataset` avec les valeurs manquantes traitées.

        Raises:
            UnfittedModelError: Si l'imputeur n'est pas ajusté.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
        """
        self._validate_transform_dataset(dataset)
        assert self.median_claim_free_years is not None
        assert self.median_young_driver_age is not None
        imputed_ycf = max(0, int(round(float(self.median_claim_free_years))))
        lo, hi = DRIVER_AGE_RANGE
        imputed_ya = min(max(int(round(float(self.median_young_driver_age))), lo), hi)

        ycf = dataset.column_array("veh_years_claim_free")
        ya = dataset.column_array("driv_y_age")
        flg = dataset.column_array("driv_y_add_flg")

        ycf_miss = np.isnan(ycf) if self.impute_claim_free_years else np.zeros(ycf.shape, dtype=bool)
        flg_is_true = flg == 1.0
        ya_miss = np.isnan(ya)
        impute_ya = flg_is_true & ya_miss
        clear_ya = (~flg_is_true) & (~ya_miss)
        changed_ya = impute_ya | clear_ya
        changed_mask = ycf_miss | changed_ya

        modified_cols: dict[str, np.ndarray] = {}
        if bool(np.any(ycf_miss)):
            modified_cols["veh_years_claim_free"] = np.where(ycf_miss, float(imputed_ycf), ycf)
        if bool(np.any(changed_ya)):
            modified_cols["driv_y_age"] = np.where(
                impute_ya,
                float(imputed_ya),
                np.where(clear_ya, np.nan, ya),
            )

        src_records = dataset._records
        records = list(src_records)
        if bool(np.any(changed_mask)):
            tr_rec = self.transform_record
            for idx in np.flatnonzero(changed_mask).tolist():
                records[idx] = tr_rec(src_records[idx])
        return self._build_transformed_dataset(dataset, records, modified_cols)

    def transform_record(self, record: PolicyRecord) -> PolicyRecord:
        """Impute `driv_y_age` lorsqu'un second conducteur est déclaré et optionnellement `veh_years_claim_free`.

        Args:
            record: Police à imputer.

        Returns:
            Nouvelle police avec les valeurs manquantes traitées, ou la même instance si rien ne change.

        Raises:
            UnfittedModelError: Si l'imputeur n'est pas ajusté.
            TypeError: Si `record` n'est pas un `PolicyRecord`.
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

        if self.impute_claim_free_years and veh.veh_years_claim_free is None:
            imputed_ycf = max(0, int(round(float(self.median_claim_free_years))))
            new_veh = dataclasses.replace(veh, veh_years_claim_free=imputed_ycf)

        if drv.driv_y_add_flg is True:
            if drv.driv_y_age is None:
                lo, hi = DRIVER_AGE_RANGE
                imputed_ya = min(max(int(round(float(self.median_young_driver_age))), lo), hi)
                new_drv = DriverProfile(
                    driv_m_age=drv.driv_m_age,
                    driv_y_age=imputed_ya,
                    driv_y_add_flg=True,
                )
        else:
            # Sans second conducteur déclaré (False ou None), un âge secondaire résiduel est effacé plutôt qu'imputé.
            if drv.driv_y_age is not None:
                new_drv = DriverProfile(
                    driv_m_age=drv.driv_m_age,
                    driv_y_age=None,
                    driv_y_add_flg=drv.driv_y_add_flg,
                )

        if new_veh is veh and new_drv is drv:
            return record
        return dataclasses.replace(record, vehicle=new_veh, driver=new_drv)

    def _rep_ok(self) -> bool:
        """Vérifie la validité des médianes stockées et de l'état d'ajustement."""
        if not isinstance(self._is_fitted, bool) or not isinstance(self.impute_claim_free_years, bool):
            return False
        if not isinstance(self.fallback_medians, Mapping):
            return False
        if not all(_is_clean_str(k) and _is_finite_real(v) for k, v in self.fallback_medians.items()):
            return False
        if not self._is_fitted:
            return (
                self.median_claim_free_years is None
                and self.median_young_driver_age is None
                and len(self.fallback_medians) == 0
            )
        if not (_is_finite_real(self.median_claim_free_years) and self.median_claim_free_years >= 0.0):
            return False
        lo, hi = DRIVER_AGE_RANGE
        if not (_is_finite_real(self.median_young_driver_age) and float(lo) <= self.median_young_driver_age <= float(hi)):
            return False
        return True

def _validate_nonempty_dataset(dataset: PolicyDataset) -> None:
    """Vérifie que `dataset` est un `PolicyDataset` non vide."""
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot extract indicator features from an empty PolicyDataset.")

def extract_flg_driv_m_age(
    dataset: PolicyDataset,
    *,
    min_age: int = DRIVER_AGE_CAPPING_BOUNDS[0],
    max_age: int = DRIVER_AGE_CAPPING_BOUNDS[1],
) -> np.ndarray:
    """Construit l'indicateur `flg_driv_m_age` signalant un âge de conducteur principal hors de `[min_age, max_age]`.

    Args:
        dataset: Jeu de données non vide.
        min_age: Borne d'âge inférieure.
        max_age: Borne d'âge supérieure.

    Returns:
        Tableau NumPy `float64` en lecture seule (1.0 hors bornes, 0.0 sinon), réutilisant le cache pré-écrêtement si disponible.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `min_age` ou `max_age` ne sont pas des entiers ordonnés.
    """
    _validate_nonempty_dataset(dataset)
    if not (_is_int(min_age) and _is_int(max_age)) or min_age > max_age:
        raise ValueError(f"require int min_age <= max_age, got [{min_age!r}, {max_age!r}]")
    if (min_age, max_age) == DRIVER_AGE_CAPPING_BOUNDS and "flg_driv_m_age" in dataset._col_cache:
        return dataset.column_array("flg_driv_m_age")
    ages = dataset.column_array("driv_m_age")
    flg = np.where((ages < min_age) | (ages > max_age), 1.0, 0.0).astype(np.float64)
    flg.flags.writeable = False
    return flg

def extract_flg_driv_y_age(
    dataset: PolicyDataset,
    *,
    min_age: int = DRIVER_AGE_CAPPING_BOUNDS[0],
    max_age: int = DRIVER_AGE_CAPPING_BOUNDS[1],
) -> np.ndarray:
    """Construit l'indicateur `flg_driv_y_age` signalant un âge de conducteur additionnel observé hors de `[min_age, max_age]`.

    Args:
        dataset: Jeu de données non vide.
        min_age: Borne d'âge inférieure.
        max_age: Borne d'âge supérieure.

    Returns:
        Tableau NumPy `float64` en lecture seule (1.0 hors bornes, 0.0 sinon ou si absent), réutilisant le cache pré-écrêtement si disponible.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `min_age` ou `max_age` ne sont pas des entiers ordonnés.
    """
    _validate_nonempty_dataset(dataset)
    if not (_is_int(min_age) and _is_int(max_age)) or min_age > max_age:
        raise ValueError(f"require int min_age <= max_age, got [{min_age!r}, {max_age!r}]")
    if (min_age, max_age) == DRIVER_AGE_CAPPING_BOUNDS and "flg_driv_y_age" in dataset._col_cache:
        return dataset.column_array("flg_driv_y_age")
    ages = dataset.column_array("driv_y_age")
    observed = np.isfinite(ages)
    flg = np.where(observed & ((ages < min_age) | (ages > max_age)), 1.0, 0.0).astype(np.float64)
    flg.flags.writeable = False
    return flg

def extract_flg_veh_age(
    dataset: PolicyDataset,
    *,
    max_veh_age: int = VEHICLE_AGE_CAP,
) -> np.ndarray:
    """Construit l'indicateur `flg_veh_age` signalant un âge de véhicule strictement supérieur à `max_veh_age`.

    Args:
        dataset: Jeu de données non vide.
        max_veh_age: Borne supérieure de l'âge du véhicule (25 ans par défaut).

    Returns:
        Tableau NumPy `float64` en lecture seule (1.0 au-delà de la borne, 0.0 sinon), réutilisant le cache pré-plafonnement si disponible.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `max_veh_age` n'est pas un entier positif ou nul.
    """
    _validate_nonempty_dataset(dataset)
    if not _is_int(max_veh_age) or max_veh_age < 0:
        raise ValueError(f"max_veh_age must be an int >= 0, got {max_veh_age!r}")
    if max_veh_age == VEHICLE_AGE_CAP and "flg_veh_age" in dataset._col_cache:
        return dataset.column_array("flg_veh_age")
    veh_ages = dataset.column_array("veh_age")
    flg = np.where(veh_ages > max_veh_age, 1.0, 0.0).astype(np.float64)
    flg.flags.writeable = False
    return flg

def extract_flg_missing_ycf(dataset: PolicyDataset) -> np.ndarray:
    """Construit l'indicateur `flg_missing_ycf` signalant l'absence initiale de `veh_years_claim_free`.

    Args:
        dataset: Jeu de données non vide.

    Returns:
        Tableau NumPy `float64` en lecture seule (1.0 si manquant, 0.0 sinon).

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
    """
    _validate_nonempty_dataset(dataset)
    return dataset.column_array("flg_missing_ycf")

def extract_capping_and_missingness_indicators(
    dataset: PolicyDataset,
    *,
    min_driver_age: int = DRIVER_AGE_CAPPING_BOUNDS[0],
    max_driver_age: int = DRIVER_AGE_CAPPING_BOUNDS[1],
    max_veh_age: int = VEHICLE_AGE_CAP,
) -> Mapping[str, np.ndarray]:
    """Extrait l'ensemble des indicateurs de plafonnement et de valeurs manquantes.

    Args:
        dataset: Jeu de données non vide.
        min_driver_age: Borne inférieure d'âge conducteur.
        max_driver_age: Borne supérieure d'âge conducteur.
        max_veh_age: Borne supérieure de l'âge du véhicule (25 ans par défaut).

    Returns:
        Dictionnaire en lecture seule contenant `flg_driv_m_age`, `flg_driv_y_age`, `flg_veh_age` et `flg_missing_ycf`.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si les bornes fournies sont invalides.
    """
    _validate_nonempty_dataset(dataset)
    return MappingProxyType(
        {
            "flg_driv_m_age": extract_flg_driv_m_age(dataset, min_age=min_driver_age, max_age=max_driver_age),
            "flg_driv_y_age": extract_flg_driv_y_age(dataset, min_age=min_driver_age, max_age=max_driver_age),
            "flg_veh_age": extract_flg_veh_age(dataset, max_veh_age=max_veh_age),
            "flg_missing_ycf": extract_flg_missing_ycf(dataset),
        }
    )
