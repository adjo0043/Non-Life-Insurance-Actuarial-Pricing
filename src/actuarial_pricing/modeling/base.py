"""Classes de base et répartition par phase des variables pour les modèles de fréquence et de sévérité."""

from __future__ import annotations

from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import (
    EmptyDatasetError,
    ModelingPhase,
    UnfittedModelError,
)

__all__ = [
    "ALL_RATING_FEATURES",
    "CATEGORICAL_FEATURES",
    "CONTROL_AND_INDICATOR_FEATURES",
    "EXPOSURE_TREATMENTS",
    "LOG_EXPOSURE_TERM",
    "NUMERIC_FEATURES",
    "PHASE_1_DRIVER_VEHICLE_FEATURES",
    "PHASE_2_CONTRACT_HISTORY_FEATURES",
    "PHASE_3_GEOGRAPHIC_FEATURES",
    "PHASE_FEATURES",
    "ActuarialModel",
    "FrequencyModel",
    "ModelingPhase",
    "SeverityModel",
    "cumulative_phase_features",
]

PHASE_1_DRIVER_VEHICLE_FEATURES: Final[tuple[str, ...]] = (
    "driv_m_age",
    "driv_y_age",
    "driv_y_add_flg",
    "veh_age",
    "veh_power",
    "veh_value",
    "veh_weight",
    "veh_seats",
    "veh_fuel",
    "veh_make",
    "veh_type",
    "veh_use",
)

PHASE_2_CONTRACT_HISTORY_FEATURES: Final[tuple[str, ...]] = (
    "cont_seniority",
    "veh_years_claim_free",
)

PHASE_3_GEOGRAPHIC_FEATURES: Final[tuple[str, ...]] = (
    "geo_postcode_2digits",
)

PHASE_FEATURES: Final[Mapping[ModelingPhase, tuple[str, ...]]] = MappingProxyType(
    {
        ModelingPhase.PHASE_1_DRIVER_VEHICLE: PHASE_1_DRIVER_VEHICLE_FEATURES,
        ModelingPhase.PHASE_2_CONTRACT_HISTORY: PHASE_2_CONTRACT_HISTORY_FEATURES,
        ModelingPhase.PHASE_3_GEOGRAPHIC: PHASE_3_GEOGRAPHIC_FEATURES,
    }
)

_PHASE_ORDER: Final[tuple[ModelingPhase, ...]] = tuple(sorted(ModelingPhase, key=lambda p: p.value))

ALL_RATING_FEATURES: Final[tuple[str, ...]] = tuple(f for p in _PHASE_ORDER for f in PHASE_FEATURES[p])

CATEGORICAL_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "driv_y_add_flg",
        "veh_fuel",
        "veh_make",
        "veh_type",
        "veh_use",
        "geo_postcode_2digits",
    }
)

NUMERIC_FEATURES: Final[frozenset[str]] = frozenset(ALL_RATING_FEATURES) - CATEGORICAL_FEATURES

_EXPOSURE_COLUMN: Final[str] = "admi_risk_exposure"
_YEAR_COLUMN: Final[str] = "admi_risk_year"
_OUTCOME_PROBE_COLUMN: Final[str] = "claim_number"
_NON_RATING_COLUMNS: Final[frozenset[str]] = frozenset({"id", "purpose", _EXPOSURE_COLUMN, _YEAR_COLUMN})
# Contrôle temporel et indicateurs de plafonnement ou de valeurs manquantes autorisés hors facteurs tarifaires.
CONTROL_AND_INDICATOR_FEATURES: Final[frozenset[str]] = frozenset(
    {
        _YEAR_COLUMN,
        "flg_driv_m_age",
        "flg_driv_y_age",
        "flg_veh_age",
        "flg_missing_ycf",
    }
)
_YEAR_RANGE: Final[tuple[int, int]] = (1900, 2100)

ExposureTreatment = Literal["offset", "free"]
EXPOSURE_TREATMENTS: Final[tuple[str, ...]] = ("offset", "free")
# Nom du régresseur log(exposition) lorsque son coefficient est estimé librement.
LOG_EXPOSURE_TERM: Final[str] = "log_exposure"

def cumulative_phase_features(phase: ModelingPhase) -> tuple[str, ...]:
    """Renvoie toutes les variables tarifaires disponibles jusqu'à la phase `phase` incluse.

    Args:
        phase: Phase de modélisation considérée.

    Returns:
        Tuple des noms de variables cumulées depuis la phase 1 jusqu'à `phase`.

    Raises:
        TypeError: Si `phase` n'est pas une instance de `ModelingPhase`.
    """
    if not isinstance(phase, ModelingPhase):
        raise TypeError(f"phase must be a ModelingPhase, got {type(phase).__name__}")
    return tuple(f for p in _PHASE_ORDER if p.value <= phase.value for f in PHASE_FEATURES[p])

def _registry_violations() -> list[str]:
    """Vérifie la cohérence interne du registre des variables par phase."""
    violations: list[str] = []
    available = set(PolicyDataset.available_columns())
    if set(PHASE_FEATURES) != set(ModelingPhase):
        violations.append("PHASE_FEATURES keys differ from ModelingPhase members")
    owner: dict[str, ModelingPhase] = {}
    for phase, feats in PHASE_FEATURES.items():
        if not isinstance(feats, tuple) or not feats:
            violations.append(f"{phase.name}: features must be a non-empty tuple")
            continue
        if len(set(feats)) != len(feats):
            violations.append(f"{phase.name}: duplicate features")
        for f in feats:
            if not isinstance(f, str) or f not in available:
                violations.append(f"{phase.name}: {f!r} is not a PolicyDataset column")
            elif f in _NON_RATING_COLUMNS or f.startswith("claim_"):
                violations.append(f"{phase.name}: {f!r} is not a legitimate rating factor")
            if f in owner and owner[f] is not phase:
                violations.append(f"{f!r} registered in both {owner[f].name} and {phase.name}")
            owner.setdefault(f, phase)
    if not CATEGORICAL_FEATURES <= set(owner):
        violations.append(f"unregistered categorical features {sorted(CATEGORICAL_FEATURES - set(owner))}")
    probe = PolicyDataset()
    for f in owner:
        if f in available and probe.column_array(f).dtype.kind == "U" and f not in CATEGORICAL_FEATURES:
            violations.append(f"string column {f!r} must be declared categorical")
    return violations

_violations = _registry_violations()
if _violations:  # pragma: no cover
    raise RuntimeError("invalid phase feature registry: " + "; ".join(_violations))
del _violations

def _is_int(x: object) -> bool:
    """Renvoie `True` si `x` est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)

def _resolve_features(phase: ModelingPhase, features: Optional[Sequence[str]]) -> tuple[str, ...]:
    """Valide et fige la liste des variables explicatives retenues pour un modèle."""
    if features is None:
        return PHASE_FEATURES[phase]
    if isinstance(features, (str, bytes)):
        raise TypeError("features must be a sequence of column names, not a single string")
    resolved = tuple(features)
    if not all(isinstance(f, str) for f in resolved):
        raise TypeError("every feature must be a str")
    if not resolved:
        raise ValueError("features must not be empty")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"features contain duplicates: {resolved}")
    allowed = set(cumulative_phase_features(phase)) | CONTROL_AND_INDICATOR_FEATURES
    unknown = [f for f in resolved if f not in allowed]
    if unknown:
        raise ValueError(
            f"features {unknown} are not available in {phase.name}; "
            f"allowed: {cumulative_phase_features(phase)} or {sorted(CONTROL_AND_INDICATOR_FEATURES)}"
        )
    return resolved

def _require_observed_outcomes(dataset: PolicyDataset) -> None:
    """Lève `ValueError` si certaines polices du jeu de données n'ont pas de sinistralité connue."""
    n_unknown = int(np.isnan(dataset.column_array(_OUTCOME_PROBE_COLUMN)).sum())
    if n_unknown:
        raise ValueError(
            f"cannot fit on {n_unknown} record(s) with unknown claim outcome; "
            "use PolicyDataset.split_by_purpose() and fit on the training part"
        )

class _ImmutableModelMeta(ABCMeta):
    """Métaclasse verrouillant les attributs du modèle après son initialisation."""

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        """Instancie le modèle, scelle ses attributs et vérifie son invariant interne."""
        instance = super().__call__(*args, **kwargs)
        object.__setattr__(instance, "_sealed", True)
        if not instance._rep_ok():
            raise ValueError(
                f"{cls.__name__} arguments violate its representation invariant "
                f"(check hyperparameter types and ranges): args={args!r}, kwargs={kwargs!r}"
            )
        return instance

class ActuarialModel(ABC, metaclass=_ImmutableModelMeta):
    """Classe de base immuable pour les modèles de tarification en fréquence et en sévérité.

    Un modèle non entraîné stocke sa configuration (phase, variables, hyperparamètres).
    La méthode `fit` entraîne le modèle en écartant les colonnes dégénérées et renvoie une
    nouvelle instance ajustée ; `predict` renvoie des prédictions strictement positives.
    """

    _phase: ModelingPhase
    _features: tuple[str, ...]
    _include_risk_year: bool
    _reference_prediction_year: int
    _base_model: Optional[ActuarialModel]
    _is_fitted: bool
    _training_years: frozenset[int]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
    ) -> None:
        """Initialise un modèle non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives à utiliser.
            include_risk_year: Si `True`, inclut `admi_risk_year` comme variable de contrôle temporel.
            reference_prediction_year: Exercice appliqué en prédiction aux polices d'un exercice absent de l'apprentissage.
            base_model: Modèle d'une phase précédente servant d'offset séquentiel.

        Raises:
            TypeError: Si `phase` ou `features` n'a pas le type attendu.
            ValueError: Si la sélection de variables ou un hyperparamètre est invalide.
        """
        if not isinstance(phase, ModelingPhase):
            raise TypeError(f"phase must be a ModelingPhase, got {type(phase).__name__}")
        self._phase = phase
        self._features = _resolve_features(phase, features)
        self._include_risk_year = include_risk_year
        self._reference_prediction_year = reference_prediction_year
        self._base_model = base_model
        self._is_fitted = False
        self._training_years = frozenset()

    def __setattr__(self, name: str, value: Any) -> None:
        """Empêche toute modification d'attribut une fois l'instance scellée."""
        if self.__dict__.get("_sealed", False):
            raise AttributeError(
                f"{type(self).__name__} is immutable: cannot assign {name!r} "
                "(fit() returns a new fitted instance)"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Empêche toute suppression d'attribut sur le modèle."""
        raise AttributeError(f"{type(self).__name__} is immutable: cannot delete {name!r}")

    @property
    def phase(self) -> ModelingPhase:
        """Phase de construction du tarif."""
        return self._phase

    @property
    def features(self) -> tuple[str, ...]:
        """Tuple des variables explicatives utilisées par le modèle."""
        return self._features

    @property
    def include_risk_year(self) -> bool:
        """Indique si l'année de souscription `admi_risk_year` est incluse comme contrôle."""
        return self._include_risk_year

    @property
    def reference_prediction_year(self) -> int:
        """Exercice appliqué en prédiction aux polices d'un exercice absent de l'apprentissage."""
        return self._reference_prediction_year

    @property
    def base_model(self) -> Optional[ActuarialModel]:
        """Modèle d'une phase antérieure utilisé en offset séquentiel, ou `None`."""
        return self._base_model

    @property
    def is_fitted(self) -> bool:
        """Indique si le modèle a été entraîné."""
        return self._is_fitted

    @property
    def training_years(self) -> frozenset[int]:
        """Ensemble des années de souscription présentes dans l'échantillon d'entraînement."""
        return self._training_years

    @property
    def hyperparameters(self) -> Mapping[str, Any]:
        """Dictionnaire en lecture seule des hyperparamètres du modèle."""
        return MappingProxyType(dict(self._hyperparameters()))

    def __repr__(self) -> str:
        """Renvoie une représentation textuelle concise du modèle."""
        return (
            f"{type(self).__name__}(phase={self._phase.name}, "
            f"n_features={len(self._features)}, fitted={self._is_fitted})"
        )

    def _prepare_fit_subset(self, dataset: PolicyDataset) -> tuple[Self, PolicyDataset]:
        """Valide `dataset` et prépare le modèle actif et le sous-ensemble d'entraînement."""
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError(f"cannot fit {type(self).__name__} on an empty PolicyDataset")
        _require_observed_outcomes(dataset)
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated before fit()"

        deg = dataset.degenerate_columns()
        active_feats = tuple(f for f in self._features if f not in deg)
        working_self = (
            self._with_active_features(active_feats)
            if active_feats and active_feats != self._features
            else self
        )

        subset = working_self._prepare_training_subset(dataset)
        assert isinstance(subset, PolicyDataset), "_prepare_training_subset must return a PolicyDataset"
        if subset.size() == 0:
            raise EmptyDatasetError(
                f"{type(self).__name__}: no training observation left after target-specific subsetting"
            )
        assert subset is dataset or all(r.policy_id in dataset for r in subset), "training subset must be drawn from dataset"
        return working_self, subset

    def _check_fitted_instance(self, fitted_model: Self, dataset: PolicyDataset, n_before: int) -> Self:
        """Vérifie les post-conditions d'ajustement sur `fitted_model` et l'immutabilité de `dataset`."""
        assert type(fitted_model) is type(self), "_fit_impl must return an instance of the same concrete type"
        assert fitted_model is not self, "_fit_impl must return a new instance"
        assert fitted_model._is_fitted, "_fit_impl must return a fitted instance (use _fitted_copy)"
        assert fitted_model._rep_ok(), f"{type(self).__name__} rep invariant violated after fit()"
        assert dataset.size() == n_before, "fit() must not mutate its dataset"
        return fitted_model

    def fit(self, dataset: PolicyDataset) -> Self:
        """Entraîne le modèle sur `dataset` et renvoie une nouvelle instance ajustée.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.

        Returns:
            Nouvelle instance entraînée du modèle.

        Raises:
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données ou le sous-ensemble utile est vide.
            ValueError: Si des sinistres sont inconnus ou si l'estimation est impossible.
        """
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        fitted_model = working_self._fit_impl(subset)
        return self._check_fitted_instance(fitted_model, dataset, n_before)

    def predict(self, dataset: PolicyDataset) -> np.ndarray:
        """Calcule les prédictions du modèle pour chaque police de `dataset`.

        Args:
            dataset: Jeu de données non vide à prédire.

        Returns:
            Tableau NumPy 1D (`float64`) contenant les prédictions strictement positives.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore entraîné.
            TypeError: Si `dataset` n'est pas un `PolicyDataset`.
            EmptyDatasetError: Si le jeu de données est vide.
            RuntimeError: Si les prédictions internes ne respectent pas le format attendu.
        """
        if not self._is_fitted:
            raise UnfittedModelError(f"{type(self).__name__} must be fitted via fit() before predict()")
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("cannot predict on an empty PolicyDataset")
        assert self._rep_ok(), f"{type(self).__name__} rep invariant violated before predict()"

        preds = np.array(self._predict_impl(dataset), dtype=np.float64)
        expected_shape = (dataset.size(),)
        if preds.shape != expected_shape:
            raise RuntimeError(
                f"{type(self).__name__}._predict_impl returned shape {preds.shape}, expected {expected_shape}"
            )
        if not (np.all(np.isfinite(preds)) and np.all(preds > 0.0)):
            raise RuntimeError(f"{type(self).__name__}._predict_impl returned non-finite or non-positive values")
        return preds

    @abstractmethod
    def _prepare_training_subset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Sélectionne le sous-ensemble d'observations pertinent pour la cible du modèle."""
        raise NotImplementedError

    @abstractmethod
    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Estime les paramètres du modèle sur le sous-ensemble préparé."""
        raise NotImplementedError

    @abstractmethod
    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Calcule les prédictions brutes sur `dataset`."""
        raise NotImplementedError

    @abstractmethod
    def _rep_ok(self) -> bool:
        """Vérifie la validité interne des attributs du modèle."""
        if not isinstance(self._phase, ModelingPhase):
            return False
        feats = self._features
        if not (isinstance(feats, tuple) and feats and all(isinstance(f, str) for f in feats)):
            return False
        allowed_feats = set(cumulative_phase_features(self._phase)) | CONTROL_AND_INDICATOR_FEATURES
        if len(set(feats)) != len(feats) or not set(feats) <= allowed_feats:
            return False
        inc_year = getattr(self, "_include_risk_year", True)
        if not isinstance(inc_year, bool):
            return False
        ref_year = getattr(self, "_reference_prediction_year", 2024)
        lo, hi = _YEAR_RANGE
        if not (_is_int(ref_year) and lo <= ref_year <= hi):
            return False
        base_m = getattr(self, "_base_model", None)
        if base_m is not None:
            if not (isinstance(base_m, ActuarialModel) and base_m.is_fitted and base_m._rep_ok()):
                return False
        if not isinstance(self._is_fitted, bool):
            return False
        years = self._training_years
        if not (isinstance(years, frozenset) and all(_is_int(y) and lo <= y <= hi for y in years)):
            return False
        return self._is_fitted == (len(years) > 0)

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres propres à la sous-classe (vide par défaut)."""
        return {}

    def _with_active_features(self, active_features: tuple[str, ...]) -> Self:
        """Renvoie une copie non entraînée restreinte aux variables `active_features`."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        object.__setattr__(clone, "_features", active_features)
        active_set = set(active_features)
        if "_tensor_terms" in clone.__dict__ and isinstance(clone.__dict__["_tensor_terms"], tuple):
            object.__setattr__(
                clone,
                "_tensor_terms",
                tuple(
                    pair
                    for pair in clone.__dict__["_tensor_terms"]
                    if isinstance(pair, tuple) and len(pair) == 2 and pair[0] in active_set and pair[1] in active_set
                ),
            )
        if "_spline_terms" in clone.__dict__ and isinstance(clone.__dict__["_spline_terms"], tuple):
            pruned_splines = tuple(t for t in clone.__dict__["_spline_terms"] if t in active_set)
            if not pruned_splines and not clone.__dict__.get("_tensor_terms"):
                pruned_splines = tuple(f for f in active_features if f in NUMERIC_FEATURES)
            object.__setattr__(clone, "_spline_terms", pruned_splines)
        if "_by_interactions" in clone.__dict__ and isinstance(clone.__dict__["_by_interactions"], Mapping):
            object.__setattr__(
                clone,
                "_by_interactions",
                MappingProxyType({k: v for k, v in clone.__dict__["_by_interactions"].items() if k in active_set}),
            )
        if "_monotone_constraints" in clone.__dict__ and isinstance(clone.__dict__["_monotone_constraints"], Mapping):
            object.__setattr__(
                clone,
                "_monotone_constraints",
                MappingProxyType({k: v for k, v in clone.__dict__["_monotone_constraints"].items() if k in active_set}),
            )
        return clone

    def _fitted_copy(self, prepared_dataset: PolicyDataset, **learned: Any) -> Self:
        """Crée une copie marquée comme entraînée avec les paramètres appris `learned`."""
        protected = {
            "_phase",
            "_features",
            "_include_risk_year",
            "_reference_prediction_year",
            "_base_model",
            "_model_value_ratio",
            "_min_severity_floor",
            "_exposure_treatment",
            "_is_fitted",
            "_training_years",
            "_sealed",
        }
        bad = [k for k in learned if k in protected or k not in self.__dict__]
        if bad:
            raise AttributeError(f"{type(self).__name__}: cannot set learned field(s) {bad}")
        years = frozenset(int(y) for y in np.unique(prepared_dataset.column_array(_YEAR_COLUMN)).tolist())
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        object.__setattr__(clone, "_is_fitted", True)
        object.__setattr__(clone, "_training_years", years)
        for name, value in learned.items():
            object.__setattr__(clone, name, value)
        return clone

    def _effective_risk_years(self, dataset: PolicyDataset, *, fitting: bool = False) -> np.ndarray:
        """Renvoie les exercices utilisés pour le contrôle temporel en projetant les années inédites sur l'exercice de référence."""
        raw_years = np.array(dataset.column_array(_YEAR_COLUMN), dtype=np.int64, copy=True)
        if fitting or not self._training_years:
            return raw_years
        ref_year = (
            self._reference_prediction_year
            if self._reference_prediction_year in self._training_years
            else max(self._training_years)
        )
        unseen_year = ~np.isin(raw_years, list(self._training_years))
        raw_years[unseen_year] = int(ref_year)
        return raw_years

    def _base_log_offset(self, dataset: PolicyDataset) -> np.ndarray:
        """Calcule l'offset logarithmique issu du modèle de la phase précédente (zéro si aucun)."""
        base_m = getattr(self, "_base_model", None)
        if base_m is None:
            return np.zeros(dataset.size(), dtype=np.float64)
        if isinstance(base_m, FrequencyModel):
            # Fréquence annuelle (exposition = 1) afin que le modèle courant applique son propre traitement d'exposition.
            return np.log(base_m.predict_annual_frequency(dataset))
        return np.log(base_m.predict(dataset))

    @staticmethod
    def _claim_counts(dataset: PolicyDataset) -> np.ndarray:
        """Extrait le tableau du nombre de sinistres `claim_number`."""
        return dataset.column_array("claim_number")

    @staticmethod
    def _claim_amounts(dataset: PolicyDataset) -> np.ndarray:
        """Extrait le tableau du coût total des sinistres `claim_amount`."""
        return dataset.column_array("claim_amount")

class FrequencyModel(ActuarialModel):
    """Classe de base des modèles de fréquence de sinistres.

    Estime le nombre attendu de sinistres sur la période d'exposition `e_i` :
    `nb_attendu = λ(x_i) * e_i ** β_e`, avec `β_e = 1` (`"offset"`) ou estimé (`"free"`).
    Une sous-classe acceptant `exposure_treatment="free"` définit `_SUPPORTS_FREE_EXPOSURE = True`
    et ajoute `_log_exposure_covariate(dataset)` dans ses régresseurs (`LOG_EXPOSURE_TERM`).
    """

    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = False
    _exposure_treatment: str

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        exposure_treatment: ExposureTreatment = "offset",
    ) -> None:
        """Initialise un modèle de fréquence non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives à utiliser.
            include_risk_year: Si `True`, inclut `admi_risk_year` comme variable de contrôle temporel.
            reference_prediction_year: Exercice appliqué en prédiction aux polices d'un exercice absent de l'apprentissage.
            base_model: Modèle d'une phase précédente servant d'offset séquentiel.
            exposure_treatment: Traitement de l'exposition (`"offset"` ou `"free"`).
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
        )
        self._exposure_treatment = exposure_treatment

    @property
    def exposure_treatment(self) -> str:
        """Mode de traitement de l'exposition (`"offset"` ou `"free"`)."""
        return getattr(self, "_exposure_treatment", "offset")

    def predict_annual_frequency(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit la fréquence annuelle pour une exposition unitaire (`e_i = 1`).

        Args:
            dataset: Jeu de données non vide.

        Returns:
            Tableau NumPy 1D de fréquences annuelles strictement positives.
        """
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        unit_ds = dataset._with_col_overrides({"admi_risk_exposure": np.ones(dataset.size(), dtype=np.float64)})
        return self.predict(unit_ds)

    def _prepare_training_subset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Conserve toutes les polices observées pour l'ajustement de la fréquence."""
        return dataset

    @staticmethod
    def _exposure(dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le tableau des durées d'exposition `admi_risk_exposure`."""
        return dataset.column_array(_EXPOSURE_COLUMN)

    @classmethod
    def _log_exposure_offset(cls, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le tableau `log(exposition)` utilisé comme offset."""
        return np.log(cls._exposure(dataset))

    def _observed_frequency(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie les fréquences annualisées observées `claim_number / exposition`."""
        return self._claim_counts(dataset) / self._exposure(dataset)

    def _log_exposure_covariate(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le régresseur `log(exposition)` lorsque `exposure_treatment == "free"`."""
        if self.exposure_treatment != "free":
            raise RuntimeError("log-exposure covariate requested while exposure_treatment != 'free'")
        return self._log_exposure_offset(dataset)

    def _total_log_offset(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie l'offset logarithmique total combinant l'exposition en offset et l'éventuel modèle de base."""
        offset = self._base_log_offset(dataset)
        if self.exposure_treatment == "offset":
            offset = offset + self._log_exposure_offset(dataset)
        return offset

    def _rep_ok(self) -> bool:
        """Vérifie la validité du traitement de l'exposition et des attributs hérités."""
        treatment = self.exposure_treatment
        if treatment not in EXPOSURE_TREATMENTS:
            return False
        if treatment == "free" and not type(self)._SUPPORTS_FREE_EXPOSURE:
            return False
        return super()._rep_ok()

class SeverityModel(ActuarialModel):
    """Classe de base des modèles de coût moyen (sévérité) des sinistres.

    Estime le coût moyen d'un sinistre (`claim_amount / claim_number`) sur les polices
    sinistrées (`claim_number >= 1`), pondéré par `claim_number`. Peut appliquer un plancher
    `min_severity_floor` avant estimation ou modéliser le ratio `severite / veh_value`
    lorsque `model_value_ratio=True`.
    """

    _model_value_ratio: bool
    _min_severity_floor: float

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
        """Initialise un modèle de sévérité non entraîné.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives à utiliser.
            include_risk_year: Si `True`, inclut `admi_risk_year` comme variable de contrôle temporel.
            reference_prediction_year: Exercice appliqué en prédiction aux polices d'un exercice absent de l'apprentissage.
            base_model: Modèle d'une phase précédente servant d'offset séquentiel.
            model_value_ratio: Si `True`, modélise le ratio `severite / veh_value` puis remultiplie par `veh_value`.
            min_severity_floor: Plancher en euros appliqué au coût unitaire observé à l'entraînement.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
        )
        self._model_value_ratio = model_value_ratio
        self._min_severity_floor = float(min_severity_floor) if isinstance(min_severity_floor, int) and not isinstance(min_severity_floor, bool) else min_severity_floor

    @property
    def model_value_ratio(self) -> bool:
        """Indique si la cible modélisée est rapportée à la valeur du véhicule `veh_value`."""
        return self._model_value_ratio

    @property
    def min_severity_floor(self) -> float:
        """Plancher en euros appliqué au coût unitaire observé à l'entraînement."""
        return float(getattr(self, "_min_severity_floor", 0.0))

    def _prepare_training_subset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Ne conserve que les polices ayant enregistré au moins un sinistre (`claim_number >= 1`)."""
        return dataset.filter_positive_claims()

    def _observed_average_severity(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le coût moyen par sinistre observé brut `claim_amount / claim_number`."""
        return self._claim_amounts(dataset) / self._claim_counts(dataset)

    def _training_average_severity(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le coût moyen unitaire d'apprentissage après application éventuelle de `min_severity_floor`."""
        avg_sev = self._observed_average_severity(dataset)
        floor = self.min_severity_floor
        return np.maximum(avg_sev, floor) if floor > 0.0 else avg_sev

    def _observed_target(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie la cible d'entraînement en euros ou rapportée à `veh_value`."""
        avg_sev = self._training_average_severity(dataset)
        if getattr(self, "_model_value_ratio", False):
            return avg_sev / dataset.column_array("veh_value")
        return avg_sev

    def _severity_weights(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie les poids de régression égaux au nombre de sinistres `claim_number`."""
        return self._claim_counts(dataset)

    def _total_log_offset(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie l'offset logarithmique de sévérité issu d'un éventuel modèle de base."""
        offset = self._base_log_offset(dataset)
        if getattr(self, "_model_value_ratio", False) and getattr(self, "_base_model", None) is not None:
            offset = offset - np.log(dataset.column_array("veh_value"))
        return offset

    def _rep_ok(self) -> bool:
        """Vérifie la validité des options de sévérité et des attributs hérités."""
        floor = getattr(self, "_min_severity_floor", 0.0)
        floor_ok = isinstance(floor, (int, float)) and not isinstance(floor, bool) and bool(np.isfinite(floor)) and float(floor) >= 0.0
        return super()._rep_ok() and isinstance(getattr(self, "_model_value_ratio", False), bool) and floor_ok
