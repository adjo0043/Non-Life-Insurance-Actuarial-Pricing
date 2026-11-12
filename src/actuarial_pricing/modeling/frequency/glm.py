"""Modèle GLM de Poisson et Quasi-Poisson pour la fréquence des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats
import statsmodels.api as sm

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import (
    LOG_EXPOSURE_TERM,
    PHASE_FEATURES,
    ActuarialModel,
    FrequencyModel,
    cumulative_phase_features,
)
from actuarial_pricing.preprocessing.transformers import (
    extract_flg_driv_m_age,
    extract_flg_missing_ycf,
    extract_flg_veh_age,
)

__all__ = ["PoissonGLMFrequencyModel"]

# Variables traitées comme catégorielles dans la matrice de design du GLM.
_GLM_CATEGORICAL_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "veh_type",
        "veh_seats",
        "driv_y_add_flg",
        "veh_use",
        "veh_fuel",
        "veh_make",
        "geo_postcode_2digits",
        "admi_risk_year",
    }
)

# Paires d'interactions candidates par défaut lorsque include_interactions=True.
# Le couple (veh_years_claim_free, flg_missing_ycf) en est exclu : veh_years_claim_free valant
# la constante imputée (7 ans) lorsque flg_missing_ycf == 1, le produit vaut 7 * flg_missing_ycf
# et est strictement colinéaire à l'effet principal flg_missing_ycf (ajouté automatiquement).
_DEFAULT_INTERACTION_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("driv_m_age", "flg_driv_m_age"),
    ("driv_m_age", "veh_power"),
    ("driv_m_age", "veh_age"),
    ("veh_type", "veh_use"),
    ("driv_m_age", "admi_risk_year"),
)

_RARE_LEVEL_TOKEN: Final[str] = "_RARE_OR_OTHER_"
_MIN_TOTAL_EXPOSURE_FOR_RARE_GROUPING: Final[float] = 500.0
_DEFAULT_MEDIAN_YCF: Final[float] = 7.0
_DEFAULT_MEDIAN_YOUNG_AGE: Final[float] = 29.0
_REF_MAIN_DRIVER_AGE: Final[float] = 49.0
_REF_VEH_POWER: Final[float] = 80.0
_REF_VEH_AGE: Final[float] = 6.0


def _is_int(x: object, minimum: int = 1) -> bool:
    """Renvoie True si x est un entier supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(
    x: object,
    low: float = -math.inf,
    high: float = math.inf,
    *,
    low_open: bool = False,
) -> bool:
    """Renvoie True si x est un nombre réel fini compris dans les bornes indiquées."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _is_valid_interaction_terms(terms: object) -> bool:
    """Vérifie que interaction_terms est None ou un tuple de paires de chaînes non vides."""
    if terms is None:
        return True
    if not isinstance(terms, tuple):
        return False
    for pair in terms:
        if not (isinstance(pair, tuple) and len(pair) == 2):
            return False
        a, b = pair
        if not (isinstance(a, str) and a.strip() and isinstance(b, str) and b.strip()):
            return False
    return True


def _is_valid_kept_category_levels(kept: object) -> bool:
    """Vérifie que kept_category_levels est None ou un mapping {colonne catégorielle: tuple de modalités}."""
    if kept is None:
        return True
    if not isinstance(kept, Mapping):
        return False
    for col, levels in kept.items():
        if not (isinstance(col, str) and col in _GLM_CATEGORICAL_COLUMNS):
            return False
        if not (isinstance(levels, tuple) and all(isinstance(lvl, str) and lvl.strip() for lvl in levels)):
            return False
        if len(set(levels)) != len(levels):
            return False
    return True


def _normalize_kept_category_levels(
    kept: Optional[Mapping[str, Sequence[str]]],
) -> Optional[Mapping[str, tuple[str, ...]]]:
    """Fige kept_category_levels en mapping en lecture seule de tuples de chaînes (si possible)."""
    if kept is None or not isinstance(kept, Mapping):
        return kept  # type: ignore[return-value]
    normalized: dict[Any, Any] = {}
    for col, levels in kept.items():
        if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
            normalized[col] = levels
        else:
            normalized[col] = tuple(str(lvl) for lvl in levels)
    return MappingProxyType(normalized)


def _scaled_rank(x: np.ndarray) -> int:
    """Rang de la matrice de design, chaque colonne non nulle étant ramenée à une norme de 1."""
    norms = np.linalg.norm(x, axis=0)
    return int(np.linalg.matrix_rank(x / np.where(norms > 0.0, norms, 1.0)))


def _level_totals(str_vals: Sequence[str], exposures: np.ndarray) -> tuple[dict[str, float], dict[str, int]]:
    """Calcule l'exposition cumulée et l'effectif de chaque modalité."""
    exp_by_lvl: dict[str, float] = {}
    cnt_by_lvl: dict[str, int] = {}
    for val, exp in zip(str_vals, exposures.tolist()):
        exp_by_lvl[val] = exp_by_lvl.get(val, 0.0) + float(exp)
        cnt_by_lvl[val] = cnt_by_lvl.get(val, 0) + 1
    return exp_by_lvl, cnt_by_lvl


def _is_non_degenerate_binary(vec: np.ndarray) -> bool:
    """Renvoie True si le vecteur binaire contient à la fois des 0 et des 1."""
    return bool(vec.size > 0 and np.any(vec == 1.0) and np.any(vec == 0.0))


def _format_categorical_values(col: str, dataset: PolicyDataset, effective_years: np.ndarray) -> list[str]:
    """Convertit les valeurs d'une colonne catégorielle en liste de modalités textuelles."""
    if col == "admi_risk_year":
        return [str(int(yr)) for yr in effective_years.tolist()]
    arr = dataset.column_array(col)
    if col == "driv_y_add_flg":
        out: list[str] = []
        for val in arr.tolist():
            if math.isnan(float(val)):
                out.append("Missing")
            elif float(val) == 1.0:
                out.append("1")
            else:
                out.append("0")
        return out
    if col in ("veh_seats", "geo_postcode_2digits"):
        return ["Missing" if math.isnan(float(v)) else str(int(round(float(v)))) for v in arr.tolist()]
    return [str(v) for v in arr.tolist()]


def _cameron_trivedi_regressions(
    y: np.ndarray,
    mu_hat: np.ndarray,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Calcule les tests de surdispersion de Cameron-Trivedi (NB1 et NB2) sur (y, mu_hat)."""
    n = max(int(y.size), 1)
    mu_safe = np.maximum(mu_hat, 1e-12)
    z = ((y - mu_safe) ** 2 - y) / mu_safe

    # Régression auxiliaire NB1 : z = alpha * 1 + erreur
    alpha_nb1 = float(np.mean(z))
    if n > 1:
        resid_nb1 = z - alpha_nb1
        se_nb1 = float(math.sqrt(max(float(np.sum(resid_nb1**2)) / (n * (n - 1)), 1e-24)))
    else:
        se_nb1 = 1.0
    t_nb1 = float(alpha_nb1 / se_nb1)
    p_nb1 = float(scipy.stats.norm.sf(t_nb1))

    # Régression auxiliaire NB2 : z = alpha * mu_hat + erreur
    denom_nb2 = max(float(np.sum(mu_safe**2)), 1e-24)
    alpha_nb2 = float(np.sum(mu_safe * z) / denom_nb2)
    if n > 1:
        resid_nb2 = z - alpha_nb2 * mu_safe
        s2_nb2 = float(np.sum(resid_nb2**2)) / (n - 1)
        se_nb2 = float(math.sqrt(max(s2_nb2 / denom_nb2, 1e-24)))
    else:
        se_nb2 = 1.0
    t_nb2 = float(alpha_nb2 / se_nb2)
    p_nb2 = float(scipy.stats.norm.sf(t_nb2))

    return (
        (alpha_nb1, se_nb1, t_nb1, p_nb1),
        (alpha_nb2, se_nb2, t_nb2, p_nb2),
    )


def _fit_penalized_poisson_irls(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    *,
    l2_penalty: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ajuste un GLM de Poisson par IRLS régularisé L2 pour garantir la stabilité numérique."""
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    total_y = float(np.sum(y))
    total_exp = float(np.sum(np.exp(np.clip(offset, -30.0, 30.0))))
    if total_y > 0.0 and total_exp > 0.0:
        beta[0] = math.log(max(total_y / total_exp, 1e-8))

    pen_diag = np.full(p, max(float(l2_penalty), 1e-5), dtype=np.float64)
    pen_diag[0] = 1e-8
    P = np.diag(pen_diag)

    def _objective(b: np.ndarray) -> float:
        eta_loc = np.clip(X @ b + offset, -25.0, 25.0)
        mu_loc = np.exp(eta_loc)
        ll = float(np.sum(y * eta_loc - mu_loc))
        pen = 0.5 * float(b @ (P @ b))
        return -ll + pen

    obj_curr = _objective(beta)
    for _ in range(max(max_iter, 25)):
        eta = np.clip(X @ beta + offset, -25.0, 25.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu) - (P @ beta)
        H = (X.T * mu) @ X + P
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]

        step_scale = 1.0
        beta_next = beta + step
        while step_scale > 1e-6 and _objective(beta_next) > obj_curr + 1e-7:
            step_scale *= 0.5
            beta_next = beta + step_scale * step

        diff = float(np.max(np.abs(beta_next - beta)))
        beta = beta_next
        obj_curr = _objective(beta)
        if diff < tol:
            break

    eta_final = np.clip(X @ beta + offset, -25.0, 25.0)
    mu_final = np.maximum(np.exp(eta_final), 1e-12)
    info_mat = (X.T * mu_final) @ X + P
    try:
        cov_poisson = np.linalg.inv(info_mat)
    except np.linalg.LinAlgError:
        cov_poisson = np.linalg.pinv(info_mat)
    se_poisson = np.sqrt(np.maximum(np.diag(cov_poisson), 1e-12))
    return beta, se_poisson


class PoissonGLMFrequencyModel(FrequencyModel):
    """Modèle GLM de Poisson et Quasi-Poisson à lien logarithmique pour la fréquence.

    Modélise le nombre attendu de sinistres par police avec ``log(exposition)`` en offset
    (ou comme régresseur libre), choisit la modalité la plus exposée comme référence pour
    chaque variable catégorielle, et fournit les tests de déviance emboîtés, la table des
    relativités et les tests de surdispersion de Cameron-Trivedi.
    """

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = True

    _alpha: float
    _l1_ratio: float
    _max_iter: int
    _tol: float
    _include_interactions: bool
    _interaction_terms: Optional[tuple[tuple[str, str], ...]]
    _include_quadratic_age: bool
    _min_category_exposure: float
    _kept_category_levels: Optional[Mapping[str, tuple[str, ...]]]
    _backend: Optional[Mapping[str, Any]]
    dispersion: Optional[float]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        alpha: float = 0.0,
        l1_ratio: float = 0.0,
        max_iter: int = 100,
        tol: float = 1e-8,
        include_risk_year: Optional[bool] = None,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        include_interactions: bool = False,
        interaction_terms: Optional[Sequence[tuple[str, str]]] = None,
        include_quadratic_age: bool = False,
        min_category_exposure: float = 100.0,
        kept_category_levels: Optional[Mapping[str, Sequence[str]]] = None,
        exposure_treatment: str = "offset",
    ) -> None:
        """Initialise un modèle GLM de Poisson pour la fréquence des sinistres.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues (toutes jusqu'à ``phase`` par défaut).
            alpha: Coefficient de régularisation (>= 0.0).
            l1_ratio: Part de pénalisation L1 dans [0.0, 1.0].
            max_iter: Nombre maximal d'itérations (>= 1).
            tol: Tolérance de convergence (> 0.0).
            include_risk_year: Si True, inclut ``admi_risk_year`` comme contrôle temporel.
            reference_prediction_year: Exercice appliqué en prédiction aux exercices absents de l'apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            include_interactions: Si True, ajoute les interactions par défaut.
            interaction_terms: Paires ``(var1, var2)`` d'interactions à inclure.
            include_quadratic_age: Si True, ajoute le terme d'âge centré au carré.
            min_category_exposure: Exposition minimale (en années-police) par modalité catégorielle.
            kept_category_levels: Modalités conservées distinctes par colonne catégorielle.
            exposure_treatment: Traitement de l'exposition (``"offset"`` ou ``"free"``).

        Raises:
            ValueError: Si un hyperparamètre est hors bornes.
            NotImplementedError: Si l1_ratio est strictement positif.
        """
        resolved_features: Optional[Sequence[str]]
        if features is None and base_model is None and isinstance(phase, ModelingPhase):
            resolved_features = cumulative_phase_features(phase)
        elif features is None and base_model is not None and isinstance(phase, ModelingPhase):
            resolved_features = PHASE_FEATURES[phase]
        else:
            resolved_features = features

        resolved_inc_year = (
            (phase != ModelingPhase.PHASE_1_DRIVER_VEHICLE)
            if include_risk_year is None and isinstance(phase, ModelingPhase)
            else bool(include_risk_year)
            if include_risk_year is not None
            else False
        )

        super().__init__(
            phase,
            resolved_features,
            include_risk_year=resolved_inc_year if isinstance(include_risk_year, bool) or include_risk_year is None else include_risk_year,  # type: ignore[arg-type]
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
            exposure_treatment=exposure_treatment,  # type: ignore[arg-type]
        )
        self._alpha = alpha
        self._l1_ratio = l1_ratio
        self._max_iter = max_iter
        self._tol = tol
        self._include_interactions = include_interactions
        if interaction_terms is None:
            self._interaction_terms = None
        elif isinstance(interaction_terms, (str, bytes)) or not isinstance(interaction_terms, Sequence):
            self._interaction_terms = interaction_terms  # type: ignore[assignment]
        else:
            self._interaction_terms = tuple(
                (str(pair[0]), str(pair[1])) if isinstance(pair, Sequence) and len(pair) == 2 else pair  # type: ignore[misc]
                for pair in interaction_terms
            )
        self._include_quadratic_age = include_quadratic_age
        self._min_category_exposure = min_category_exposure
        self._kept_category_levels = _normalize_kept_category_levels(kept_category_levels)
        self._backend = None
        self.dispersion = None
        if not self._rep_ok():
            raise ValueError(f"Invalid hyperparameters for {type(self).__name__}")
        if self._l1_ratio > 0.0:
            raise NotImplementedError("l1_ratio > 0 is not implemented: only the L2 penalty is used")
        assert self._rep_ok()

    @property
    def _active_features(self) -> tuple[str, ...]:
        """Renvoie le tuple des variables explicatives actives du modèle."""
        return self._features

    @property
    def include_interactions(self) -> bool:
        """Indique si les interactions multiplicatives sont activées."""
        return self._include_interactions

    @property
    def interaction_terms(self) -> Optional[tuple[tuple[str, str], ...]]:
        """Renvoie les paires d'interactions demandées (ou None)."""
        return self._interaction_terms

    @property
    def include_quadratic_age(self) -> bool:
        """Indique si le terme quadratique centré sur l'âge du conducteur est inclus."""
        return self._include_quadratic_age

    @property
    def min_category_exposure(self) -> float:
        """Exposition minimale requise pour conserver une modalité catégorielle."""
        return self._min_category_exposure

    @property
    def kept_category_levels(self) -> Optional[Mapping[str, tuple[str, ...]]]:
        """Modalités conservées distinctes par variable catégorielle (les autres rejoignent la référence)."""
        return self._kept_category_levels

    @property
    def coefficients(self) -> Optional[Mapping[str, float]]:
        """Renvoie le mapping en lecture seule des coefficients estimés (ou None si non ajusté)."""
        if not self._is_fitted or self._backend is None:
            return None
        return self._backend.get("coefficients")

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres du modèle GLM de fréquence."""
        return {
            "alpha": self._alpha,
            "l1_ratio": self._l1_ratio,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "include_interactions": self._include_interactions,
            "interaction_terms": self._interaction_terms,
            "include_quadratic_age": self._include_quadratic_age,
            "min_category_exposure": self._min_category_exposure,
            "kept_category_levels": self._kept_category_levels,
            "exposure_treatment": self.exposure_treatment,
        }

    @staticmethod
    def _observed_claim_numbers(dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le vecteur du nombre de sinistres observés ``claim_number``."""
        return FrequencyModel._claim_counts(dataset)

    def _requested_interaction_pairs(self) -> tuple[tuple[str, str], ...]:
        """Détermine la liste ordonnée des paires d'interactions à construire."""
        if self._interaction_terms is not None:
            return self._interaction_terms
        if self._include_interactions:
            return _DEFAULT_INTERACTION_PAIRS
        return ()

    def _build_design_matrix_fit(
        self,
        prepared_dataset: PolicyDataset,
    ) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
        """Construit la matrice de design X et fige le schéma d'encodage sur l'entraînement."""
        n = prepared_dataset.size()
        deg = prepared_dataset.degenerate_columns()
        active_feats = [f for f in self._active_features if f not in deg]
        active_set = set(active_feats)

        exposures = self._exposure(prepared_dataset)
        total_exposure = float(np.sum(exposures))
        apply_rare_grouping = total_exposure > _MIN_TOTAL_EXPOSURE_FOR_RARE_GROUPING and self._min_category_exposure > 0.0

        raw_years = np.array(prepared_dataset.column_array("admi_risk_year"), dtype=np.int64, copy=True)
        unique_years = sorted(set(int(y) for y in raw_years.tolist()))
        year_active = bool(self._include_risk_year and len(unique_years) > 1 and "admi_risk_year" not in deg)
        if year_active and "admi_risk_year" not in active_set:
            active_feats.append("admi_risk_year")
            active_set.add("admi_risk_year")

        # Effet principal flg_missing_ycf : dès que veh_years_claim_free est actif et que
        # l'indicateur d'imputation n'est pas dégénéré, il est inséré juste après
        # veh_years_claim_free afin de capter le niveau de risque propre aux polices dont
        # l'historique était manquant (valeur imputée constante). Un indicateur dégénéré
        # (tout à 0 ou tout à 1) est retiré pour éviter une colonne colinéaire à l'intercept.
        flg_ycf_vec = np.asarray(extract_flg_missing_ycf(prepared_dataset), dtype=np.float64)
        flg_ycf_ok = _is_non_degenerate_binary(flg_ycf_vec)
        if "flg_missing_ycf" in active_set and not flg_ycf_ok:
            active_feats.remove("flg_missing_ycf")
            active_set.discard("flg_missing_ycf")
        elif flg_ycf_ok and "veh_years_claim_free" in active_set and "flg_missing_ycf" not in active_set:
            active_feats.insert(active_feats.index("veh_years_claim_free") + 1, "flg_missing_ycf")
            active_set.add("flg_missing_ycf")

        # Calcul des médianes d'imputation sur l'échantillon d'entraînement uniquement
        ycf_arr = prepared_dataset.column_array("veh_years_claim_free")
        valid_ycf = ycf_arr[~np.isnan(ycf_arr)]
        med_ycf = float(np.median(valid_ycf)) if valid_ycf.size > 0 else _DEFAULT_MEDIAN_YCF

        ya_arr = prepared_dataset.column_array("driv_y_age")
        flg_add_arr = prepared_dataset.column_array("driv_y_add_flg")
        valid_ya = ya_arr[(flg_add_arr == 1.0) & (~np.isnan(ya_arr))]
        med_ya = float(np.median(valid_ya)) if valid_ya.size > 0 else _DEFAULT_MEDIAN_YOUNG_AGE

        numeric_medians: dict[str, float] = {
            "veh_years_claim_free": med_ycf,
            "driv_y_age": med_ya,
        }
        for col in active_feats:
            if col not in _GLM_CATEGORICAL_COLUMNS and col not in (
                "flg_driv_m_age",
                "flg_veh_age",
                "flg_missing_ycf",
                "veh_years_claim_free",
                "driv_y_age",
            ):
                arr = prepared_dataset.column_array(col)
                valid = arr[~np.isnan(arr)]
                numeric_medians[col] = float(np.median(valid)) if valid.size > 0 else 0.0

        columns: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
        term_names: list[str] = ["Intercept"]

        base_levels: dict[str, str] = {}
        non_base_levels: dict[str, tuple[str, ...]] = {}
        rare_grouped_levels: dict[str, frozenset[str]] = {}
        merged_category_levels: dict[str, tuple[str, frozenset[str]]] = {}
        encoded_columns_by_name: dict[str, np.ndarray] = {}
        kept_spec: Mapping[str, tuple[str, ...]] = self._kept_category_levels or {}

        for col in active_feats:
            if col in _GLM_CATEGORICAL_COLUMNS:
                str_vals = _format_categorical_values(col, prepared_dataset, raw_years)
                exp_by_lvl, cnt_by_lvl = _level_totals(str_vals, exposures)
                kept_levels = kept_spec.get(col)

                rare_set: set[str] = set()
                if (
                    kept_levels is None
                    and apply_rare_grouping
                    and col not in ("admi_risk_year", "driv_y_add_flg")
                ):
                    for lvl, exp_sum in exp_by_lvl.items():
                        if exp_sum < self._min_category_exposure:
                            rare_set.add(lvl)
                if rare_set:
                    str_vals = [_RARE_LEVEL_TOKEN if v in rare_set else v for v in str_vals]
                    exp_by_lvl, cnt_by_lvl = _level_totals(str_vals, exposures)

                # Regroupement des modalités non significatives dans la modalité de référence :
                # seules les modalités conservées restent distinctes, les autres sont fusionnées
                # dans la modalité non conservée la plus exposée (nouvelle référence).
                merged_base: Optional[str] = None
                if kept_levels is not None:
                    kept_set = frozenset(kept_levels)
                    non_kept = [lvl for lvl in exp_by_lvl if lvl not in kept_set]
                    if non_kept:
                        merged_base = max(non_kept, key=lambda k: (exp_by_lvl[k], cnt_by_lvl[k], k))
                        present_kept = frozenset(lvl for lvl in exp_by_lvl if lvl in kept_set)
                        str_vals = [v if v in present_kept else merged_base for v in str_vals]
                        exp_by_lvl, cnt_by_lvl = _level_totals(str_vals, exposures)
                        merged_category_levels[col] = (merged_base, present_kept)

                if merged_base is not None:
                    base_lvl = merged_base
                elif col == "admi_risk_year" and "2024" in exp_by_lvl:
                    base_lvl = "2024"
                else:
                    base_lvl = max(
                        exp_by_lvl.keys(),
                        key=lambda k: (exp_by_lvl[k], cnt_by_lvl[k], k),
                    )
                other_lvls = tuple(sorted(k for k in exp_by_lvl if k != base_lvl))
                base_levels[col] = base_lvl
                non_base_levels[col] = other_lvls
                rare_grouped_levels[col] = frozenset(rare_set)

                vals_arr = np.asarray(str_vals, dtype=object)
                for lvl in other_lvls:
                    ind = np.where(vals_arr == lvl, 1.0, 0.0).astype(np.float64)
                    t_name = f"{col}[T.{lvl}]"
                    columns.append(ind)
                    term_names.append(t_name)
                    encoded_columns_by_name[t_name] = ind
            elif col == "driv_y_age":
                # Âge du second conducteur centré sur la médiane (environ 29 ans) des seconds
                # conducteurs et nul en l'absence de second conducteur : driv_y_add_flg[T.1]
                # mesure alors la log-relativité d'un second conducteur d'âge médian, sans
                # colinéarité avec driv_y_age (pente par année d'écart à la médiane).
                is_second_driver = flg_add_arr == 1.0
                ya_imputed = np.where(np.isnan(ya_arr), med_ya, ya_arr)
                vec = np.where(is_second_driver, ya_imputed - med_ya, 0.0).astype(np.float64)
                columns.append(vec)
                term_names.append("driv_y_age")
                encoded_columns_by_name["driv_y_age"] = vec
            elif col == "veh_years_claim_free":
                vec = np.where(np.isnan(ycf_arr), med_ycf, ycf_arr).astype(np.float64)
                columns.append(vec)
                term_names.append("veh_years_claim_free")
                encoded_columns_by_name["veh_years_claim_free"] = vec
            elif col == "flg_driv_m_age":
                vec = np.asarray(extract_flg_driv_m_age(prepared_dataset), dtype=np.float64)
                columns.append(vec)
                term_names.append("flg_driv_m_age")
                encoded_columns_by_name["flg_driv_m_age"] = vec
            elif col == "flg_veh_age":
                vec = np.asarray(extract_flg_veh_age(prepared_dataset), dtype=np.float64)
                columns.append(vec)
                term_names.append("flg_veh_age")
                encoded_columns_by_name["flg_veh_age"] = vec
            elif col == "flg_missing_ycf":
                vec = flg_ycf_vec
                columns.append(vec)
                term_names.append("flg_missing_ycf")
                encoded_columns_by_name["flg_missing_ycf"] = vec
            else:
                raw_arr = prepared_dataset.column_array(col)
                med_val = numeric_medians.get(col, 0.0)
                vec = np.where(np.isnan(raw_arr), med_val, raw_arr).astype(np.float64)
                columns.append(vec)
                term_names.append(col)
                encoded_columns_by_name[col] = vec

                if col == "driv_m_age" and self._include_quadratic_age:
                    sq_vec = (((vec - _REF_MAIN_DRIVER_AGE) / 10.0) ** 2).astype(np.float64)
                    columns.append(sq_vec)
                    term_names.append("driv_m_age_sq_centered")
                    encoded_columns_by_name["driv_m_age_sq_centered"] = sq_vec

        # Construction des interactions demandées dont les variables parentes sont présentes
        active_interaction_specs: list[dict[str, Any]] = []
        for pair in self._requested_interaction_pairs():
            a, b = pair
            pair_set = {a, b}
            if pair_set == {"driv_m_age", "flg_driv_m_age"}:
                if "driv_m_age" in encoded_columns_by_name:
                    flg_age = np.asarray(extract_flg_driv_m_age(prepared_dataset), dtype=np.float64)
                    inter_vec = encoded_columns_by_name["driv_m_age"] * flg_age
                    t_name = "inter[driv_m_age:flg_driv_m_age]"
                    columns.append(inter_vec)
                    term_names.append(t_name)
                    active_interaction_specs.append({"kind": "driv_m_age:flg_driv_m_age", "name": t_name})
            elif pair_set == {"veh_years_claim_free", "flg_missing_ycf"}:
                # Si flg_missing_ycf est déjà un effet principal, le produit (égal à la constante
                # imputée x flg_missing_ycf) lui est strictement colinéaire : terme ignoré.
                if "veh_years_claim_free" in encoded_columns_by_name and "flg_missing_ycf" not in encoded_columns_by_name:
                    flg_ycf = flg_ycf_vec
                    inter_vec = encoded_columns_by_name["veh_years_claim_free"] * flg_ycf
                    t_name = "inter[veh_years_claim_free:flg_missing_ycf]"
                    columns.append(inter_vec)
                    term_names.append(t_name)
                    active_interaction_specs.append({"kind": "veh_years_claim_free:flg_missing_ycf", "name": t_name})
            elif pair_set == {"driv_m_age", "veh_power"}:
                if "driv_m_age" in encoded_columns_by_name and "veh_power" in encoded_columns_by_name:
                    age_c = (encoded_columns_by_name["driv_m_age"] - _REF_MAIN_DRIVER_AGE) / 10.0
                    pow_c = (encoded_columns_by_name["veh_power"] - _REF_VEH_POWER) / 50.0
                    inter_vec = (age_c * pow_c).astype(np.float64)
                    t_name = "inter[driv_m_age:veh_power]"
                    columns.append(inter_vec)
                    term_names.append(t_name)
                    active_interaction_specs.append({"kind": "driv_m_age:veh_power", "name": t_name})
            elif pair_set == {"driv_m_age", "veh_age"}:
                if "driv_m_age" in encoded_columns_by_name and "veh_age" in encoded_columns_by_name:
                    age_c = (encoded_columns_by_name["driv_m_age"] - _REF_MAIN_DRIVER_AGE) / 10.0
                    vage_c = (encoded_columns_by_name["veh_age"] - _REF_VEH_AGE) / 5.0
                    inter_vec = (age_c * vage_c).astype(np.float64)
                    t_name = "inter[driv_m_age:veh_age]"
                    columns.append(inter_vec)
                    term_names.append(t_name)
                    active_interaction_specs.append({"kind": "driv_m_age:veh_age", "name": t_name})
            elif pair_set == {"veh_type", "veh_use"}:
                if "veh_type[T.van]" in encoded_columns_by_name and "veh_use" in base_levels:
                    is_van = encoded_columns_by_name["veh_type[T.van]"]
                    use_candidates = [
                        lvl
                        for lvl in non_base_levels.get("veh_use", ())
                        if lvl == "professional" or not apply_rare_grouping
                    ]
                    if "professional" not in use_candidates and "professional" in non_base_levels.get("veh_use", ()):
                        use_candidates.append("professional")
                    for u_lvl in use_candidates:
                        use_col_name = f"veh_use[T.{u_lvl}]"
                        if use_col_name in encoded_columns_by_name:
                            is_use = encoded_columns_by_name[use_col_name]
                            inter_vec = (is_van * is_use).astype(np.float64)
                            t_name = f"inter[veh_type[T.van]:veh_use[T.{u_lvl}]]"
                            columns.append(inter_vec)
                            term_names.append(t_name)
                            active_interaction_specs.append(
                                {
                                    "kind": "veh_type_van:veh_use",
                                    "use_level": u_lvl,
                                    "name": t_name,
                                }
                            )
            elif pair_set in ({"driv_m_age", "admi_risk_year"}, {"young_driver_u25", "year_2021"}):
                if "driv_m_age" in encoded_columns_by_name and (year_active or "admi_risk_year" in active_set):
                    is_u25 = np.where(encoded_columns_by_name["driv_m_age"] < 25.0, 1.0, 0.0)
                    is_2021 = np.where(raw_years == 2021, 1.0, 0.0)
                    inter_vec = (is_u25 * is_2021).astype(np.float64)
                    t_name = "inter[young_driver_u25:year_2021]"
                    columns.append(inter_vec)
                    term_names.append(t_name)
                    active_interaction_specs.append({"kind": "young_driver_u25:year_2021", "name": t_name})
            elif a in encoded_columns_by_name and b in encoded_columns_by_name:
                inter_vec = (encoded_columns_by_name[a] * encoded_columns_by_name[b]).astype(np.float64)
                t_name = f"inter[{a}:{b}]"
                columns.append(inter_vec)
                term_names.append(t_name)
                active_interaction_specs.append({"kind": "generic_product", "a": a, "b": b, "name": t_name})

        X = np.column_stack(columns).astype(np.float64)
        schema = {
            "active_features": tuple(active_feats),
            "base_levels": MappingProxyType(base_levels),
            "non_base_levels": MappingProxyType(non_base_levels),
            "rare_grouped_levels": MappingProxyType(rare_grouped_levels),
            "merged_category_levels": MappingProxyType(merged_category_levels),
            "numeric_medians": MappingProxyType(numeric_medians),
            "interaction_specs": tuple(MappingProxyType(s) for s in active_interaction_specs),
        }
        return X, tuple(term_names), schema

    def _build_design_matrix_predict(self, dataset: PolicyDataset) -> np.ndarray:
        """Reconstruit la matrice de design X_pred selon le schéma gelé à l'entraînement."""
        assert self._backend is not None
        n = dataset.size()
        active_feats: tuple[str, ...] = self._backend["active_features"]
        base_levels: Mapping[str, str] = self._backend["base_levels"]
        non_base_levels: Mapping[str, tuple[str, ...]] = self._backend["non_base_levels"]
        rare_grouped_levels: Mapping[str, frozenset[str]] = self._backend["rare_grouped_levels"]
        merged_category_levels: Mapping[str, tuple[str, frozenset[str]]] = self._backend.get(
            "merged_category_levels", MappingProxyType({})
        )
        numeric_medians: Mapping[str, float] = self._backend["numeric_medians"]
        interaction_specs: tuple[Mapping[str, Any], ...] = self._backend["interaction_specs"]

        effective_years = self._effective_risk_years(dataset, fitting=False)
        flg_add_arr = dataset.column_array("driv_y_add_flg")
        ya_arr = dataset.column_array("driv_y_age")
        ycf_arr = dataset.column_array("veh_years_claim_free")
        med_ya = float(numeric_medians.get("driv_y_age", _DEFAULT_MEDIAN_YOUNG_AGE))
        med_ycf = float(numeric_medians.get("veh_years_claim_free", _DEFAULT_MEDIAN_YCF))

        columns: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
        encoded_columns_by_name: dict[str, np.ndarray] = {}

        for col in active_feats:
            if col in _GLM_CATEGORICAL_COLUMNS:
                str_vals = _format_categorical_values(col, dataset, effective_years)
                rare_set = rare_grouped_levels.get(col, frozenset())
                known_lvls = frozenset(non_base_levels.get(col, ())) | {base_levels[col]}
                has_rare_bucket = _RARE_LEVEL_TOKEN in known_lvls
                if rare_set or has_rare_bucket:
                    str_vals = [
                        _RARE_LEVEL_TOKEN if (v in rare_set or (has_rare_bucket and v not in known_lvls)) else v
                        for v in str_vals
                    ]
                if col in merged_category_levels:
                    merged_base, present_kept = merged_category_levels[col]
                    str_vals = [v if v in present_kept else merged_base for v in str_vals]
                vals_arr = np.asarray(str_vals, dtype=object)
                for lvl in non_base_levels.get(col, ()):
                    ind = np.where(vals_arr == lvl, 1.0, 0.0).astype(np.float64)
                    t_name = f"{col}[T.{lvl}]"
                    columns.append(ind)
                    encoded_columns_by_name[t_name] = ind
            elif col == "driv_y_age":
                is_second_driver = flg_add_arr == 1.0
                ya_imputed = np.where(np.isnan(ya_arr), med_ya, ya_arr)
                vec = np.where(is_second_driver, ya_imputed - med_ya, 0.0).astype(np.float64)
                columns.append(vec)
                encoded_columns_by_name["driv_y_age"] = vec
            elif col == "veh_years_claim_free":
                vec = np.where(np.isnan(ycf_arr), med_ycf, ycf_arr).astype(np.float64)
                columns.append(vec)
                encoded_columns_by_name["veh_years_claim_free"] = vec
            elif col == "flg_driv_m_age":
                vec = np.asarray(extract_flg_driv_m_age(dataset), dtype=np.float64)
                columns.append(vec)
                encoded_columns_by_name["flg_driv_m_age"] = vec
            elif col == "flg_veh_age":
                vec = np.asarray(extract_flg_veh_age(dataset), dtype=np.float64)
                columns.append(vec)
                encoded_columns_by_name["flg_veh_age"] = vec
            elif col == "flg_missing_ycf":
                vec = np.asarray(extract_flg_missing_ycf(dataset), dtype=np.float64)
                columns.append(vec)
                encoded_columns_by_name["flg_missing_ycf"] = vec
            else:
                raw_arr = dataset.column_array(col)
                med_val = float(numeric_medians.get(col, 0.0))
                vec = np.where(np.isnan(raw_arr), med_val, raw_arr).astype(np.float64)
                columns.append(vec)
                encoded_columns_by_name[col] = vec

                if col == "driv_m_age" and self._include_quadratic_age:
                    sq_vec = (((vec - _REF_MAIN_DRIVER_AGE) / 10.0) ** 2).astype(np.float64)
                    columns.append(sq_vec)
                    encoded_columns_by_name["driv_m_age_sq_centered"] = sq_vec

        for spec in interaction_specs:
            kind = spec["kind"]
            if kind == "driv_m_age:flg_driv_m_age":
                flg_age = np.asarray(extract_flg_driv_m_age(dataset), dtype=np.float64)
                columns.append(encoded_columns_by_name["driv_m_age"] * flg_age)
            elif kind == "veh_years_claim_free:flg_missing_ycf":
                flg_ycf = np.asarray(extract_flg_missing_ycf(dataset), dtype=np.float64)
                columns.append(encoded_columns_by_name["veh_years_claim_free"] * flg_ycf)
            elif kind == "driv_m_age:veh_power":
                age_c = (encoded_columns_by_name["driv_m_age"] - _REF_MAIN_DRIVER_AGE) / 10.0
                pow_c = (encoded_columns_by_name["veh_power"] - _REF_VEH_POWER) / 50.0
                columns.append((age_c * pow_c).astype(np.float64))
            elif kind == "driv_m_age:veh_age":
                age_c = (encoded_columns_by_name["driv_m_age"] - _REF_MAIN_DRIVER_AGE) / 10.0
                vage_c = (encoded_columns_by_name["veh_age"] - _REF_VEH_AGE) / 5.0
                columns.append((age_c * vage_c).astype(np.float64))
            elif kind == "veh_type_van:veh_use":
                u_lvl = spec["use_level"]
                use_col_name = f"veh_use[T.{u_lvl}]"
                if "veh_type[T.van]" in encoded_columns_by_name and use_col_name in encoded_columns_by_name:
                    is_van = encoded_columns_by_name["veh_type[T.van]"]
                    is_use = encoded_columns_by_name[use_col_name]
                else:
                    vtype_vals = np.asarray(
                        _format_categorical_values("veh_type", dataset, effective_years),
                        dtype=object,
                    )
                    vuse_vals = np.asarray(
                        _format_categorical_values("veh_use", dataset, effective_years),
                        dtype=object,
                    )
                    is_van = np.where(vtype_vals == "van", 1.0, 0.0)
                    is_use = np.where(vuse_vals == u_lvl, 1.0, 0.0)
                columns.append((is_van * is_use).astype(np.float64))
            elif kind == "young_driver_u25:year_2021":
                is_u25 = np.where(encoded_columns_by_name["driv_m_age"] < 25.0, 1.0, 0.0)
                is_2021 = np.where(effective_years == 2021, 1.0, 0.0)
                columns.append((is_u25 * is_2021).astype(np.float64))
            elif kind == "generic_product":
                columns.append(
                    (encoded_columns_by_name[spec["a"]] * encoded_columns_by_name[spec["b"]]).astype(np.float64)
                )

        return np.column_stack(columns).astype(np.float64)

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GLM de Poisson sur toutes les polices d'entraînement."""
        y = np.asarray(self._observed_claim_numbers(prepared_dataset), dtype=np.float64)
        if float(np.sum(y)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGLMFrequencyModel")

        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        X, term_names, schema = self._build_design_matrix_fit(prepared_dataset)
        if self.exposure_treatment == "free":
            X = np.column_stack([X, self._log_exposure_covariate(prepared_dataset)])
            term_names = (*term_names, LOG_EXPOSURE_TERM)
        n, p = X.shape

        beta: Optional[np.ndarray] = None
        se_poisson: Optional[np.ndarray] = None

        # Ajustement via statsmodels.api.GLM lorsque le problème est non pénalisé et de plein rang
        if self._alpha == 0.0 and n > p and _scaled_rank(X) == p:
            try:
                glm_mod = sm.GLM(
                    y,
                    X,
                    family=sm.families.Poisson(link=sm.families.links.Log()),
                    offset=offset,
                )
                res = glm_mod.fit(maxiter=self._max_iter, tol=self._tol)
                b_cand = np.asarray(res.params, dtype=np.float64)
                se_cand = np.asarray(res.bse, dtype=np.float64)
                if (
                    bool(getattr(res, "converged", True))
                    and np.all(np.isfinite(b_cand))
                    and np.all(np.isfinite(se_cand))
                    and np.all(se_cand > 0.0)
                    and float(np.max(np.abs(b_cand))) < 25.0
                ):
                    beta = b_cand
                    se_poisson = se_cand
            except Exception:
                beta = None
                se_poisson = None

        # Repli numérique robuste (IRLS avec régularisation L2 légère)
        if beta is None or se_poisson is None:
            beta, se_poisson = _fit_penalized_poisson_irls(
                X,
                y,
                offset,
                l2_penalty=max(self._alpha, 1e-5),
                max_iter=self._max_iter,
                tol=self._tol,
            )

        eta_hat = np.clip(X @ beta + offset, -30.0, 30.0)
        mu_hat = np.clip(np.exp(eta_hat), 1e-12, None)

        # Déviance du modèle et déviance nulle
        pos_mask = y > 0.0
        dev_terms = np.zeros(n, dtype=np.float64)
        dev_terms[pos_mask] = y[pos_mask] * np.log(y[pos_mask] / mu_hat[pos_mask])
        deviance = float(max(0.0, 2.0 * np.sum(dev_terms - (y - mu_hat))))
        mean_deviance = float(deviance / max(n, 1))

        # Le modèle nul garde le même offset que le modèle ajusté et n'estime qu'une constante
        exp_offset = np.exp(np.clip(offset, -30.0, 30.0))
        mu_0 = np.clip(exp_offset * (float(np.sum(y)) / max(float(np.sum(exp_offset)), 1e-12)), 1e-12, None)
        null_terms = np.zeros(n, dtype=np.float64)
        null_terms[pos_mask] = y[pos_mask] * np.log(y[pos_mask] / mu_0[pos_mask])
        null_deviance = float(max(0.0, 2.0 * np.sum(null_terms - (y - mu_0))))

        # Log-vraisemblance, AIC, BIC et R2 de McFadden
        log_fact_y = scipy.special.gammaln(y + 1.0)
        log_likelihood = float(np.sum(y * np.log(mu_hat) - mu_hat - log_fact_y))
        null_log_likelihood = float(np.sum(y * np.log(mu_0) - mu_0 - log_fact_y))
        pseudo_r2_mcfadden = (
            float(1.0 - (log_likelihood / null_log_likelihood))
            if abs(null_log_likelihood) > 1e-12
            else 0.0
        )

        df_model = int(max(p - 1, 0))
        df_resid = int(max(n - p, 1))
        phi_pearson = float(np.sum(((y - mu_hat) ** 2) / mu_hat) / df_resid)
        aic = float(-2.0 * log_likelihood + 2.0 * p)
        bic = float(-2.0 * log_likelihood + p * math.log(max(n, 1)))

        # Inférence sous Poisson (phi = 1) et Quasi-Poisson (phi = phi_pearson)
        se_poisson_safe = np.maximum(se_poisson, 1e-12)
        se_quasipoisson = se_poisson_safe * math.sqrt(max(phi_pearson, 1e-12))
        z_values_poisson = beta / se_poisson_safe
        p_values_poisson = 2.0 * scipy.stats.norm.sf(np.abs(z_values_poisson))
        t_values_quasipoisson = beta / np.maximum(se_quasipoisson, 1e-12)
        p_values_quasipoisson = 2.0 * scipy.stats.t.sf(np.abs(t_values_quasipoisson), df=df_resid)
        relativities = np.exp(np.clip(beta, -30.0, 30.0))

        # Tests de surdispersion de Cameron-Trivedi (NB1 et NB2)
        ct_nb1, ct_nb2 = _cameron_trivedi_regressions(y, mu_hat)

        sum_y = float(np.sum(y))
        sum_mu = float(np.sum(mu_hat))
        balance_factor = float(sum_y / sum_mu) if sum_y > 0.0 and sum_mu > 0.0 else 1.0

        for arr in (
            beta,
            se_poisson_safe,
            se_quasipoisson,
            z_values_poisson,
            p_values_poisson,
            t_values_quasipoisson,
            p_values_quasipoisson,
            relativities,
        ):
            arr.flags.writeable = False

        coefficients_map = MappingProxyType(dict(zip(term_names, map(float, beta.tolist()))))

        backend_data: dict[str, Any] = {
            **schema,
            "term_names": term_names,
            "beta": beta,
            "coefficients": coefficients_map,
            "relativities": relativities,
            "std_errors_poisson": se_poisson_safe,
            "std_errors_quasipoisson": se_quasipoisson,
            "z_values_poisson": z_values_poisson,
            "p_values_poisson": p_values_poisson,
            "t_values_quasipoisson": t_values_quasipoisson,
            "p_values_quasipoisson": p_values_quasipoisson,
            "deviance": deviance,
            "mean_deviance": mean_deviance,
            "null_deviance": null_deviance,
            "log_likelihood": log_likelihood,
            "null_log_likelihood": null_log_likelihood,
            "pseudo_r2_mcfadden": pseudo_r2_mcfadden,
            "phi_pearson": phi_pearson,
            "aic": aic,
            "bic": bic,
            "df_model": df_model,
            "df_resid": df_resid,
            "n_obs": int(n),
            "n_params": int(p),
            "cameron_trivedi_nb1": ct_nb1,
            "cameron_trivedi_nb2": ct_nb2,
            "balance_factor": balance_factor,
        }
        return self._fitted_copy(
            prepared_dataset,
            _backend=MappingProxyType(backend_data),
            dispersion=float(phi_pearson),
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted via fit() before predict()")
        X_pred = self._build_design_matrix_predict(dataset)
        if self.exposure_treatment == "free":
            X_pred = np.column_stack([X_pred, self._log_exposure_covariate(dataset)])
        beta: np.ndarray = self._backend["beta"]
        offset = self._total_log_offset(dataset)
        eta = X_pred @ beta + offset
        balance_factor = float(self._backend["balance_factor"])
        preds = balance_factor * np.exp(np.clip(eta, -30.0, 30.0))
        return np.asarray(preds, dtype=np.float64)

    def relativity_table(self, use_quasipoisson: bool = True) -> pd.DataFrame:
        """Construit la table des coefficients, relativités exp(beta) et intervalles de confiance à 95 %.

        Args:
            use_quasipoisson: Si True, utilise les erreurs-types Quasi-Poisson pour l'IC à 95 %.

        Returns:
            DataFrame des coefficients, relativités, intervalles de confiance et p-valeurs.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore entraîné.
        """
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted before calling relativity_table()")
        beta: np.ndarray = self._backend["beta"]
        relativities: np.ndarray = self._backend["relativities"]
        se_p: np.ndarray = self._backend["std_errors_poisson"]
        pval_p: np.ndarray = self._backend["p_values_poisson"]
        se_qp: np.ndarray = self._backend["std_errors_quasipoisson"]
        pval_qp: np.ndarray = self._backend["p_values_quasipoisson"]
        se_ci = se_qp if use_quasipoisson else se_p
        # Quantile de Student en Quasi-Poisson, comme pour les p-valeurs ; quantile normal sinon.
        df_resid = float(self._backend.get("df_resid", np.inf))
        z_crit = float(scipy.stats.t.ppf(0.975, df=df_resid)) if use_quasipoisson else 1.959963984540054
        ci_low = np.exp(np.clip(beta - z_crit * se_ci, -30.0, 30.0))
        ci_high = np.exp(np.clip(beta + z_crit * se_ci, -30.0, 30.0))
        return pd.DataFrame(
            {
                "term": list(self._backend["term_names"]),
                "coef": beta.copy(),
                "relativity": relativities.copy(),
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "std_err_poisson": se_p.copy(),
                "p_value_poisson": pval_p.copy(),
                "std_err_qp": se_qp.copy(),
                "p_value_qp": pval_qp.copy(),
            }
        )

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un dictionnaire récapitulatif des diagnostics statistiques du GLM.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore entraîné.
        """
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted before calling diagnostics_summary()")
        return {
            "n_obs": int(self._backend["n_obs"]),
            "n_params": int(self._backend["n_params"]),
            "df_model": int(self._backend["df_model"]),
            "df_resid": int(self._backend["df_resid"]),
            "log_likelihood": float(self._backend["log_likelihood"]),
            "null_deviance": float(self._backend["null_deviance"]),
            "deviance": float(self._backend["deviance"]),
            "mean_deviance": float(self._backend["mean_deviance"]),
            "pseudo_r2_mcfadden": float(self._backend["pseudo_r2_mcfadden"]),
            "phi_pearson": float(self._backend["phi_pearson"]),
            "aic": float(self._backend["aic"]),
            "bic": float(self._backend["bic"]),
            "balance_factor": float(self._backend["balance_factor"]),
            "cameron_trivedi_nb1": tuple(self._backend["cameron_trivedi_nb1"]),
            "cameron_trivedi_nb2": tuple(self._backend["cameron_trivedi_nb2"]),
            "base_levels": dict(self._backend["base_levels"]),
        }

    def compare_nested(self, larger_model: PoissonGLMFrequencyModel) -> dict[str, float]:
        """Compare ce modèle restreint avec un modèle plus complet par test de déviance emboîté.

        Args:
            larger_model: Modèle GLM contenant davantage de paramètres.

        Returns:
            Dictionnaire des statistiques de test (Chi2 Poisson, Fisher Quasi-Poisson, AIC, BIC).

        Raises:
            UnfittedModelError: Si l'un des deux modèles n'est pas entraîné.
            TypeError: Si ``larger_model`` n'est pas un GLM non pénalisé par des splines.
            ValueError: Si les deux modèles ne sont pas ajustés sur les mêmes polices.
        """
        if not isinstance(larger_model, PoissonGLMFrequencyModel):
            raise TypeError(
                f"larger_model must be a PoissonGLMFrequencyModel, got {type(larger_model).__name__}"
            )
        if not self._is_fitted or self._backend is None or not larger_model._is_fitted or larger_model._backend is None:
            raise UnfittedModelError("Both models must be fitted before calling compare_nested()")
        if larger_model._backend.get("edf_total") is not None:
            raise TypeError("larger_model is a penalized GAM: compare models by cross-validation or AIC instead")
        if int(self._backend["n_obs"]) != int(larger_model._backend["n_obs"]):
            raise ValueError("both models must be fitted on the same policies")

        delta_df = float(larger_model._backend["df_model"] - self._backend["df_model"])
        delta_deviance = float(self._backend["deviance"] - larger_model._backend["deviance"])

        if delta_df > 0.0 and delta_deviance > 0.0:
            chi2_p_value = float(scipy.stats.chi2.sf(delta_deviance, df=delta_df))
        else:
            chi2_p_value = 1.0

        phi_1 = max(float(larger_model.dispersion or larger_model._backend["phi_pearson"]), 1e-12)
        df_resid_1 = max(float(larger_model._backend["df_resid"]), 1.0)
        if delta_df > 0.0:
            f_stat_qp = float((max(delta_deviance, 0.0) / delta_df) / phi_1)
            f_p_value_qp = (
                float(scipy.stats.f.sf(f_stat_qp, dfn=delta_df, dfd=df_resid_1))
                if f_stat_qp > 0.0
                else 1.0
            )
        else:
            f_stat_qp = 0.0
            f_p_value_qp = 1.0

        delta_aic = float(larger_model._backend["aic"] - self._backend["aic"])
        delta_bic = float(larger_model._backend["bic"] - self._backend["bic"])

        return {
            "delta_df": delta_df,
            "delta_deviance": delta_deviance,
            "chi2_p_value": chi2_p_value,
            "f_stat_qp": f_stat_qp,
            "f_p_value_qp": f_p_value_qp,
            "delta_aic": delta_aic,
            "delta_bic": delta_bic,
        }

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence interne des hyperparamètres et des résultats appris."""
        if not (
            super()._rep_ok()
            and _is_real(self._alpha, 0.0)
            and _is_real(self._l1_ratio, 0.0, 1.0)
            and _is_int(self._max_iter, 1)
            and _is_real(self._tol, 0.0, low_open=True)
            and isinstance(getattr(self, "_include_interactions", False), bool)
            and _is_valid_interaction_terms(getattr(self, "_interaction_terms", None))
            and isinstance(getattr(self, "_include_quadratic_age", False), bool)
            and _is_real(getattr(self, "_min_category_exposure", 100.0), 0.0)
            and _is_valid_kept_category_levels(getattr(self, "_kept_category_levels", None))
        ):
            return False
        if not self._is_fitted:
            return self._backend is None and self.dispersion is None
        return (
            isinstance(self._backend, Mapping)
            and "beta" in self._backend
            and "balance_factor" in self._backend
            and _is_real(self.dispersion, 0.0, low_open=True)
        )