"""Gradient boosting de Poisson pour la fréquence des sinistres, avec l'exposition en offset.

Deux moteurs partagent le même schéma de variables :

- ``"sklearn"`` : arbres CART ajustés au critère de Newton (réponse de travail ``(y - mu) / mu``
  pondérée par la hessienne ``mu``), feuilles estimées par maximum a posteriori Poisson-Gamma ;
- ``"lightgbm"`` : histogrammes et variables catégorielles natives régularisées.

Le schéma évite les sources de « coupures fantômes » des versions précédentes :

- la géographie entre par la région (3 modalités) et la province (11) belges plutôt que par les
  40 codes postaux (``geo_granularity``) ;
- les modalités peu exposées sont regroupées dans ``_RARE_OR_UNSEEN_`` selon l'exposition seule ;
- aucune modalité n'est remplacée par sa fréquence observée sur les polices qui font pousser les
  arbres : catégorielles natives (``lightgbm``) ou indicatrices (``sklearn``) jusqu'à 12 modalités,
  encodage de crédibilité hors pli au-delà (sur les deux moteurs, la recherche de la meilleure
  partition de nombreuses modalités suivant sinon le bruit de Poisson) ;
- l'absence structurelle de ``driv_y_age`` (pas de jeune conducteur déclaré) reste distincte de tout
  âge observé (NaN natif sous ``lightgbm``, valeur sentinelle hors plage sous ``sklearn``).

Le nombre d'arbres se choisit de préférence en validation croisée sur toute la trajectoire
(``fit_tree_checkpoints`` et ``predict_checkpoints``), en apprenant sur toutes les polices du pli ;
une part tenue à l'écart (``validation_fraction``) reste possible.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import (
    CATEGORICAL_FEATURES,
    PHASE_FEATURES,
    ActuarialModel,
    FrequencyModel,
    cumulative_phase_features,
)
from actuarial_pricing.modeling.frequency._tree_features import (
    _MISSING_LEVEL,
    YEAR_COLUMN,
    TreeFeatureMixin,
    _PoissonDevianceScorer,
    ids_digest,
    mean_poisson_deviance,
)
from actuarial_pricing.modeling.frequency._tree_features import level_label as _label_of
from actuarial_pricing.modeling.frequency.glm import _province, _region

__all__ = ["GBMFrequencyModel"]

_BACKENDS: Final[tuple[str, ...]] = ("sklearn", "lightgbm")
_GEO_SOURCE: Final[str] = "geo_postcode_2digits"
_GEO_REGION: Final[str] = "geo_region"
_GEO_PROVINCE: Final[str] = "geo_province"
# Colonnes géographiques vues par les arbres selon la granularité demandée.
_GEO_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "province_region": (_GEO_REGION, _GEO_PROVINCE),
        "region": (_GEO_REGION,),
        "all": (_GEO_REGION, _GEO_PROVINCE, _GEO_SOURCE),
        "raw": (_GEO_SOURCE,),
    }
)
_DERIVED_CATEGORICAL: Final[frozenset[str]] = frozenset({_GEO_REGION, _GEO_PROVINCE})
_RARE_LEVEL: Final[str] = "_RARE_OR_UNSEEN_"
# Variables dont la valeur manquante est structurelle (non définie) et non une donnée perdue.
_STRUCTURAL_MISSING: Final[frozenset[str]] = frozenset({"driv_y_age"})
_MISSING_SENTINEL: Final[float] = 999.0
# Au-delà de ce nombre de modalités, les deux moteurs passent à l'encodage de crédibilité hors pli.
_MAX_ONEHOT_LEVELS: Final[int] = 12
_TARGET_ENCODING_FOLDS: Final[int] = 5
# Hessienne de LightGBM en Poisson : mu * exp(poisson_max_delta_step) ; on la ramène en sinistres attendus.
_LGB_MAX_DELTA_STEP: Final[float] = 0.7
# Borne de sécurité de la correction logarithmique d'une feuille (avant taux d'apprentissage).
_LEAF_STEP_CLIP: Final[float] = 3.0
_PRED_CHUNK_SIZE: Final[int] = 8192
_PRED_BATCH_ROWS: Final[int] = 200_000

GeoGranularity = Literal["province_region", "region", "all", "raw"]


def _is_int(x: object, minimum: int = 0) -> bool:
    """Renvoie True si x est un entier supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False, high_open: bool = False) -> bool:
    """Renvoie True si x est un réel fini compris dans les bornes indiquées."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and (x < high if high_open else x <= high)


def _freeze_constraints(constraints: object) -> object:
    """Fige les contraintes de monotonie (triées) ; renvoie None si aucune n'est donnée."""
    if constraints is None:
        return None
    if isinstance(constraints, Mapping):
        return MappingProxyType(dict(sorted(constraints.items(), key=lambda kv: str(kv[0]))))
    return constraints


def _stratified_holdout(y: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Renvoie un masque des polices tenues à l'écart, avec la même part de polices sinistrées."""
    held = np.zeros(y.size, dtype=bool)
    for group in (np.flatnonzero(y > 0.0), np.flatnonzero(y <= 0.0)):
        if group.size >= 2:
            k = min(max(1, int(round(fraction * group.size))), group.size - 1)
            held[rng.choice(group, size=k, replace=False)] = True
    return held


def _unique_labels(dataset: PolicyDataset, column: str) -> tuple[list[str], np.ndarray]:
    """Modalités textuelles des valeurs brutes distinctes d'une colonne et numéro de valeur de chaque police.

    Le tri porte sur les valeurs brutes (rapide) ; plusieurs valeurs peuvent partager un libellé
    (plusieurs codes postaux dans une même province).
    """
    source = _GEO_SOURCE if column in _DERIVED_CATEGORICAL else column
    arr = dataset.column_array(source)
    uniq, inverse = np.unique(arr, return_inverse=True)
    inverse = inverse.reshape(-1)
    if column in _DERIVED_CATEGORICAL:
        u = np.asarray(uniq, dtype=np.float64)
        labels = np.full(u.shape, _MISSING_LEVEL, dtype=object)
        ok = np.isfinite(u)
        if bool(ok.any()):
            labels[ok] = (_region if column == _GEO_REGION else _province)(u[ok].astype(np.int64))
        return [str(v) for v in labels.tolist()], inverse
    if uniq.dtype.kind in "USO":
        return [str(v) for v in uniq.tolist()], inverse
    # Mêmes libellés que category_labels (driv_y_add_flg : "1" pour 1, "0" sinon ; "Missing" pour NaN).
    out: list[str] = []
    for v in uniq.tolist():
        fv = float(v)
        if math.isnan(fv):
            out.append(_MISSING_LEVEL)
        elif column == "driv_y_add_flg":
            out.append("1" if fv == 1.0 else "0")
        else:
            out.append(str(int(fv)))
    return out, inverse


def _is_categorical(column: str) -> bool:
    """Renvoie True si la colonne est traitée en modalités."""
    return column in CATEGORICAL_FEATURES or column in _DERIVED_CATEGORICAL


def _credibility_table(codes: np.ndarray, y: np.ndarray, w: np.ndarray, n_levels: int, prior: float) -> tuple[np.ndarray, float]:
    """Fréquence de crédibilité Poisson-Gamma de chaque modalité et fréquence du portefeuille."""
    c0 = float((y.sum() + 1e-9) / max(float(w.sum()), 1e-12))
    idx = np.where(codes >= 0, codes, n_levels)
    claims = np.bincount(idx, weights=y, minlength=n_levels + 1)[:n_levels]
    volume = np.bincount(idx, weights=w, minlength=n_levels + 1)[:n_levels]
    denom = prior / c0 + volume
    safe = np.where(denom > 0.0, denom, 1.0)
    return np.where(denom > 0.0, (prior + claims) / safe, c0), c0


def _categorical_block(codes: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    """Encode les modalités (numéros, -1 pour une modalité inconnue) selon le mode du schéma."""
    n = codes.size
    mode = spec["mode"]
    if mode == "native":
        return np.where(codes >= 0, codes, np.nan).astype(np.float32)[:, None]
    if mode == "onehot":
        block = np.zeros((n, len(spec["levels"])), dtype=np.float32)
        ok = np.flatnonzero(codes >= 0)
        block[ok, codes[ok]] = 1.0
        return block
    table = np.append(np.asarray(spec["te_values"], dtype=np.float64), spec["te_default"])
    return table[np.where(codes >= 0, codes, table.size - 1)].astype(np.float32)[:, None]


def _node_statistics(tree_: Any, leaf: np.ndarray, y: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sinistres observés et attendus de chaque nœud (feuilles agrégées vers la racine)."""
    n_nodes = tree_.node_count
    claims = np.bincount(leaf, weights=y, minlength=n_nodes)
    expected = np.bincount(leaf, weights=mu, minlength=n_nodes)
    left, right = tree_.children_left, tree_.children_right
    # Les enfants portent toujours un numéro plus grand que leur parent.
    for node in range(n_nodes - 1, -1, -1):
        if left[node] != -1:
            claims[node] = claims[left[node]] + claims[right[node]]
            expected[node] = expected[left[node]] + expected[right[node]]
    return claims, expected


def _leaf_steps(tree_: Any, leaf: np.ndarray, y: np.ndarray, mu: np.ndarray, prior: float, monotone: Optional[np.ndarray]) -> np.ndarray:
    """Correction logarithmique de chaque nœud : log((prior + sinistres) / (prior + sinistres attendus)).

    Si des contraintes de monotonie s'appliquent (indexées par colonne de l'arbre), les valeurs sont
    bornées de haut en bas comme dans LightGBM (méthode « basic ») : à chaque coupure sur une variable
    contrainte, toutes les feuilles d'un côté restent sous le point milieu et celles de l'autre au-dessus.
    """
    claims, expected = _node_statistics(tree_, leaf, y, mu)
    prior = max(prior, 1e-8)
    raw = np.clip(np.log((prior + claims) / (prior + expected)), -_LEAF_STEP_CLIP, _LEAF_STEP_CLIP)
    if monotone is None or not bool(np.any(monotone != 0)):
        return raw
    n_nodes = tree_.node_count
    left, right, feature = tree_.children_left, tree_.children_right, tree_.feature
    lo, hi = np.full(n_nodes, -np.inf), np.full(n_nodes, np.inf)
    for node in range(n_nodes):
        if left[node] == -1:
            continue
        lc, rc = left[node], right[node]
        lo[lc], hi[lc], lo[rc], hi[rc] = lo[node], hi[node], lo[node], hi[node]
        sign = int(monotone[feature[node]])
        if sign == 0:
            continue
        v_left = float(np.clip(raw[lc], lo[node], hi[node]))
        v_right = float(np.clip(raw[rc], lo[node], hi[node]))
        if sign * (v_right - v_left) < 0.0:
            mid = float(np.clip(raw[node], lo[node], hi[node]))
        else:
            mid = 0.5 * (v_left + v_right)
        if sign > 0:
            hi[lc], lo[rc] = min(hi[node], mid), max(lo[node], mid)
        else:
            lo[lc], hi[rc] = max(lo[node], mid), min(hi[node], mid)
    return np.clip(raw, lo, hi)


def _boosted_score(
    initial: float,
    trees: Sequence[DecisionTreeRegressor],
    steps: Sequence[np.ndarray],
    columns: Sequence[np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    """Score (logarithme de la fréquence par unité de volume) des arbres sklearn, avant équilibrage."""
    n = x.shape[0]
    score = np.full(n, initial, dtype=np.float64)
    for c0 in range(0, n, _PRED_CHUNK_SIZE):
        c1 = min(c0 + _PRED_CHUNK_SIZE, n)
        xc = x[c0:c1]
        sc = score[c0:c1]
        for tree, step, cols in zip(trees, steps, columns):
            sc += step[tree.apply(np.ascontiguousarray(xc[:, cols]), check_input=False)]
    return score


class GBMFrequencyModel(TreeFeatureMixin, FrequencyModel):
    """Gradient boosting de Poisson à lien logarithmique pour la fréquence.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        n_estimators: Nombre d'arbres (nombre maximal si une part est tenue à l'écart) (>= 1).
        learning_rate: Taux d'apprentissage dans (0, 1].
        interaction_depth: Nombre de coupures par arbre (>= 1) ; 1 donne un modèle additif.
        min_child_samples: Nombre minimal de polices par feuille (>= 1).
        subsample: Part des polices tirée sans remise pour chaque arbre, dans (0, 1].
        colsample_bytree: Part des variables tirée pour chaque arbre, dans (0, 1].
        min_sum_hessian_in_leaf: Nombre minimal de sinistres attendus par feuille (>= 0).
        reg_lambda: Régularisation des feuilles, en sinistres attendus (>= 0) : paramètre de la loi a
            priori Gamma sous ``sklearn``, pénalité L2 sous ``lightgbm``.
        validation_fraction: Part des polices tenue à l'écart pour choisir le nombre d'arbres, dans
            (0, 1) ; None (défaut) pour apprendre sur toutes les polices avec ``n_estimators`` arbres.
        n_iter_no_change: Arrêt après ce nombre d'arbres sans amélioration sur la part tenue à l'écart
            (None : jamais) ; exige ``validation_fraction``.
        monotone_constraints: Sens imposé (-1, 0 ou +1) à l'effet de variables numériques, par exemple
            ``{"cont_seniority": -1}`` (``var.monotone`` du cours).
        geo_granularity: Géographie vue par les arbres : ``"province_region"`` (défaut), ``"region"``,
            ``"all"`` (région, province et code postal) ou ``"raw"`` (code postal seul).
        min_category_exposure: Exposition minimale (années-polices) d'une modalité gardée à part (>= 0).
        cat_smooth: Lissage des catégorielles natives (``lightgbm``) et poids a priori, en sinistres, de
            l'encodage hors pli des catégorielles de plus de 12 modalités (>= 0).
        cat_l2: Pénalité L2 des coupures catégorielles natives (``lightgbm``) (>= 0).
        max_cat_to_onehot: Nombre de modalités jusqu'auquel ``lightgbm`` coupe une contre toutes (>= 1).
        random_state: Graine aléatoire (>= 0 ou None).
        n_jobs: Nombre de fils d'exécution de ``lightgbm`` (>= 1, ou -1 pour tous) ; sans effet sur le modèle.
        include_risk_year: Si True, ajoute l'exercice comme variable.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
        base_model: Modèle d'une phase précédente utilisé en offset.
        backend: Moteur d'entraînement (``"sklearn"`` par défaut ou ``"lightgbm"``).

    Raises:
        ValueError: Si un hyperparamètre est invalide.
    """

    objective: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _backend: Optional[Mapping[str, Any]]
    _engine: str

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 3000,
        learning_rate: float = 0.01,
        interaction_depth: int = 2,
        min_child_samples: int = 500,
        subsample: float = 0.5,
        colsample_bytree: float = 0.8,
        min_sum_hessian_in_leaf: float = 5.0,
        reg_lambda: float = 5.0,
        validation_fraction: Optional[float] = None,
        n_iter_no_change: Optional[int] = None,
        monotone_constraints: Optional[Mapping[str, int]] = None,
        geo_granularity: GeoGranularity = "province_region",
        min_category_exposure: float = 1000.0,
        cat_smooth: float = 50.0,
        cat_l2: float = 10.0,
        max_cat_to_onehot: int = 4,
        random_state: Optional[int] = None,
        n_jobs: int = 1,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        backend: Literal["sklearn", "lightgbm"] = "sklearn",
    ) -> None:
        if features is None and isinstance(phase, ModelingPhase):
            features = cumulative_phase_features(phase) if base_model is None else PHASE_FEATURES[phase]
        super().__init__(phase, features, include_risk_year=include_risk_year, reference_prediction_year=reference_prediction_year, base_model=base_model)
        self._n_estimators = n_estimators
        self._learning_rate = learning_rate
        self._interaction_depth = interaction_depth
        self._min_child_samples = min_child_samples
        self._subsample = subsample
        self._colsample_bytree = colsample_bytree
        self._min_sum_hessian_in_leaf = min_sum_hessian_in_leaf
        self._reg_lambda = reg_lambda
        self._validation_fraction = validation_fraction
        self._n_iter_no_change = n_iter_no_change
        self._monotone_constraints = _freeze_constraints(monotone_constraints)
        self._geo_granularity = geo_granularity
        self._min_category_exposure = min_category_exposure
        self._cat_smooth = cat_smooth
        self._cat_l2 = cat_l2
        self._max_cat_to_onehot = max_cat_to_onehot
        self._random_state = random_state
        self._n_jobs = n_jobs
        self._engine = backend
        self._backend = None
        if not self._rep_ok():
            raise ValueError(f"invalid hyperparameters for {type(self).__name__}")

    # ------------------------------------------------------------------------------------------
    # Accesseurs
    # ------------------------------------------------------------------------------------------

    @property
    def interaction_depth(self) -> int:
        """Nombre de coupures par arbre."""
        return self._interaction_depth

    @property
    def n_estimators(self) -> int:
        """Nombre d'arbres demandé."""
        return self._n_estimators

    @property
    def backend(self) -> str:
        """Moteur d'entraînement sélectionné (``"sklearn"`` ou ``"lightgbm"``)."""
        return self._engine

    @property
    def geo_granularity(self) -> str:
        """Granularité géographique vue par les arbres."""
        return self._geo_granularity

    @property
    def best_iteration(self) -> int:
        """Nombre d'arbres retenus par le modèle ajusté."""
        return int(self._require_fitted()["best_iteration"])

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres du boosting."""
        constraints = self._monotone_constraints
        return {
            "n_estimators": self._n_estimators,
            "learning_rate": self._learning_rate,
            "interaction_depth": self._interaction_depth,
            "min_child_samples": self._min_child_samples,
            "subsample": self._subsample,
            "colsample_bytree": self._colsample_bytree,
            "min_sum_hessian_in_leaf": self._min_sum_hessian_in_leaf,
            "reg_lambda": self._reg_lambda,
            "validation_fraction": self._validation_fraction,
            "n_iter_no_change": self._n_iter_no_change,
            "monotone_constraints": dict(constraints) if isinstance(constraints, Mapping) and constraints else None,
            "geo_granularity": self._geo_granularity,
            "min_category_exposure": self._min_category_exposure,
            "cat_smooth": self._cat_smooth,
            "cat_l2": self._cat_l2,
            "max_cat_to_onehot": self._max_cat_to_onehot,
            "random_state": self._random_state,
            "n_jobs": self._n_jobs,
            "backend": self._engine,
        }

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("GBMFrequencyModel must be fitted first")
        return self._backend

    # ------------------------------------------------------------------------------------------
    # Schéma des variables et matrice des arbres
    # ------------------------------------------------------------------------------------------

    def _model_columns(self, dataset: PolicyDataset) -> tuple[str, ...]:
        """Colonnes vues par les arbres : géographie dérivée à la place du code postal, exercice en dernier."""
        columns: list[str] = []
        for f in self._features:
            if f == YEAR_COLUMN:
                continue
            columns.extend(_GEO_COLUMNS[self._geo_granularity] if f == _GEO_SOURCE else (f,))
        years = np.unique(dataset.column_array(YEAR_COLUMN))
        if (self._include_risk_year or YEAR_COLUMN in self._features) and years.size > 1:
            columns.append(YEAR_COLUMN)
        return tuple(dict.fromkeys(columns))

    def _learn_schema(self, dataset: PolicyDataset, counts: np.ndarray, volumes: np.ndarray) -> dict[str, Any]:
        """Fige l'encodage de chaque colonne sur les polices d'ajustement (exposition seule, sauf encodage hors pli)."""
        engine = self._engine
        columns = self._model_columns(dataset)
        exposures = np.asarray(self._exposure(dataset), dtype=np.float64)
        constraints = self._monotone_constraints if isinstance(self._monotone_constraints, Mapping) else {}
        categorical: dict[str, Mapping[str, Any]] = {}
        medians: dict[str, float] = {}
        slices: list[tuple[int, int]] = []
        matrix_names: list[str] = []
        monotone: list[int] = []
        native: list[int] = []
        for col in columns:
            start = len(matrix_names)
            if _is_categorical(col):
                labels_u, inverse = _unique_labels(dataset, col)
                expo_u = np.bincount(inverse, weights=exposures, minlength=len(labels_u))
                expo_map: dict[str, float] = {}
                for lvl, e in zip(labels_u, expo_u.tolist()):
                    expo_map[lvl] = expo_map.get(lvl, 0.0) + e
                lv_list = sorted(expo_map)
                kept = [lvl for lvl in lv_list if expo_map[lvl] >= self._min_category_exposure] or list(lv_list)
                levels = tuple(sorted(kept)) + ((_RARE_LEVEL,) if len(kept) < len(lv_list) else ())
                unseen = levels.index(_RARE_LEVEL) if _RARE_LEVEL in levels else -1
                # Forte cardinalité : encodage hors pli quel que soit le moteur, car la recherche de la
                # meilleure partition des modalités (Fisher) suit le bruit de Poisson (Slides 40-42).
                if len(levels) > _MAX_ONEHOT_LEVELS:
                    mode = "target"
                elif engine == "lightgbm":
                    mode = "native"
                else:
                    mode = "onehot"
                spec: dict[str, Any] = {"levels": levels, "mode": mode, "unseen": unseen, "te_values": (), "te_default": 0.0}
                if mode == "target":
                    codes = self._category_codes(dataset, col, spec)
                    values, c0 = _credibility_table(codes, np.asarray(counts, dtype=np.float64), np.asarray(volumes, dtype=np.float64), len(levels), float(self._cat_smooth))
                    spec["te_values"], spec["te_default"] = tuple(float(v) for v in values.tolist()), c0
                categorical[col] = MappingProxyType(spec)
                if mode == "onehot":
                    matrix_names.extend(f"{col}={lvl}" for lvl in levels)
                else:
                    if mode == "native":
                        native.append(start)
                    matrix_names.append(col)
                monotone.extend([0] * (len(matrix_names) - start))
            else:
                if col != YEAR_COLUMN:
                    arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                    medians[col] = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
                matrix_names.append(col)
                monotone.append(int(constraints.get(col, 0)))
            slices.append((start, len(matrix_names)))
        return {
            "columns": columns,
            "slices": tuple(slices),
            "matrix_names": tuple(matrix_names),
            "categorical": MappingProxyType(categorical),
            "medians": MappingProxyType(medians),
            "monotone": tuple(monotone),
            "native_categorical": tuple(native),
            "schema_engine": engine,
        }

    @staticmethod
    def _category_codes(dataset: PolicyDataset, column: str, spec: Mapping[str, Any]) -> np.ndarray:
        """Numéro de modalité de chaque police (modalité rare ou inconnue selon le schéma, -1 sinon)."""
        labels_u, inverse = _unique_labels(dataset, column)
        lut = {lvl: k for k, lvl in enumerate(spec["levels"])}
        codes_u = np.array([lut.get(lvl, spec["unseen"]) for lvl in labels_u], dtype=np.int64)
        return codes_u[inverse]

    @staticmethod
    def _numeric_fill(schema: Mapping[str, Any], column: str) -> float:
        """Valeur remplaçant une valeur manquante : NaN natif ou sentinelle si structurelle, médiane sinon."""
        if column in _STRUCTURAL_MISSING:
            return math.nan if schema["schema_engine"] == "lightgbm" else _MISSING_SENTINEL
        return float(schema["medians"].get(column, 0.0))

    def _encode(self, dataset: PolicyDataset, schema: Mapping[str, Any], *, fitting: bool) -> np.ndarray:
        """Construit la matrice des arbres selon le schéma appris."""
        out = np.empty((dataset.size(), len(schema["matrix_names"])), dtype=np.float32)
        for col, (a, b) in zip(schema["columns"], schema["slices"]):
            if col == YEAR_COLUMN:
                out[:, a] = self._effective_risk_years(dataset, fitting=fitting)
            elif col in schema["categorical"]:
                spec = schema["categorical"][col]
                out[:, a:b] = _categorical_block(self._category_codes(dataset, col, spec), spec)
            else:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                out[:, a] = np.where(np.isfinite(arr), arr, self._numeric_fill(schema, col))
        return out

    def _value_block(self, schema: Mapping[str, Any], column: str, value: Any) -> np.ndarray:
        """Encodage d'une valeur unique d'une colonne (pour les dépendances partielles)."""
        if column in schema["categorical"]:
            spec = schema["categorical"][column]
            lut = {lvl: k for k, lvl in enumerate(spec["levels"])}
            code = np.array([lut.get(_label_of(value), spec["unseen"])], dtype=np.int64)
            return _categorical_block(code, spec)[0]
        v = float(value)
        if column != YEAR_COLUMN and not math.isfinite(v):
            v = self._numeric_fill(schema, column)
        return np.array([v], dtype=np.float32)

    def _oof_target_encode(self, x: np.ndarray, dataset: PolicyDataset, schema: Mapping[str, Any], y: np.ndarray,
                           volumes: np.ndarray, rows: np.ndarray, rng: np.random.Generator) -> None:
        """Remplace, sur les polices d'ajustement, l'encodage des catégorielles à forte cardinalité par sa version hors pli."""
        targets = [(col, ab) for col, ab in zip(schema["columns"], schema["slices"])
                   if col in schema["categorical"] and schema["categorical"][col]["mode"] == "target"]
        if not targets:
            return
        fold_of = rng.permutation(rows.size) % _TARGET_ENCODING_FOLDS
        yr, vr = y[rows], volumes[rows]
        for col, (a, _) in targets:
            spec = schema["categorical"][col]
            codes = self._category_codes(dataset, col, spec)[rows]
            for k in range(_TARGET_ENCODING_FOLDS):
                out_k, in_k = fold_of != k, fold_of == k
                values, c0 = _credibility_table(codes[out_k], yr[out_k], vr[out_k], len(spec["levels"]), float(self._cat_smooth))
                table = np.append(values, c0)
                ck = codes[in_k]
                x[rows[in_k], a] = table[np.where(ck >= 0, ck, table.size - 1)]

    # ------------------------------------------------------------------------------------------
    # Ajustement
    # ------------------------------------------------------------------------------------------

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le boosting ; avec une part tenue à l'écart, le nombre d'arbres y est choisi."""
        return self._fit_trajectory(prepared_dataset, None)[0]

    def fit_tree_checkpoints(self, dataset: PolicyDataset, tree_counts: Sequence[int]) -> dict[int, Self]:
        """Fait pousser la trajectoire une seule fois jusqu'à ``max(tree_counts)`` et la fige à chaque point.

        Chaque modèle renvoyé est équivalent à ``fit()`` avec ``n_estimators`` égal à son nombre d'arbres
        (même tirages aléatoires, même équilibre global sur ``dataset``) : la trajectoire de la
        validation croisée (Slide 95) se calcule en un seul apprentissage par pli.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            tree_counts: Nombres d'arbres demandés (>= 1).

        Returns:
            Dictionnaire ``{nombre d'arbres: modèle ajusté}``.

        Raises:
            ValueError: Si une part est tenue à l'écart ou si ``tree_counts`` est invalide.
        """
        if self._validation_fraction is not None:
            raise ValueError("fit_tree_checkpoints requires validation_fraction=None")
        if not isinstance(tree_counts, Sequence) or isinstance(tree_counts, (str, bytes)) or not tree_counts:
            raise ValueError("tree_counts must be a non-empty sequence of integers >= 1")
        if not all(_is_int(t, 1) for t in tree_counts):
            raise ValueError("all entries in tree_counts must be integers >= 1")
        requested = tuple(sorted(set(int(t) for t in tree_counts)))
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        fitted = working_self._fit_trajectory(subset, requested)
        return {t: self._check_fitted_instance(m, dataset, n_before) for t, m in zip(requested, fitted)}

    def _fit_trajectory(self, prepared_dataset: PolicyDataset, checkpoints: Optional[tuple[int, ...]]) -> list[Self]:
        """Fait pousser les arbres et renvoie le modèle retenu (ou un modèle par point de la trajectoire)."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit GBMFrequencyModel")
        volumes = self._volume(prepared_dataset)
        rng = np.random.default_rng(self._random_state)
        if self._validation_fraction is None:
            held = np.zeros(y.size, dtype=bool)
        else:
            held = _stratified_holdout(y, self._validation_fraction, rng)
        fit_rows = np.flatnonzero(~held)
        # Le schéma ne lit que les polices qui font pousser les arbres.
        fit_ds = prepared_dataset if fit_rows.size == y.size else prepared_dataset.subset_by_indices(fit_rows)
        schema = self._learn_schema(fit_ds, y[fit_rows], volumes[fit_rows])
        x = self._encode(prepared_dataset, schema, fitting=True)
        self._oof_target_encode(x, prepared_dataset, schema, y, volumes, fit_rows, rng)
        initial = math.log(float(y[fit_rows].sum()) / float(volumes[fit_rows].sum()))
        n_rounds = max(checkpoints) if checkpoints else int(self._n_estimators)
        train = self._train_lightgbm if self._engine == "lightgbm" else self._train_sklearn
        core, points = train(schema, x, y, volumes, held, initial, rng, n_rounds, checkpoints)
        trajectory_id = uuid.uuid4().hex
        digest = ids_digest(prepared_dataset)
        out: list[Self] = []
        for best, balance, train_dev in points:
            path = {k: v[: (best if checkpoints else v.size)].copy() for k, v in core["path"].items()}
            for arr in path.values():
                arr.flags.writeable = False
            dev_valid = path["validation"]
            backend = {
                **schema,
                "engine": self._engine,
                "initial_score": initial,
                "trees": tuple(core["trees"][:best]),
                "steps": tuple(core["steps"][:best]),
                "tree_columns": tuple(core["tree_columns"][:best]),
                "lgb_booster": core["booster"],
                "best_iteration": int(best),
                "n_iterations_run": int(best if checkpoints else core["n_run"]),
                "validation_mean_deviance": float(dev_valid[best - 1]) if dev_valid.size >= best else math.nan,
                "deviance_path": MappingProxyType(path),
                "balance_factor": balance,
                "train_mean_deviance": train_dev,
                "n_obs": int(y.size),
                "ids_digest": digest,
                "trajectory_id": trajectory_id,
            }
            learned: dict[str, Any] = {"_backend": MappingProxyType(backend)}
            if checkpoints:
                learned["_n_estimators"] = int(best)
            out.append(self._fitted_copy(prepared_dataset, **learned))
        return out

    @staticmethod
    def _balance(y: np.ndarray, volumes: np.ndarray, score: np.ndarray) -> tuple[float, float]:
        """Facteur d'équilibre global (somme des prédictions = somme des sinistres) et déviance moyenne."""
        mu_raw = volumes * np.exp(np.clip(score, -30.0, 30.0))
        balance = float(y.sum() / mu_raw.sum())
        return balance, mean_poisson_deviance(y, balance * mu_raw)

    def _lgb_params(self, schema: Mapping[str, Any], seed: int) -> dict[str, Any]:
        """Paramètres LightGBM ; hessienne et pénalité exprimées en sinistres attendus."""
        hessian_scale = math.exp(_LGB_MAX_DELTA_STEP)
        params: dict[str, Any] = {
            "objective": "poisson",
            "metric": "poisson",
            "poisson_max_delta_step": _LGB_MAX_DELTA_STEP,
            "learning_rate": float(self._learning_rate),
            "num_leaves": int(self._interaction_depth + 1),
            "max_depth": -1,
            "min_data_in_leaf": int(self._min_child_samples),
            "min_sum_hessian_in_leaf": float(self._min_sum_hessian_in_leaf) * hessian_scale,
            "lambda_l2": float(self._reg_lambda) * hessian_scale,
            "bagging_fraction": float(self._subsample),
            "bagging_freq": 1 if self._subsample < 1.0 else 0,
            "feature_fraction": float(self._colsample_bytree),
            "cat_smooth": float(self._cat_smooth),
            "cat_l2": float(self._cat_l2),
            "max_cat_to_onehot": int(self._max_cat_to_onehot),
            "use_missing": True,
            "zero_as_missing": False,
            "feature_pre_filter": False,
            "seed": int(seed),
            "num_threads": int(self._n_jobs) if self._n_jobs > 0 else 0,
            "deterministic": True,
            "force_col_wise": True,
            "verbose": -1,
        }
        if any(schema["monotone"]):
            params["monotone_constraints"] = list(schema["monotone"])
        return params

    def _train_lightgbm(self, schema: Mapping[str, Any], x: np.ndarray, y: np.ndarray, volumes: np.ndarray, held: np.ndarray,
                        initial: float, rng: np.random.Generator, n_rounds: int,
                        checkpoints: Optional[tuple[int, ...]]) -> tuple[dict[str, Any], list[tuple[int, float, float]]]:
        """Fait pousser les arbres avec ``lightgbm`` ; renvoie la trajectoire et les points retenus."""
        import lightgbm as lgb

        fit = ~held
        xf, yf, vf = x[fit], y[fit], volumes[fit]
        cat_idx = list(schema["native_categorical"])
        params = self._lgb_params(schema, int(rng.integers(0, 2**31 - 1)))
        dtrain = lgb.Dataset(xf, label=yf, init_score=np.log(vf) + initial, feature_name=list(schema["matrix_names"]),
                             categorical_feature=cat_idx, free_raw_data=False)
        scorer_f = _PoissonDevianceScorer(yf)
        const_f = (scorer_f.y_log_y - scorer_f.sum_y) / max(scorer_f.n, 1)
        valid_sets, valid_names = [dtrain], ["fit"]
        has_valid = bool(held.any())
        const_v = 0.0
        if has_valid:
            scorer_v = _PoissonDevianceScorer(y[held])
            const_v = (scorer_v.y_log_y - scorer_v.sum_y) / max(scorer_v.n, 1)
            valid_sets.append(lgb.Dataset(x[held], label=y[held], init_score=np.log(volumes[held]) + initial,
                                          categorical_feature=cat_idx, reference=dtrain, free_raw_data=False))
            valid_names.append("valid")
        evals: dict[str, dict[str, list[float]]] = {}
        callbacks: list[Any] = [lgb.record_evaluation(evals)]
        if has_valid and self._n_iter_no_change is not None:
            # Arrêt sur la seule part tenue à l'écart (la part d'apprentissage est ignorée par le rappel).
            callbacks.append(lgb.early_stopping(int(self._n_iter_no_change), first_metric_only=True, verbose=False))
        booster = lgb.train(params, dtrain, num_boost_round=int(n_rounds), valid_sets=valid_sets, valid_names=valid_names, callbacks=callbacks)
        dev_fit = 2.0 * (np.asarray(evals["fit"]["poisson"], dtype=np.float64) + const_f)
        n_run = int(dev_fit.size)
        dev_valid = 2.0 * (np.asarray(evals["valid"]["poisson"], dtype=np.float64) + const_v) if has_valid else np.full(n_run, np.nan)
        core = {"booster": booster, "trees": (), "steps": (), "tree_columns": (), "n_run": n_run, "path": {"fit": dev_fit, "validation": dev_valid}}
        if checkpoints:
            points, score, done = [], np.full(y.size, initial, dtype=np.float64), 0
            for t in checkpoints:
                score += np.asarray(booster.predict(x, raw_score=True, start_iteration=done, num_iteration=t - done), dtype=np.float64)
                done = t
                points.append((t, *self._balance(y, volumes, score)))
            return core, points
        best = int(np.argmin(dev_valid)) + 1 if has_valid else n_run
        score = initial + np.asarray(booster.predict(x, raw_score=True, num_iteration=best), dtype=np.float64)
        return core, [(best, *self._balance(y, volumes, score))]

    def _train_sklearn(self, schema: Mapping[str, Any], x: np.ndarray, y: np.ndarray, volumes: np.ndarray, held: np.ndarray,
                       initial: float, rng: np.random.Generator, n_rounds: int,
                       checkpoints: Optional[tuple[int, ...]]) -> tuple[dict[str, Any], list[tuple[int, float, float]]]:
        """Fait pousser des arbres CART au critère de Newton, feuilles estimées par a posteriori Poisson-Gamma."""
        fit = ~held
        xf, yf, vf = x[fit], y[fit], volumes[fit]
        xv, yv, vv = x[held], y[held], volumes[held]
        has_valid = yv.size > 0
        score_f, score_v = np.full(yf.size, initial), np.full(yv.size, initial)
        mu_f = vf * np.exp(np.clip(score_f, -30.0, 30.0))
        scorer_f = _PoissonDevianceScorer(yf)
        scorer_v = _PoissonDevianceScorer(yv) if has_valid else None
        buf_v = np.empty_like(vv, dtype=np.float64)
        slices = schema["slices"]
        n_src = len(slices)
        k_src = max(1, int(round(self._colsample_bytree * n_src)))
        monotone_all = np.asarray(schema["monotone"], dtype=np.int64)
        n_bag = max(1, int(round(self._subsample * yf.size)))
        targets = frozenset(checkpoints or ())
        trees: list[DecisionTreeRegressor] = []
        steps: list[np.ndarray] = []
        tree_columns: list[np.ndarray] = []
        dev_fit: list[float] = []
        dev_valid: list[float] = []
        points: list[tuple[int, float, float]] = []
        best, best_dev = 0, (scorer_v.from_log_rate(score_v, vv, buf=buf_v) if scorer_v is not None else math.inf)
        for m in range(n_rounds):
            bag = rng.choice(yf.size, size=n_bag, replace=False) if n_bag < yf.size else np.arange(yf.size)
            src = np.sort(rng.choice(n_src, size=k_src, replace=False)) if k_src < n_src else np.arange(n_src)
            cols = np.concatenate([np.arange(*slices[s]) for s in src])
            cols.flags.writeable = False
            mono = monotone_all[cols]
            mu_bag = mu_f[bag]
            x_bag = np.ascontiguousarray(xf[np.ix_(bag, cols)])
            weight = float(mu_bag.sum())
            tree = DecisionTreeRegressor(
                max_leaf_nodes=self._interaction_depth + 1,
                min_samples_leaf=self._min_child_samples,
                min_weight_fraction_leaf=min(0.5, float(self._min_sum_hessian_in_leaf) / max(weight, 1e-12)),
                monotonic_cst=mono.tolist() if bool(np.any(mono != 0)) else None,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            # Critère de Newton : moindres carrés pondérés par la hessienne sur la réponse de travail.
            tree.fit(x_bag, (yf[bag] - mu_bag) / mu_bag, sample_weight=mu_bag)
            step = self._learning_rate * _leaf_steps(tree.tree_, tree.apply(x_bag, check_input=False), yf[bag], mu_bag,
                                                     float(self._reg_lambda), mono if bool(np.any(mono != 0)) else None)
            step.flags.writeable = False
            score_f += step[tree.apply(np.ascontiguousarray(xf[:, cols]), check_input=False)]
            mu_f = vf * np.exp(np.clip(score_f, -30.0, 30.0))
            trees.append(tree)
            steps.append(step)
            tree_columns.append(cols)
            dev_fit.append(scorer_f.from_mu(mu_f))
            if scorer_v is not None:
                score_v += step[tree.apply(np.ascontiguousarray(xv[:, cols]), check_input=False)]
                dev_valid.append(scorer_v.from_log_rate(score_v, vv, buf=buf_v))
                if dev_valid[-1] < best_dev:
                    best, best_dev = m + 1, dev_valid[-1]
                elif self._n_iter_no_change is not None and m + 1 - best >= self._n_iter_no_change:
                    break
            else:
                dev_valid.append(math.nan)
            if m + 1 in targets:
                points.append((m + 1, *self._balance(yf, vf, score_f)))
        n_run = len(trees)
        core = {"booster": None, "trees": tuple(trees), "steps": tuple(steps), "tree_columns": tuple(tree_columns), "n_run": n_run,
                "path": {"fit": np.array(dev_fit), "validation": np.array(dev_valid)}}
        if checkpoints:
            return core, points
        if not has_valid:
            return core, [(n_run, *self._balance(yf, vf, score_f))]
        best = max(best, 1)
        score = _boosted_score(initial, trees[:best], steps[:best], tree_columns[:best], x)
        return core, [(best, *self._balance(y, volumes, score))]

    # ------------------------------------------------------------------------------------------
    # Prédiction
    # ------------------------------------------------------------------------------------------

    @staticmethod
    def _raw_score(be: Mapping[str, Any], x: np.ndarray, start: int = 0, stop: Optional[int] = None, *, with_initial: bool = True) -> np.ndarray:
        """Score brut (avant équilibrage) des arbres ``start`` à ``stop`` du modèle ajusté."""
        stop = int(be["best_iteration"]) if stop is None else int(stop)
        initial = float(be["initial_score"]) if with_initial else 0.0
        booster = be.get("lgb_booster")
        if booster is not None:
            if stop <= start:
                return np.full(x.shape[0], initial, dtype=np.float64)
            return initial + np.asarray(booster.predict(x, raw_score=True, start_iteration=start, num_iteration=stop - start), dtype=np.float64)
        return _boosted_score(initial, be["trees"][start:stop], be["steps"][start:stop], be["tree_columns"][start:stop], x)

    def _link_score(self, x: np.ndarray) -> np.ndarray:
        """Logarithme de la fréquence annuelle prédite, équilibre global compris."""
        be = self._require_fitted()
        if x.shape[0] <= _PRED_BATCH_ROWS:
            raw = self._raw_score(be, x)
        else:
            raw = np.concatenate([self._raw_score(be, x[i:i + _PRED_BATCH_ROWS]) for i in range(0, x.shape[0], _PRED_BATCH_ROWS)])
        return math.log(be["balance_factor"]) + np.clip(raw, -30.0, 30.0)

    def _unit_frequency(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la fréquence annuelle prédite, équilibre global compris."""
        return np.exp(self._link_score(x))

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        be = self._require_fitted()
        x = self._encode(dataset, be, fitting=False)
        eta = self._raw_score(be, x) + self._total_log_offset(dataset)
        return be["balance_factor"] * np.exp(np.clip(eta, -30.0, 30.0))

    @staticmethod
    def predict_checkpoints(models: Mapping[int, GBMFrequencyModel], dataset: PolicyDataset) -> dict[int, np.ndarray]:
        """Prédit le nombre attendu de sinistres pour chaque point d'une même trajectoire en un seul passage.

        Args:
            models: Modèles renvoyés par un même appel à ``fit_tree_checkpoints``.
            dataset: Polices à prédire.

        Returns:
            Dictionnaire ``{nombre d'arbres: prédictions}``, identiques à ``models[t].predict(dataset)``.

        Raises:
            ValueError: Si les modèles ne proviennent pas d'une même trajectoire.
        """
        if not models:
            return {}
        ordered = sorted(models.items())
        bes = [m._require_fitted() for _, m in ordered]
        if len({be["trajectory_id"] for be in bes}) != 1:
            raise ValueError("predict_checkpoints requires models from a single fit_tree_checkpoints call")
        largest = ordered[-1][1]
        be_max = bes[-1]
        x = largest._encode(dataset, be_max, fitting=False)
        offset = np.asarray(largest._total_log_offset(dataset), dtype=np.float64)
        score = np.full(x.shape[0], float(be_max["initial_score"]), dtype=np.float64)
        done, out = 0, {}
        for (t, _), be in zip(ordered, bes):
            score += largest._raw_score(be_max, x, done, be["best_iteration"], with_initial=False)
            done = int(be["best_iteration"])
            out[t] = be["balance_factor"] * np.exp(np.clip(score + offset, -30.0, 30.0))
        return out

    # ------------------------------------------------------------------------------------------
    # Diagnostics et interprétation
    # ------------------------------------------------------------------------------------------

    def deviance_path(self) -> pd.DataFrame:
        """Renvoie la déviance moyenne après chaque arbre, sur la part ajustée et sur la part tenue à l'écart.

        Returns:
            Tableau n_trees, fit_mean_deviance, validation_mean_deviance (NaN sans part tenue à l'écart).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        path = self._require_fitted()["deviance_path"]
        return pd.DataFrame({"n_trees": np.arange(1, path["fit"].size + 1), "fit_mean_deviance": path["fit"], "validation_mean_deviance": path["validation"]})

    def relative_influence(self) -> pd.DataFrame:
        """Mesure l'influence relative de chaque variable : gain de déviance de ses coupures, sommé sur les arbres.

        Returns:
            Tableau feature, relative_influence (en %), trié par influence.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        be = self._require_fitted()
        n_matrix = len(be["matrix_names"])
        if be.get("lgb_booster") is not None:
            per_col = np.asarray(be["lgb_booster"].feature_importance(importance_type="gain", iteration=be["best_iteration"]), dtype=np.float64)
        else:
            per_col = np.zeros(n_matrix, dtype=np.float64)
            for tree, cols in zip(be["trees"], be["tree_columns"]):
                per_col[cols] += tree.tree_.compute_feature_importances(normalize=False)
        total = np.array([per_col[a:b].sum() for a, b in be["slices"]], dtype=np.float64)
        share = 100.0 * total / max(float(total.sum()), 1e-300)
        return pd.DataFrame({"feature": be["columns"], "relative_influence": share}).sort_values("relative_influence", ascending=False).reset_index(drop=True)

    def _column_slice(self, feature: str) -> tuple[int, int]:
        """Position de la colonne ``feature`` dans la matrice des arbres."""
        be = self._require_fitted()
        if feature not in be["columns"]:
            raise KeyError(f"unknown feature {feature!r}; available: {list(be['columns'])}")
        return be["slices"][be["columns"].index(feature)]

    def _sample_matrix(self, dataset: PolicyDataset, max_rows: int, random_state: int) -> np.ndarray:
        """Matrice des arbres sur au plus ``max_rows`` polices tirées sans remise."""
        if dataset.size() > max_rows:
            idx = np.sort(np.random.default_rng(random_state).choice(dataset.size(), size=max_rows, replace=False))
            dataset = dataset.subset_by_indices(idx)
        return self._encode(dataset, self._require_fitted(), fitting=False)

    def _default_grid(self, dataset: PolicyDataset, feature: str) -> list[Any]:
        """Valeurs évaluées par défaut : modalités du schéma ou valeurs observées."""
        be = self._require_fitted()
        if feature in be["categorical"]:
            return list(be["categorical"][feature]["levels"])
        if feature == YEAR_COLUMN:
            values = np.unique(self._effective_risk_years(dataset, fitting=False))
        else:
            arr = np.asarray(dataset.column_array(feature), dtype=np.float64)
            values = np.unique(arr[np.isfinite(arr)])
        return values.tolist()

    def partial_dependence(self, dataset: PolicyDataset, feature: str, grid: Optional[Sequence[Any]] = None, *, max_rows: int = 20000, random_state: int = 0) -> pd.DataFrame:
        """Calcule la dépendance partielle de la fréquence annuelle à une variable.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée (``feature_names``, géographie dérivée comprise).
            grid: Valeurs (ou modalités) à évaluer ; modalités du schéma ou valeurs observées par défaut.
            max_rows: Nombre maximal de polices tirées pour la moyenne.
            random_state: Graine du tirage des polices.

        Returns:
            Tableau value, annual_frequency.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si la variable n'est pas utilisée par le modèle.
        """
        be = self._require_fitted()
        a, b = self._column_slice(feature)
        x = self._sample_matrix(dataset, max_rows, random_state)
        if grid is None:
            grid = self._default_grid(dataset, feature)
        rows = []
        xg = x.copy()
        for value in grid:
            xg[:, a:b] = self._value_block(be, feature, value)
            rows.append({"value": value, "annual_frequency": float(self._unit_frequency(xg).mean())})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------------------------------
    # Invariant de représentation
    # ------------------------------------------------------------------------------------------

    def _constraints_ok(self) -> bool:
        """Vérifie les contraintes de monotonie : variables numériques du modèle, sens dans {-1, 0, 1}."""
        constraints = getattr(self, "_monotone_constraints", None)
        if constraints is None:
            return True
        if not isinstance(constraints, Mapping):
            return False
        return all(
            isinstance(k, str) and k in self._features and not _is_categorical(k)
            and isinstance(v, int) and not isinstance(v, bool) and v in (-1, 0, 1)
            for k, v in constraints.items()
        )

    def _rep_ok(self) -> bool:
        """Vérifie les hyperparamètres du boosting puis ceux de la classe parente."""
        vf = getattr(self, "_validation_fraction", None)
        n_jobs = getattr(self, "_n_jobs", 1)
        if not (
            _is_int(getattr(self, "_n_estimators", 1), 1)
            and _is_real(getattr(self, "_learning_rate", 0.1), 0.0, 1.0, low_open=True)
            and _is_int(getattr(self, "_interaction_depth", 1), 1)
            and _is_int(getattr(self, "_min_child_samples", 1), 1)
            and _is_real(getattr(self, "_subsample", 0.5), 0.0, 1.0, low_open=True)
            and _is_real(getattr(self, "_colsample_bytree", 1.0), 0.0, 1.0, low_open=True)
            and _is_real(getattr(self, "_min_sum_hessian_in_leaf", 0.0), 0.0)
            and _is_real(getattr(self, "_reg_lambda", 0.0), 0.0)
            and (vf is None or _is_real(vf, 0.0, 1.0, low_open=True, high_open=True))
            and (getattr(self, "_n_iter_no_change", None) is None or (_is_int(self._n_iter_no_change, 1) and vf is not None))
            and self._constraints_ok()
            and getattr(self, "_geo_granularity", "province_region") in _GEO_COLUMNS
            and _is_real(getattr(self, "_min_category_exposure", 0.0), 0.0)
            and _is_real(getattr(self, "_cat_smooth", 0.0), 0.0)
            and _is_real(getattr(self, "_cat_l2", 0.0), 0.0)
            and _is_int(getattr(self, "_max_cat_to_onehot", 1), 1)
            and (getattr(self, "_random_state", None) is None or _is_int(self._random_state, 0))
            and (n_jobs == -1 or _is_int(n_jobs, 1))
            and getattr(self, "_engine", "sklearn") in _BACKENDS
        ):
            return False
        if not super()._rep_ok():
            return False
        backend = getattr(self, "_backend", None)
        if not self._is_fitted:
            return backend is None
        if not (isinstance(backend, Mapping) and backend.get("balance_factor", 0.0) > 0.0 and _is_int(backend.get("best_iteration", 0), 1)):
            return False
        if backend.get("lgb_booster") is not None:
            return True
        best = backend["best_iteration"]
        return len(backend.get("trees", ())) == len(backend.get("steps", ())) == len(backend.get("tree_columns", ())) == best
