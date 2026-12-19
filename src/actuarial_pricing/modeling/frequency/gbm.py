"""Modèle de gradient boosting de Poisson à lien logarithmique pour la fréquence des sinistres."""

from __future__ import annotations

import math
import os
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
    mean_poisson_deviance,
)
from actuarial_pricing.modeling.frequency._tree_features import level_label as _label_of
from actuarial_pricing.modeling.frequency.glm import _province, _region

__all__ = ["GBMFrequencyModel"]

_BACKENDS: Final[tuple[str, ...]] = ("sklearn", "lightgbm")
_GEO_SOURCE: Final[str] = "geo_postcode_2digits"
_GEO_REGION: Final[str] = "geo_region"
_GEO_PROVINCE: Final[str] = "geo_province"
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
# Variables dont l'absence est structurelle (non applicable) plutôt qu'une donnée manquante.
_STRUCTURAL_MISSING: Final[frozenset[str]] = frozenset({"driv_y_age"})
_MISSING_SENTINEL: Final[float] = 999.0
# Au-delà de ce seuil de cardinalité, les deux moteurs basculent vers l'encodage de crédibilité hors pli.
_MAX_ONEHOT_LEVELS: Final[int] = 12
_TARGET_ENCODING_FOLDS: Final[int] = 5
# En Poisson, LightGBM multiplie la hessienne par exp(poisson_max_delta_step) ; on la ramène en sinistres attendus.
_LGB_MAX_DELTA_STEP: Final[float] = 0.7
# Borne de sécurité appliquée à la correction logarithmique d'une feuille avant le taux d'apprentissage.
_LEAF_STEP_CLIP: Final[float] = 3.0
_PRED_CHUNK_SIZE: Final[int] = 8192
_PRED_BATCH_ROWS: Final[int] = 200_000

GeoGranularity = Literal["province_region", "region", "all", "raw"]

def _is_int(x: object, minimum: int = 0) -> bool:
    """Indique si `x` est un entier supérieur ou égal à `minimum` (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum

def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False, high_open: bool = False) -> bool:
    """Indique si `x` est un réel fini compris dans les bornes spécifiées."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and (x < high if high_open else x <= high)

def _freeze_constraints(constraints: object) -> object:
    """Retourne une copie immuable et triée des contraintes de monotonie, ou `None`."""
    if constraints is None:
        return None
    if isinstance(constraints, Mapping):
        return MappingProxyType(dict(sorted(constraints.items(), key=lambda kv: str(kv[0]))))
    return constraints

def _stratified_holdout(y: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Construit un masque de validation stratifié selon la présence de sinistres."""
    held = np.zeros(y.size, dtype=bool)
    for group in (np.flatnonzero(y > 0.0), np.flatnonzero(y <= 0.0)):
        if group.size >= 2:
            k = min(max(1, int(round(fraction * group.size))), group.size - 1)
            held[rng.choice(group, size=k, replace=False)] = True
    return held

def _unique_labels(dataset: PolicyDataset, column: str) -> tuple[list[str], np.ndarray]:
    """Extrait les libellés uniques d'une colonne et l'indice correspondant par police."""
    source = _GEO_SOURCE if column in _DERIVED_CATEGORICAL else column
    arr = dataset.column_array(source)
    if column not in _DERIVED_CATEGORICAL and arr.dtype.kind == "U":
        inverse, uniq = pd.factorize(arr, sort=False)
        return [str(v) for v in uniq.tolist()], np.asarray(inverse, dtype=np.int64)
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
    # Assure la cohérence des libellés avec category_labels.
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
    """Indique si la colonne est traitée comme variable catégorielle."""
    return column in CATEGORICAL_FEATURES or column in _DERIVED_CATEGORICAL

def _credibility_table(codes: np.ndarray, y: np.ndarray, w: np.ndarray, n_levels: int, prior: float) -> tuple[np.ndarray, float]:
    """Calcule la fréquence de crédibilité Poisson-Gamma par modalité et celle du portefeuille."""
    c0 = float((y.sum() + 1e-9) / max(float(w.sum()), 1e-12))
    idx = np.where(codes >= 0, codes, n_levels)
    claims = np.bincount(idx, weights=y, minlength=n_levels + 1)[:n_levels]
    volume = np.bincount(idx, weights=w, minlength=n_levels + 1)[:n_levels]
    denom = prior / c0 + volume
    safe = np.where(denom > 0.0, denom, 1.0)
    return np.where(denom > 0.0, (prior + claims) / safe, c0), c0

def _categorical_block(codes: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    """Encode les codes de modalités selon le mode défini dans le schéma."""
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
    """Agrège les sinistres observés et attendus à chaque nœud, des feuilles vers la racine."""
    n_nodes = tree_.node_count
    claims = np.bincount(leaf, weights=y, minlength=n_nodes)
    expected = np.bincount(leaf, weights=mu, minlength=n_nodes)
    left, right = tree_.children_left, tree_.children_right
    # Les enfants ont toujours un indice strictement supérieur à celui de leur parent.
    for node in range(n_nodes - 1, -1, -1):
        if left[node] != -1:
            claims[node] = claims[left[node]] + claims[right[node]]
            expected[node] = expected[left[node]] + expected[right[node]]
    return claims, expected

def _subtree_leaves(tree_: Any) -> dict[int, tuple[int, ...]]:
    """Associe chaque nœud interne à la liste des indices de feuilles de son sous-arbre."""
    left, right = tree_.children_left, tree_.children_right
    leaves_of: dict[int, tuple[int, ...]] = {}
    for node in range(tree_.node_count - 1, -1, -1):
        if left[node] == -1:
            leaves_of[node] = (node,)
        else:
            leaves_of[node] = leaves_of[left[node]] + leaves_of[right[node]]
    return leaves_of

def _leaf_steps(tree_: Any, leaf: np.ndarray, y: np.ndarray, mu: np.ndarray, prior: float, monotone: Optional[np.ndarray]) -> np.ndarray:
    """Calcule les corrections logarithmiques des feuilles par pooling pondéré respectant la monotonie."""
    claims, expected = _node_statistics(tree_, leaf, y, mu)
    prior = max(prior, 1e-8)
    raw = np.clip(np.log((prior + claims) / (prior + expected)), -_LEAF_STEP_CLIP, _LEAF_STEP_CLIP)
    if monotone is None or not bool(np.any(monotone != 0)):
        return raw
    left, right, feature = tree_.children_left, tree_.children_right, tree_.feature
    leaves_of = _subtree_leaves(tree_)
    # Collecte les contraintes d'ordre (feuilles gauches <= ou >= feuilles droites) aux coupures monotones.
    constraints: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    for node in range(tree_.node_count):
        if left[node] == -1:
            continue
        sign = int(monotone[feature[node]])
        if sign != 0:
            constraints.append((leaves_of[left[node]], leaves_of[right[node]], sign))
    if not constraints:
        return raw
    # Fusionne itérativement les groupes de feuilles qui violent le plus les contraintes d'ordre
    # en agrégeant leurs statistiques suffisantes (sinistres, attendus, poids a priori).
    leaf_ids = [node for node in range(tree_.node_count) if left[node] == -1]
    owner = {lid: lid for lid in leaf_ids}
    clusters: dict[int, list[int]] = {lid: [lid] for lid in leaf_ids}
    c_sum = {lid: float(claims[lid]) for lid in leaf_ids}
    e_sum = {lid: float(expected[lid]) for lid in leaf_ids}
    p_sum = {lid: prior for lid in leaf_ids}
    val = {lid: float(raw[lid]) for lid in leaf_ids}

    for _ in range(len(leaf_ids)):
        worst_gap = 1e-12
        worst_pair: Optional[tuple[int, int]] = None
        for l_leaves, r_leaves, sign in constraints:
            if sign > 0:
                cl_l = max({owner[i] for i in l_leaves}, key=lambda cid: val[cid])
                cl_r = min({owner[i] for i in r_leaves}, key=lambda cid: val[cid])
                gap = val[cl_l] - val[cl_r]
            else:
                cl_l = min({owner[i] for i in l_leaves}, key=lambda cid: val[cid])
                cl_r = max({owner[i] for i in r_leaves}, key=lambda cid: val[cid])
                gap = val[cl_r] - val[cl_l]
            if cl_l != cl_r and gap > worst_gap:
                worst_gap = gap
                worst_pair = (cl_l, cl_r)
        if worst_pair is None:
            break
        keep, drop = worst_pair
        clusters[keep].extend(clusters.pop(drop))
        c_sum[keep] += c_sum.pop(drop)
        e_sum[keep] += e_sum.pop(drop)
        p_sum[keep] += p_sum.pop(drop)
        val.pop(drop)
        val[keep] = float(np.clip(math.log((p_sum[keep] + c_sum[keep]) / (p_sum[keep] + e_sum[keep])), -_LEAF_STEP_CLIP, _LEAF_STEP_CLIP))
        for lid in clusters[keep]:
            owner[lid] = keep

    out = raw.copy()
    for lid in leaf_ids:
        out[lid] = val[owner[lid]]
    return out

def _boosted_score(
    initial: float,
    trees: Sequence[DecisionTreeRegressor],
    steps: Sequence[np.ndarray],
    columns: Sequence[np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    """Calcule le score logarithmique cumulé des arbres `sklearn` avant équilibrage."""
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
    """Modèle de gradient boosting de Poisson à lien logarithmique pour la fréquence.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        n_estimators: Nombre d'arbres, ou nombre maximal si `validation_fraction` est défini (>= 1).
        learning_rate: Taux d'apprentissage dans (0, 1].
        interaction_depth: Nombre de coupures par arbre (>= 1) ; 1 donne un modèle additif.
        min_child_samples: Nombre minimal de polices par feuille (>= 1).
        subsample: Part des polices tirée sans remise pour chaque arbre, dans (0, 1].
        colsample_bytree: Part des variables tirée pour chaque arbre, dans (0, 1].
        min_sum_hessian_in_leaf: Nombre minimal de sinistres attendus par feuille (>= 0).
        reg_lambda: Régularisation des feuilles en sinistres attendus (>= 0) : paramètre a priori
            Gamma sous `sklearn`, pénalité L2 sous `lightgbm`.
        validation_fraction: Part des polices réservée à la validation dans (0, 1), ou `None` pour
            entraîner sur toutes les polices avec `n_estimators` arbres.
        n_iter_no_change: Nombre d'arbres sans amélioration avant arrêt anticipé (`None` pour
            désactiver) ; exige `validation_fraction`.
        monotone_constraints: Sens imposé (-1, 0 ou +1) à l'effet de variables numériques, par
            exemple `{"cont_seniority": -1}`.
        geo_granularity: Granularité géographique exposée aux arbres : `"province_region"` (défaut),
            `"region"`, `"all"` (région, province et code postal) ou `"raw"` (code postal seul).
        min_category_exposure: Exposition minimale (en années-polices) pour conserver une modalité
            séparément (>= 0).
        cat_smooth: Lissage des catégorielles natives (`lightgbm`) et poids a priori en sinistres
            de l'encodage hors pli au-delà de 12 modalités (>= 0).
        cat_l2: Pénalité L2 des coupures catégorielles natives sous `lightgbm` (>= 0).
        max_cat_to_onehot: Nombre maximal de modalités pour le découpage une contre toutes sous
            `lightgbm` (>= 1 ; 4 par défaut afin que les variables de 5 à 12 modalités bénéficient
            des partitions optimales de Fisher régularisées par `cat_smooth` et `cat_l2`).
        random_state: Graine aléatoire (>= 0 ou `None`).
        n_jobs: Nombre de fils d'exécution de `lightgbm` (>= 1, ou -1 pour tous).
        include_risk_year: Si `True`, inclut l'exercice comme variable explicative.
        reference_prediction_year: Exercice de référence appliqué aux exercices absents de l'entraînement.
        base_model: Modèle d'une phase précédente utilisé en offset.
        backend: Moteur d'entraînement (`"sklearn"` par défaut ou `"lightgbm"`).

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
        """Initialise le modèle de gradient boosting de Poisson."""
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
        """Moteur d'entraînement sélectionné (`"sklearn"` ou `"lightgbm"`)."""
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
        """Retourne le dictionnaire des hyperparamètres du modèle."""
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
        """Retourne l'état ajusté du modèle ou lève une erreur s'il ne l'est pas."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("GBMFrequencyModel must be fitted first")
        return self._backend

    def _model_columns(self, dataset: PolicyDataset) -> tuple[str, ...]:
        """Détermine les colonnes exposées aux arbres avec la géographie dérivée et l'exercice en dernier."""
        columns: list[str] = []
        for f in self._features:
            if f == YEAR_COLUMN:
                continue
            columns.extend(_GEO_COLUMNS[self._geo_granularity] if f == _GEO_SOURCE else (f,))
        years = np.unique(dataset.column_array(YEAR_COLUMN))
        if (self._include_risk_year or YEAR_COLUMN in self._features) and years.size > 1:
            columns.append(YEAR_COLUMN)
        return tuple(dict.fromkeys(columns))

    def _learn_schema(
        self,
        dataset: PolicyDataset,
        counts: np.ndarray,
        volumes: np.ndarray,
        *,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> dict[str, Any]:
        """Apprend le schéma d'encodage des variables à partir des polices d'entraînement."""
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
                cached_lbl = None if label_cache is None else label_cache.get(col)
                if cached_lbl is None:
                    labels_u, inverse = _unique_labels(dataset, col)
                    if label_cache is not None:
                        label_cache[col] = (labels_u, inverse)
                else:
                    labels_u, inverse = cached_lbl
                expo_u = np.bincount(inverse, weights=exposures, minlength=len(labels_u))
                expo_map: dict[str, float] = {}
                for lvl, e in zip(labels_u, expo_u.tolist()):
                    expo_map[lvl] = expo_map.get(lvl, 0.0) + e
                lv_list = sorted(expo_map)
                kept = [lvl for lvl in lv_list if expo_map[lvl] >= self._min_category_exposure] or list(lv_list)
                levels = tuple(sorted(kept)) + ((_RARE_LEVEL,) if len(kept) < len(lv_list) else ())
                unseen = levels.index(_RARE_LEVEL) if _RARE_LEVEL in levels else -1
                # Au-delà de la limite de cardinalité, l'encodage hors pli évite le surapprentissage sur le bruit de Poisson.
                if len(levels) > _MAX_ONEHOT_LEVELS:
                    mode = "target"
                elif engine == "lightgbm":
                    mode = "native"
                else:
                    mode = "onehot"
                spec: dict[str, Any] = {"levels": levels, "mode": mode, "unseen": unseen, "te_values": (), "te_default": 0.0}
                if mode == "target":
                    codes = self._category_codes(dataset, col, spec, label_cache=label_cache)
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
    def _category_codes(
        dataset: PolicyDataset,
        column: str,
        spec: Mapping[str, Any],
        *,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> np.ndarray:
        """Convertit les modalités d'une colonne en codes entiers selon le schéma."""
        cached_lbl = None if label_cache is None else label_cache.get(column)
        if cached_lbl is None:
            labels_u, inverse = _unique_labels(dataset, column)
            if label_cache is not None:
                label_cache[column] = (labels_u, inverse)
        else:
            labels_u, inverse = cached_lbl
        lut = {lvl: k for k, lvl in enumerate(spec["levels"])}
        codes_u = np.array([lut.get(lvl, spec["unseen"]) for lvl in labels_u], dtype=np.int64)
        return codes_u[inverse]

    @staticmethod
    def _numeric_fill(schema: Mapping[str, Any], column: str) -> float:
        """Retourne la valeur de remplacement d'une donnée numérique manquante selon sa nature."""
        if column in _STRUCTURAL_MISSING:
            return math.nan if schema["schema_engine"] == "lightgbm" else _MISSING_SENTINEL
        return float(schema["medians"].get(column, 0.0))

    def _encode(
        self,
        dataset: PolicyDataset,
        schema: Mapping[str, Any],
        *,
        fitting: bool,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> np.ndarray:
        """Construit la matrice des caractéristiques pour les arbres selon le schéma appris."""
        out = np.empty((dataset.size(), len(schema["matrix_names"])), dtype=np.float32)
        for col, (a, b) in zip(schema["columns"], schema["slices"]):
            if col == YEAR_COLUMN:
                out[:, a] = self._effective_risk_years(dataset, fitting=fitting)
            elif col in schema["categorical"]:
                spec = schema["categorical"][col]
                out[:, a:b] = _categorical_block(self._category_codes(dataset, col, spec, label_cache=label_cache), spec)
            else:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                out[:, a] = np.where(np.isfinite(arr), arr, self._numeric_fill(schema, col))
        return out

    def _value_block(self, schema: Mapping[str, Any], column: str, value: Any) -> np.ndarray:
        """Encode une valeur scalaire unique pour l'évaluation des dépendances partielles."""
        if column in schema["categorical"]:
            spec = schema["categorical"][column]
            lut = {lvl: k for k, lvl in enumerate(spec["levels"])}
            code = np.array([lut.get(_label_of(value), spec["unseen"])], dtype=np.int64)
            return _categorical_block(code, spec)[0]
        v = float(value)
        if column != YEAR_COLUMN and not math.isfinite(v):
            v = self._numeric_fill(schema, column)
        return np.array([v], dtype=np.float32)

    def _oof_target_encode(
        self,
        x: np.ndarray,
        dataset: PolicyDataset,
        schema: Mapping[str, Any],
        y: np.ndarray,
        volumes: np.ndarray,
        rows: np.ndarray,
        rng: np.random.Generator,
        *,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> None:
        """Remplace en place l'encodage des catégorielles à forte cardinalité par sa version hors pli."""
        targets = [(col, ab) for col, ab in zip(schema["columns"], schema["slices"])
                   if col in schema["categorical"] and schema["categorical"][col]["mode"] == "target"]
        if not targets:
            return
        fold_of = rng.permutation(rows.size) % _TARGET_ENCODING_FOLDS
        yr, vr = y[rows], volumes[rows]
        for col, (a, _) in targets:
            spec = schema["categorical"][col]
            codes = self._category_codes(dataset, col, spec, label_cache=label_cache)[rows]
            for k in range(_TARGET_ENCODING_FOLDS):
                out_k, in_k = fold_of != k, fold_of == k
                values, c0 = _credibility_table(codes[out_k], yr[out_k], vr[out_k], len(spec["levels"]), float(self._cat_smooth))
                table = np.append(values, c0)
                ck = codes[in_k]
                x[rows[in_k], a] = table[np.where(ck >= 0, ck, table.size - 1)]

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le modèle de boosting sur le jeu de données préparé."""
        return self._fit_trajectory(prepared_dataset, None)[0]

    def _fit_with_held(self, prepared_dataset: PolicyDataset, held: np.ndarray) -> Self:
        """Ajuste le modèle en réutilisant un masque de validation pré-découpé (usage interne)."""
        working_self, subset = self._prepare_fit_subset(prepared_dataset)
        n_before = prepared_dataset.size()
        fitted = working_self._fit_trajectory(subset, None, precomputed_held=held)[0]
        return self._check_fitted_instance(fitted, prepared_dataset, n_before)

    def _prepare_lgb_fold_context(
        self,
        train_ds: PolicyDataset,
        val_ds: Optional[PolicyDataset] = None,
    ) -> dict[str, Any]:
        """Prépare une fois par pli le schéma, les matrices encodées et le `lgb.Dataset` binné."""
        import lightgbm as lgb

        if self._engine != "lightgbm" or self._validation_fraction is not None:
            raise ValueError("_prepare_lgb_fold_context requires backend='lightgbm' and validation_fraction=None")
        working_self, subset = self._prepare_fit_subset(train_ds)
        y = np.asarray(working_self._claim_counts(subset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit GBMFrequencyModel")
        volumes = working_self._volume(subset)
        rng = np.random.default_rng(working_self._random_state)
        fit_rows = np.arange(y.size, dtype=np.int64)
        label_cache: dict[str, tuple[list[str], np.ndarray]] = {}
        schema = working_self._learn_schema(subset, y, volumes, label_cache=label_cache)
        x_eval = working_self._encode(subset, schema, fitting=True, label_cache=label_cache)
        has_target = any(spec["mode"] == "target" for spec in schema["categorical"].values())
        if has_target:
            x = x_eval.copy()
            working_self._oof_target_encode(x, subset, schema, y, volumes, fit_rows, rng, label_cache=label_cache)
        else:
            x = x_eval
        initial = math.log(float(y.sum()) / float(volumes.sum()))
        lgb_seed = int(rng.integers(0, 2**31 - 1))
        cat_idx = list(schema["native_categorical"])
        dtrain = lgb.Dataset(
            x,
            label=y,
            init_score=np.log(volumes) + initial,
            feature_name=list(schema["matrix_names"]),
            categorical_feature=cat_idx,
            params={"feature_pre_filter": False},
            free_raw_data=False,
        ).construct()
        scorer_f = _PoissonDevianceScorer(y)
        const_f = (scorer_f.y_log_y - scorer_f.sum_y) / max(scorer_f.n, 1)
        ctx: dict[str, Any] = {
            "subset": subset,
            "n_before": train_ds.size(),
            "y": y,
            "volumes": volumes,
            "schema": schema,
            "x": x,
            "x_eval": x_eval,
            "initial": initial,
            "lgb_seed": lgb_seed,
            "dtrain": dtrain,
            "scorer_f": scorer_f,
            "const_f": const_f,
            "can_use_inner": (x is x_eval) and hasattr(lgb.Booster, "_Booster__inner_predict"),
        }
        if val_ds is not None:
            ctx["x_va"] = working_self._encode(val_ds, schema, fitting=False)
            ctx["offset_va"] = np.asarray(working_self._total_log_offset(val_ds), dtype=np.float64)
        return ctx

    def _fit_tree_checkpoints_with_lgb_context(
        self,
        dataset: PolicyDataset,
        tree_counts: Sequence[int],
        lgb_ctx: Mapping[str, Any],
    ) -> dict[int, Self]:
        """Entraîne une trajectoire LightGBM en réutilisant un `lgb.Dataset` déjà binné."""
        import lightgbm as lgb

        if self._engine != "lightgbm" or self._validation_fraction is not None:
            raise ValueError("_fit_tree_checkpoints_with_lgb_context requires backend='lightgbm' and validation_fraction=None")
        if not isinstance(tree_counts, Sequence) or isinstance(tree_counts, (str, bytes)) or not tree_counts:
            raise ValueError("tree_counts must be a non-empty sequence of integers >= 1")
        if not all(_is_int(t, 1) for t in tree_counts):
            raise ValueError("all entries in tree_counts must be integers >= 1")
        requested = tuple(sorted(set(int(t) for t in tree_counts)))
        subset = lgb_ctx["subset"]
        n_before = int(lgb_ctx["n_before"])
        schema = lgb_ctx["schema"]
        y = lgb_ctx["y"]
        volumes = lgb_ctx["volumes"]
        x_eval = lgb_ctx["x_eval"]
        initial = float(lgb_ctx["initial"])
        dtrain = lgb_ctx["dtrain"]
        scorer_f = lgb_ctx["scorer_f"]
        const_f = float(lgb_ctx["const_f"])
        can_use_inner = bool(lgb_ctx["can_use_inner"])
        n_rounds = max(requested)
        params = self._lgb_params(schema, int(lgb_ctx["lgb_seed"]))
        evals: dict[str, dict[str, list[float]]] = {}
        callbacks: list[Any] = [lgb.record_evaluation(evals)]
        inner_mu: dict[int, np.ndarray] = {}
        if can_use_inner:
            ckpt_set = frozenset(requested)

            def _capture_mu(env: Any) -> None:
                it = env.iteration + 1
                if it in ckpt_set:
                    inner_mu[it] = np.array(env.model._Booster__inner_predict(data_idx=0), dtype=np.float64, copy=True)

            callbacks.append(_capture_mu)
        booster = lgb.train(params, dtrain, num_boost_round=int(n_rounds), valid_sets=[dtrain], valid_names=["fit"], callbacks=callbacks)
        dev_fit = 2.0 * (np.asarray(evals["fit"]["poisson"], dtype=np.float64) + const_f)
        dev_valid = np.full(dev_fit.size, np.nan)
        sum_yf = float(y.sum())
        if can_use_inner and len(inner_mu) == len(requested) and all(
            bool(np.all(np.isfinite(inner_mu[t]))) and float(inner_mu[t].sum()) > 0.0 for t in requested
        ):
            points = []
            for t in requested:
                mu_raw = inner_mu[t]
                balance = float(sum_yf / float(mu_raw.sum()))
                points.append((t, balance, scorer_f.from_mu(balance * mu_raw)))
        else:
            pred_kw = {"num_threads": int(self._n_jobs)} if self._n_jobs > 0 else {}
            points, score, done = [], np.full(y.size, initial, dtype=np.float64), 0
            for t in requested:
                score += np.asarray(booster.predict(x_eval, raw_score=True, start_iteration=done, num_iteration=t - done, **pred_kw), dtype=np.float64)
                done = t
                points.append((t, *self._balance(y, volumes, score)))
        trajectory_id = uuid.uuid4().hex
        out: dict[int, Self] = {}
        for best, balance, train_dev in points:
            path = {"fit": dev_fit[:best].copy(), "validation": dev_valid[:best].copy()}
            for arr in path.values():
                arr.flags.writeable = False
            backend = {
                **schema,
                "initial_score": initial,
                "trees": (),
                "steps": (),
                "tree_columns": (),
                "lgb_booster": booster,
                "best_iteration": int(best),
                "validation_mean_deviance": math.nan,
                "deviance_path": MappingProxyType(path),
                "balance_factor": balance,
                "train_mean_deviance": train_dev,
                "n_jobs": int(self._n_jobs),
                "trajectory_id": trajectory_id,
            }
            fitted = self._fitted_copy(subset, _backend=MappingProxyType(backend), _n_estimators=int(best))
            out[int(best)] = self._check_fitted_instance(fitted, dataset, n_before)
        return out

    def fit_tree_checkpoints(self, dataset: PolicyDataset, tree_counts: Sequence[int]) -> dict[int, Self]:
        """Ajuste une trajectoire unique jusqu'au maximum de `tree_counts` et retourne un modèle par palier.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            tree_counts: Nombres d'arbres demandés (>= 1).

        Returns:
            Dictionnaire associant chaque nombre d'arbres au modèle ajusté correspondant.

        Raises:
            ValueError: Si `validation_fraction` est défini ou si `tree_counts` est invalide.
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

    def _fit_trajectory(
        self,
        prepared_dataset: PolicyDataset,
        checkpoints: Optional[tuple[int, ...]],
        *,
        precomputed_held: Optional[np.ndarray] = None,
    ) -> list[Self]:
        """Entraîne la séquence d'arbres et construit les instances ajustées aux points demandés."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit GBMFrequencyModel")
        volumes = self._volume(prepared_dataset)
        rng = np.random.default_rng(self._random_state)
        if precomputed_held is not None:
            held = np.asarray(precomputed_held, dtype=bool)
        elif self._validation_fraction is None:
            held = np.zeros(y.size, dtype=bool)
        else:
            held = _stratified_holdout(y, self._validation_fraction, rng)
        fit_rows = np.flatnonzero(~held)
        # Le schéma est appris uniquement sur les polices d'entraînement pour éviter toute fuite.
        fit_ds = prepared_dataset if fit_rows.size == y.size else prepared_dataset.subset_by_indices(fit_rows)
        label_cache: dict[str, tuple[list[str], np.ndarray]] = {}
        schema = self._learn_schema(
            fit_ds,
            y[fit_rows],
            volumes[fit_rows],
            label_cache=label_cache if fit_ds is prepared_dataset else None,
        )
        x_eval = self._encode(prepared_dataset, schema, fitting=True, label_cache=label_cache)
        has_target = any(spec["mode"] == "target" for spec in schema["categorical"].values())
        if has_target:
            x = x_eval.copy()
            self._oof_target_encode(x, prepared_dataset, schema, y, volumes, fit_rows, rng, label_cache=label_cache)
        else:
            x = x_eval
        initial = math.log(float(y[fit_rows].sum()) / float(volumes[fit_rows].sum()))
        n_rounds = max(checkpoints) if checkpoints else int(self._n_estimators)
        train = self._train_lightgbm if self._engine == "lightgbm" else self._train_sklearn
        core, points = train(schema, x, x_eval, y, volumes, held, initial, rng, n_rounds, checkpoints)
        trajectory_id = uuid.uuid4().hex
        out: list[Self] = []
        for best, balance, train_dev in points:
            path = {k: v[: (best if checkpoints else v.size)].copy() for k, v in core["path"].items()}
            for arr in path.values():
                arr.flags.writeable = False
            dev_valid = path["validation"]
            backend = {
                **schema,
                "initial_score": initial,
                "trees": tuple(core["trees"][:best]),
                "steps": tuple(core["steps"][:best]),
                "tree_columns": tuple(core["tree_columns"][:best]),
                "lgb_booster": core["booster"],
                "best_iteration": int(best),
                "validation_mean_deviance": float(dev_valid[best - 1]) if dev_valid.size >= best else math.nan,
                "deviance_path": MappingProxyType(path),
                "balance_factor": balance,
                "train_mean_deviance": train_dev,
                "n_jobs": int(self._n_jobs),
                "trajectory_id": trajectory_id,
            }
            learned: dict[str, Any] = {"_backend": MappingProxyType(backend)}
            if checkpoints:
                learned["_n_estimators"] = int(best)
            out.append(self._fitted_copy(prepared_dataset, **learned))
        return out

    @staticmethod
    def _balance(y: np.ndarray, volumes: np.ndarray, score: np.ndarray) -> tuple[float, float]:
        """Calcule le facteur d'équilibre global et la déviance de Poisson moyenne associée."""
        mu_raw = volumes * np.exp(np.clip(score, -30.0, 30.0))
        balance = float(y.sum() / mu_raw.sum())
        return balance, mean_poisson_deviance(y, balance * mu_raw)

    def _lgb_params(self, schema: Mapping[str, Any], seed: int) -> dict[str, Any]:
        """Construit les paramètres LightGBM avec compensation complète du facteur `exp(poisson_max_delta_step)`.

        En objectif Poisson, LightGBM multiplie les hessiennes internes par `exp(0.7) ≈ 2.0138`.
        Compenser `learning_rate`, `min_sum_hessian_in_leaf`, `lambda_l2`, `cat_smooth` et `cat_l2`
        par ce facteur garantit un pas de Newton nominal cohérent avec `backend="sklearn"` et
        l'Algorithme 3 d'ACTUF506 (slide 97).
        """
        hessian_scale = math.exp(_LGB_MAX_DELTA_STEP)
        params: dict[str, Any] = {
            "objective": "poisson",
            "metric": "poisson",
            "poisson_max_delta_step": _LGB_MAX_DELTA_STEP,
            "learning_rate": float(self._learning_rate) * hessian_scale,
            "num_leaves": int(self._interaction_depth + 1),
            "max_depth": -1,
            "min_data_in_leaf": int(self._min_child_samples),
            "min_sum_hessian_in_leaf": float(self._min_sum_hessian_in_leaf) * hessian_scale,
            "lambda_l2": float(self._reg_lambda) * hessian_scale,
            "bagging_fraction": float(self._subsample),
            "bagging_freq": 1 if self._subsample < 1.0 else 0,
            "feature_fraction": float(self._colsample_bytree),
            "cat_smooth": float(self._cat_smooth) * hessian_scale,
            "cat_l2": float(self._cat_l2) * hessian_scale,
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

    def _train_lightgbm(self, schema: Mapping[str, Any], x: np.ndarray, x_eval: np.ndarray, y: np.ndarray, volumes: np.ndarray, held: np.ndarray,
                        initial: float, rng: np.random.Generator, n_rounds: int,
                        checkpoints: Optional[tuple[int, ...]]) -> tuple[dict[str, Any], list[tuple[int, float, float]]]:
        """Entraîne les arbres avec `lightgbm` et retourne la trajectoire ainsi que les points retenus."""
        import lightgbm as lgb

        fit = ~held
        xf, yf, vf = x[fit], y[fit], volumes[fit]
        x_eval_f = x_eval[fit]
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
            # L'arrêt anticipé ne surveille que la part de validation.
            callbacks.append(lgb.early_stopping(int(self._n_iter_no_change), first_metric_only=True, verbose=False))
        can_use_inner = (x is x_eval) and (not has_valid) and hasattr(lgb.Booster, "_Booster__inner_predict")
        inner_mu: dict[int, np.ndarray] = {}
        if can_use_inner:
            ckpt_set = frozenset(checkpoints) if checkpoints else frozenset((int(n_rounds),))

            def _capture_mu(env: Any) -> None:
                it = env.iteration + 1
                if it in ckpt_set:
                    inner_mu[it] = np.array(env.model._Booster__inner_predict(data_idx=0), dtype=np.float64, copy=True)

            callbacks.append(_capture_mu)
        booster = lgb.train(params, dtrain, num_boost_round=int(n_rounds), valid_sets=valid_sets, valid_names=valid_names, callbacks=callbacks)
        dev_fit = 2.0 * (np.asarray(evals["fit"]["poisson"], dtype=np.float64) + const_f)
        n_run = int(dev_fit.size)
        dev_valid = 2.0 * (np.asarray(evals["valid"]["poisson"], dtype=np.float64) + const_v) if has_valid else np.full(n_run, np.nan)
        core = {"booster": booster, "trees": (), "steps": (), "tree_columns": (), "path": {"fit": dev_fit, "validation": dev_valid}}
        pred_kw = {"num_threads": int(self._n_jobs)} if self._n_jobs > 0 else {}
        sum_yf = float(yf.sum())
        if checkpoints:
            if can_use_inner and len(inner_mu) == len(checkpoints) and all(
                bool(np.all(np.isfinite(inner_mu[t]))) and float(inner_mu[t].sum()) > 0.0 for t in checkpoints
            ):
                points = []
                for t in checkpoints:
                    mu_raw = inner_mu[t]
                    balance = float(sum_yf / float(mu_raw.sum()))
                    points.append((t, balance, scorer_f.from_mu(balance * mu_raw)))
                return core, points
            points, score, done = [], np.full(yf.size, initial, dtype=np.float64), 0
            for t in checkpoints:
                score += np.asarray(booster.predict(x_eval_f, raw_score=True, start_iteration=done, num_iteration=t - done, **pred_kw), dtype=np.float64)
                done = t
                points.append((t, *self._balance(yf, vf, score)))
            return core, points
        if can_use_inner and n_run in inner_mu:
            mu_raw = inner_mu[n_run]
            if bool(np.all(np.isfinite(mu_raw))) and float(mu_raw.sum()) > 0.0:
                balance = float(sum_yf / float(mu_raw.sum()))
                return core, [(n_run, balance, scorer_f.from_mu(balance * mu_raw))]
        best = int(np.argmin(dev_valid)) + 1 if has_valid else n_run
        score = initial + np.asarray(booster.predict(x_eval_f, raw_score=True, num_iteration=best, **pred_kw), dtype=np.float64)
        return core, [(best, *self._balance(yf, vf, score))]

    def _train_sklearn(self, schema: Mapping[str, Any], x: np.ndarray, x_eval: np.ndarray, y: np.ndarray, volumes: np.ndarray, held: np.ndarray,
                       initial: float, rng: np.random.Generator, n_rounds: int,
                       checkpoints: Optional[tuple[int, ...]]) -> tuple[dict[str, Any], list[tuple[int, float, float]]]:
        """Entraîne des arbres CART au critère de Newton avec feuilles estimées a posteriori en Poisson-Gamma."""
        fit = ~held
        xf, yf, vf = x[fit], y[fit], volumes[fit]
        x_eval_f = x_eval[fit]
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
                score_eval = _boosted_score(initial, trees, steps, tree_columns, x_eval_f)
                points.append((m + 1, *self._balance(yf, vf, score_eval)))
        n_run = len(trees)
        core = {"booster": None, "trees": tuple(trees), "steps": tuple(steps), "tree_columns": tuple(tree_columns),
                "path": {"fit": np.array(dev_fit), "validation": np.array(dev_valid)}}
        if checkpoints:
            return core, points
        if not has_valid:
            score_eval = _boosted_score(initial, trees, steps, tree_columns, x_eval_f)
            return core, [(n_run, *self._balance(yf, vf, score_eval))]
        best = max(best, 1)
        score_eval = _boosted_score(initial, trees[:best], steps[:best], tree_columns[:best], x_eval_f)
        return core, [(best, *self._balance(yf, vf, score_eval))]

    @staticmethod
    def _raw_score(
        be: Mapping[str, Any],
        x: np.ndarray,
        start: int = 0,
        stop: Optional[int] = None,
        *,
        with_initial: bool = True,
        num_threads: Optional[int] = None,
    ) -> np.ndarray:
        """Calcule le score brut avant équilibrage pour les arbres compris entre `start` et `stop`."""
        stop = int(be["best_iteration"]) if stop is None else int(stop)
        initial = float(be["initial_score"]) if with_initial else 0.0
        booster = be.get("lgb_booster")
        if booster is not None:
            if stop <= start:
                return np.full(x.shape[0], initial, dtype=np.float64)
            n_threads = int(be.get("n_jobs", 0)) if num_threads is None else int(num_threads)
            pred_kw = {"num_threads": n_threads} if n_threads > 0 else {}
            return initial + np.asarray(booster.predict(x, raw_score=True, start_iteration=start, num_iteration=stop - start, **pred_kw), dtype=np.float64)
        return _boosted_score(initial, be["trees"][start:stop], be["steps"][start:stop], be["tree_columns"][start:stop], x)

    def _link_score(self, x: np.ndarray, *, num_threads: Optional[int] = None) -> np.ndarray:
        """Calcule le logarithme de la fréquence annuelle prédite, équilibrage global inclus."""
        be = self._require_fitted()
        if x.shape[0] <= _PRED_BATCH_ROWS:
            raw = self._raw_score(be, x, num_threads=num_threads)
        else:
            raw = np.concatenate([self._raw_score(be, x[i:i + _PRED_BATCH_ROWS], num_threads=num_threads) for i in range(0, x.shape[0], _PRED_BATCH_ROWS)])
        return math.log(be["balance_factor"]) + np.clip(raw, -30.0, 30.0)

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police du jeu de données."""
        be = self._require_fitted()
        x = self._encode(dataset, be, fitting=False)
        eta = self._raw_score(be, x) + self._total_log_offset(dataset)
        return be["balance_factor"] * np.exp(np.clip(eta, -30.0, 30.0))

    @staticmethod
    def _predict_checkpoints_encoded(
        models: Mapping[int, GBMFrequencyModel],
        x: np.ndarray,
        offset: np.ndarray,
    ) -> dict[int, np.ndarray]:
        """Prédit chaque palier d'une trajectoire depuis une matrice et un offset déjà encodés."""
        if not models:
            return {}
        ordered = sorted(models.items())
        bes = [m._require_fitted() for _, m in ordered]
        if len({be["trajectory_id"] for be in bes}) != 1:
            raise ValueError("predict_checkpoints requires models from a single fit_tree_checkpoints call")
        largest = ordered[-1][1]
        be_max = bes[-1]
        score = np.full(x.shape[0], float(be_max["initial_score"]), dtype=np.float64)
        done, out = 0, {}
        for (t, _), be in zip(ordered, bes):
            score += largest._raw_score(be_max, x, done, be["best_iteration"], with_initial=False)
            done = int(be["best_iteration"])
            out[t] = be["balance_factor"] * np.exp(np.clip(score + offset, -30.0, 30.0))
        return out

    @staticmethod
    def predict_checkpoints(models: Mapping[int, GBMFrequencyModel], dataset: PolicyDataset) -> dict[int, np.ndarray]:
        """Prédit en un seul passage le nombre attendu de sinistres pour chaque palier d'une trajectoire.

        Args:
            models: Modèles issus d'un même appel à `fit_tree_checkpoints`.
            dataset: Jeu de données des polices à prédire.

        Returns:
            Dictionnaire associant chaque nombre d'arbres au vecteur de prédictions correspondant.

        Raises:
            ValueError: Si les modèles ne proviennent pas d'une même trajectoire.
        """
        if not models:
            return {}
        ordered = sorted(models.items())
        largest = ordered[-1][1]
        be_max = largest._require_fitted()
        x = largest._encode(dataset, be_max, fitting=False)
        offset = np.asarray(largest._total_log_offset(dataset), dtype=np.float64)
        return GBMFrequencyModel._predict_checkpoints_encoded(models, x, offset)

    def deviance_path(self) -> pd.DataFrame:
        """Retourne la déviance moyenne après chaque arbre sur l'entraînement et la validation.

        Returns:
            DataFrame contenant les colonnes `n_trees`, `fit_mean_deviance` et `validation_mean_deviance`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        path = self._require_fitted()["deviance_path"]
        return pd.DataFrame({"n_trees": np.arange(1, path["fit"].size + 1), "fit_mean_deviance": path["fit"], "validation_mean_deviance": path["validation"]})

    def relative_influence(self) -> pd.DataFrame:
        """Calcule l'influence relative de chaque variable d'après le gain de déviance cumulé.

        Returns:
            DataFrame contenant `feature` et `relative_influence` (en %), trié par ordre décroissant.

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
        """Retourne la tranche d'indices occupée par `feature` dans la matrice des arbres."""
        be = self._require_fitted()
        if feature not in be["columns"]:
            raise KeyError(f"unknown feature {feature!r}; available: {list(be['columns'])}")
        return be["slices"][be["columns"].index(feature)]

    def _default_grid(self, dataset: PolicyDataset, feature: str) -> list[Any]:
        """Construit la grille d'évaluation par défaut d'une variable à partir du schéma ou des observations."""
        be = self._require_fitted()
        if feature in be["categorical"]:
            return list(be["categorical"][feature]["levels"])
        if feature == YEAR_COLUMN:
            values = np.unique(self._effective_risk_years(dataset, fitting=False))
        else:
            arr = np.asarray(dataset.column_array(feature), dtype=np.float64)
            values = np.unique(arr[np.isfinite(arr)])
        return values.tolist()

    def partial_dependence(
        self,
        dataset: PolicyDataset,
        feature: str,
        grid: Optional[Sequence[Any]] = None,
        *,
        max_rows: int = 20000,
        random_state: int = 0,
        scale: str = "response",
    ) -> pd.DataFrame:
        """Calcule la dépendance partielle par rapport à une variable, sur échelle réponse ou lien.

        Args:
            dataset: Jeu de données sur lequel les autres variables sont moyennées.
            feature: Nom de la variable étudiée (y compris les colonnes géographiques dérivées).
            grid: Valeurs ou modalités à évaluer ; utilise le schéma ou les valeurs observées par défaut.
            max_rows: Nombre maximal de polices échantillonnées pour le calcul.
            random_state: Graine aléatoire de l'échantillonnage.
            scale: Échelle d'agrégation (`"response"` pour la fréquence annuelle, `"link"` pour le prédicteur log).

        Returns:
            DataFrame contenant `value` et `annual_frequency` (ou `link_score` si `scale="link"`).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si `feature` ne fait pas partie des variables du modèle.
            ValueError: Si `scale` n'est pas `"response"` ou `"link"`.
        """
        if scale not in ("response", "link"):
            raise ValueError(f"scale must be 'response' or 'link', got {scale!r}")
        be = self._require_fitted()
        a, b = self._column_slice(feature)
        if dataset.size() > max_rows:
            sample_idx = np.sort(np.random.default_rng(random_state).choice(dataset.size(), size=max_rows, replace=False))
            sample_ds = dataset.subset_by_indices(sample_idx)
        else:
            sample_ds = dataset
        x = self._encode(sample_ds, be, fitting=False)
        if grid is None:
            grid = self._default_grid(dataset, feature)
        has_base, cached_base_log, geo_rep = self._prepare_pdp_base(sample_ds, feature)
        rows = []
        xg = x.copy()
        pdp_threads = os.cpu_count() or 1
        for value in grid:
            xg[:, a:b] = self._value_block(be, feature, value)
            link = self._link_score(xg, num_threads=pdp_threads)
            if has_base:
                base_log = self._base_log_for_grid(sample_ds, feature, value, cached_base_log=cached_base_log, geo_rep=geo_rep)
                link = link + base_log
            if scale == "link":
                rows.append({"value": value, "link_score": float(link.mean())})
            else:
                rows.append({"value": value, "annual_frequency": float(np.exp(link).mean())})
        return pd.DataFrame(rows)

    def _constraints_ok(self) -> bool:
        """Vérifie que les contraintes de monotonie portent sur des variables numériques avec un signe dans {-1, 0, 1}."""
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
        """Vérifie l'invariant de représentation du modèle et de ses hyperparamètres."""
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
        if not (
            isinstance(backend, Mapping)
            and math.isfinite(backend.get("balance_factor", 0.0))
            and backend.get("balance_factor", 0.0) > 0.0
            and _is_int(backend.get("best_iteration", 0), 1)
        ):
            return False
        if backend.get("lgb_booster") is not None:
            return True
        best = backend["best_iteration"]
        return len(backend.get("trees", ())) == len(backend.get("steps", ())) == len(backend.get("tree_columns", ())) == best
