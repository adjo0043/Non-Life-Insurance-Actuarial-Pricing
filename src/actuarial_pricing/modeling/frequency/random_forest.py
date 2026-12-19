"""Forêt aléatoire de Poisson pour la fréquence des sinistres, avec l'exposition en offset."""

from __future__ import annotations

import math
import time
import uuid
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.tree import DecisionTreeRegressor

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError, ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import PHASE_FEATURES, ActuarialModel, FrequencyModel, cumulative_phase_features
from actuarial_pricing.modeling.frequency._tree_features import (
    MISSING_SENTINEL,
    STRUCTURAL_MISSING,
    YEAR_COLUMN,
    TreeFeatureMixin,
    _PoissonDevianceScorer,
    ids_digest,
    level_label,
    mean_poisson_deviance,
)
from actuarial_pricing.modeling.frequency.gbm import (
    _GEO_COLUMNS,
    _GEO_SOURCE,
    _RARE_LEVEL,
    _credibility_table,
    _is_categorical,
    _unique_labels,
)

__all__ = ["PoissonRandomForestFrequencyModel", "RandomForestFrequencyModel"]

# Au-delà de ce nombre de modalités, l'ordonnancement en sac est estimé par découpage croisé en deux
# moitiés disjointes afin d'éviter toute sélection opportuniste sur le bruit d'échantillonnage.
_MAX_DIRECT_LEVELS: Final[int] = 5
_PRED_CHUNK_SIZE: Final[int] = 16_384
_CATEGORICAL_ENCODING: Final[str] = "tree_credibility"


def _is_int(x: object, minimum: int) -> bool:
    """Renvoie `True` si `x` est un entier supérieur ou égal à `minimum` (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, minimum: float) -> bool:
    """Renvoie `True` si `x` est un réel fini supérieur ou égal à `minimum` (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and float(x) >= minimum


def _bootstrap_counts(seed: int, n: int) -> np.ndarray:
    """Tire `n` polices avec remise de manière équiprobable et renvoie le nombre de tirages par police."""
    return np.bincount(np.random.default_rng(seed).integers(0, n, n), minlength=n)


def _level_codes(
    dataset: PolicyDataset,
    column: str,
    spec: Mapping[str, Any],
    *,
    label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
) -> np.ndarray:
    """Encode chaque police par l'indice de sa modalité (`-1` si inconnue et sans modalité rare)."""
    cached_lbl = None if label_cache is None else label_cache.get(column)
    if cached_lbl is None:
        labels_u, inverse = _unique_labels(dataset, column)
        if label_cache is not None:
            label_cache[column] = (labels_u, inverse)
    else:
        labels_u, inverse = cached_lbl
    lut = {lvl: k for k, lvl in enumerate(spec["levels"])}
    return np.array([lut.get(lvl, spec["unseen"]) for lvl in labels_u], dtype=np.int64)[inverse]


def _lookup(codes: np.ndarray, values: np.ndarray, default: float) -> np.ndarray:
    """Associe à chaque indice sa valeur encodée, ou `default` pour les indices négatifs."""
    table = np.append(values, default)
    return table[codes]


def _apply_lut(codes: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Applique une table de correspondance de longueur `n_levels + 1` (dernier élément = défaut)."""
    return lut[codes]


def _shrink_leaves(
    tree: DecisionTreeRegressor,
    x: np.ndarray,
    claims: np.ndarray,
    volume: np.ndarray,
    prior: float,
) -> np.ndarray:
    """Remplace la fréquence de chaque feuille par sa moyenne Poisson-Gamma et renvoie les indices de feuilles."""
    tree_ = tree.tree_
    leaves = tree.apply(x, check_input=False)
    n_claims = np.bincount(leaves, weights=claims, minlength=tree_.node_count)
    n_volume = np.bincount(leaves, weights=volume, minlength=tree_.node_count)
    lam = float(n_claims.sum() / n_volume.sum())
    ids = np.flatnonzero(tree_.children_left == -1)
    denom = prior / lam + n_volume[ids]
    tree_.value[ids, 0, 0] = np.where(denom > 0.0, (prior + n_claims[ids]) / np.where(denom > 0.0, denom, 1.0), lam)
    return leaves


def _encode_tree_views(
    x_base: np.ndarray,
    rows: np.ndarray,
    rest_idx: np.ndarray,
    c: np.ndarray,
    y_rows: np.ndarray,
    vol_rows: np.ndarray,
    cat_specs: Sequence[tuple[int, np.ndarray, int, float]],
    seed: int,
) -> tuple[np.ndarray, Optional[np.ndarray], tuple[np.ndarray, ...], bool]:
    """Construit la matrice d'ajustement en sac, la matrice complémentaire et la table de modalités de l'arbre."""
    if not cat_specs:
        return x_base[rows], (x_base[rest_idx] if rest_idx.size else None), (), False
    xr = x_base[rows]
    if xr.base is not None:
        xr = xr.copy()
    x_rest = x_base[rest_idx] if rest_idx.size else None
    if x_rest is not None and x_rest.base is not None:
        x_rest = x_rest.copy()
    cy = c * y_rows
    cv = c * vol_rows
    rng = np.random.default_rng([seed, 17])
    tables: list[np.ndarray] = []
    has_xfit = False
    for col_idx, codes, n_levels, prior in cat_specs:
        codes_in = codes[rows]
        vals, c0 = _credibility_table(codes_in, cy, cv, n_levels, prior)
        lut = np.append(vals, c0).astype(np.float32)
        lut.flags.writeable = False
        tables.append(lut)
        if n_levels <= _MAX_DIRECT_LEVELS or rows.size < 4:
            xr[:, col_idx] = _apply_lut(codes_in, lut)
        else:
            half = rng.integers(0, 2, size=rows.size) == 0
            if not bool(half.any()) or bool(half.all()):
                half = (np.arange(rows.size) % 2) == 0
            m0, m1 = half, ~half
            if float(cy[m0].sum()) > 0.0 and float(cy[m1].sum()) > 0.0:
                has_xfit = True
                half_prior = 0.5 * prior
                v0, c0_0 = _credibility_table(codes_in[m1], cy[m1], cv[m1], n_levels, half_prior)
                v1, c0_1 = _credibility_table(codes_in[m0], cy[m0], cv[m0], n_levels, half_prior)
                xr[m0, col_idx] = _lookup(codes_in[m0], v0, c0_0).astype(np.float32)
                xr[m1, col_idx] = _lookup(codes_in[m1], v1, c0_1).astype(np.float32)
            else:
                xr[:, col_idx] = _apply_lut(codes_in, lut)
        if x_rest is not None:
            x_rest[:, col_idx] = _apply_lut(codes[rest_idx], lut)
    return xr, x_rest, tuple(tables), has_xfit


def _apply_tree_table_inplace(
    xw: np.ndarray,
    cat_codes: Sequence[tuple[int, np.ndarray]],
    table: Sequence[np.ndarray],
    start: int = 0,
    stop: Optional[int] = None,
) -> None:
    """Remplit sur place les colonnes catégorielles d'une tranche `xw` avec la table propre à un arbre."""
    sl = slice(start, xw.shape[0] if stop is None else stop)
    for (col_idx, codes), lut in zip(cat_codes, table):
        xw[:, col_idx] = lut[codes[sl]]


def _fit_tree_on_seed(
    x_base: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seed: int,
    mtry: Optional[int],
    leaf: int,
    min_leaf_volume: float,
    prior: float,
    cat_specs: Sequence[tuple[int, np.ndarray, int, float]],
    *,
    compute_oob: bool = False,
    y_rate: Optional[np.ndarray] = None,
) -> tuple[DecisionTreeRegressor, tuple[np.ndarray, ...], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Ajuste un arbre de Poisson sur un tirage bootstrap et renvoie l'arbre, sa table, les prédictions et le hors-sac."""
    raw_counts = _bootstrap_counts(seed, y.size)
    raw_oob = raw_counts == 0
    same_counts = float(np.dot(y, raw_counts)) > 0.0
    counts = raw_counts if same_counts else np.ones(y.size, dtype=np.int64)
    rows = np.flatnonzero(counts)
    rest_idx = np.flatnonzero(counts == 0)
    c = counts[rows].astype(np.float64)
    y_rows, vol_rows = y[rows], volumes[rows]
    xr, x_rest, tree_table, has_xfit = _encode_tree_views(
        x_base, rows, rest_idx, c, y_rows, vol_rows, cat_specs, seed,
    )
    weight = vol_rows * c
    fraction = min(0.5, min_leaf_volume / float(weight.sum())) if min_leaf_volume > 0.0 else 0.0
    distinct_leaf = max(1, int(round(leaf * (1.0 - math.exp(-1.0)))))
    tree = DecisionTreeRegressor(
        criterion="poisson",
        max_features=mtry,
        min_samples_leaf=distinct_leaf,
        min_weight_fraction_leaf=fraction,
        random_state=seed,
    )
    target = y_rows / vol_rows if y_rate is None else y_rate[rows]
    xr_f = np.asfortranarray(xr, dtype=np.float32)
    target_c = np.ascontiguousarray(target, dtype=np.float64)
    weight_c = np.ascontiguousarray(weight, dtype=np.float64)
    tree.fit(xr_f, target_c, sample_weight=weight_c, check_input=False)
    leaves: Optional[np.ndarray] = None
    if has_xfit:
        for (col_idx, codes, n_levels, _), lut in zip(cat_specs, tree_table):
            if n_levels > _MAX_DIRECT_LEVELS:
                xr[:, col_idx] = _apply_lut(codes[rows], lut)
        # Réestime les valeurs de feuilles sur la partition réelle de la table complète.
        leaves = _shrink_leaves(tree, xr, c * y_rows, weight, prior)
        inbag_preds = tree.tree_.value[leaves, 0, 0]
    elif prior > 0.0:
        leaves = _shrink_leaves(tree, xr, c * y_rows, weight, prior)
        inbag_preds = tree.tree_.value[leaves, 0, 0]
    else:
        inbag_preds = tree.predict(xr, check_input=False)

    full_preds = np.empty(y.size, dtype=np.float64)
    full_preds[rows] = inbag_preds
    rest_preds = tree.predict(x_rest, check_input=False) if x_rest is not None else None
    if rest_preds is not None:
        full_preds[rest_idx] = rest_preds

    oob_preds: Optional[np.ndarray] = None
    if compute_oob and bool(raw_oob.any()):
        oob_preds = rest_preds if same_counts else full_preds[raw_oob]
    return tree, tree_table, full_preds, raw_oob, oob_preds


def _chunks(n_items: int, n_jobs: int) -> list[range]:
    """Découpe `range(n_items)` en tranches contiguës pour le traitement parallèle."""
    bounds = np.linspace(0, n_items, min(effective_n_jobs(n_jobs), n_items) + 1).astype(int)
    return [range(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _sum_tree_predictions(
    trees: Sequence[DecisionTreeRegressor],
    tree_tables: Sequence[tuple[np.ndarray, ...]],
    x_base: np.ndarray,
    cat_codes: Sequence[tuple[int, np.ndarray]],
    n_jobs: int,
) -> np.ndarray:
    """Somme les prédictions de tous les arbres en appliquant à chacun sa table de modalités."""
    n = x_base.shape[0]
    if n == 0 or not trees:
        return np.zeros(n, dtype=np.float64)
    use_tables = bool(cat_codes) and bool(tree_tables) and bool(tree_tables[0])

    def part(idx: range) -> np.ndarray:
        """Additionne les prédictions d'un sous-ensemble d'arbres par tranches mémoire."""
        out = np.zeros(n, dtype=np.float64)
        if not use_tables:
            for b in idx:
                out += trees[b].predict(x_base, check_input=False)
            return out
        for c0 in range(0, n, _PRED_CHUNK_SIZE):
            c1 = min(c0 + _PRED_CHUNK_SIZE, n)
            xw = x_base[c0:c1].copy()
            sub_out = out[c0:c1]
            for b in idx:
                _apply_tree_table_inplace(xw, cat_codes, tree_tables[b], c0, c1)
                sub_out += trees[b].predict(xw, check_input=False)
        return out

    return np.sum(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(trees), n_jobs)), axis=0)


def _grow_forest(
    x_base: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seeds: np.ndarray,
    checkpoints: tuple[int, ...],
    tree_args: tuple[Optional[int], int, float, float],
    cat_specs: Sequence[tuple[int, np.ndarray, int, float]],
    *,
    compute_oob: bool,
    n_jobs: int,
) -> tuple[tuple[DecisionTreeRegressor, ...], tuple[tuple[np.ndarray, ...], ...], np.ndarray, np.ndarray, np.ndarray]:
    """Ajuste la forêt et accumule les sommes de prédictions complètes et hors sac par point de contrôle."""
    n, cps = y.size, np.asarray(checkpoints, dtype=np.int64)
    y_rate = y / volumes

    def part(idx: range) -> tuple[list[DecisionTreeRegressor], list[tuple[np.ndarray, ...]], np.ndarray, np.ndarray, np.ndarray]:
        """Entraîne un bloc d'arbres et cumule leurs prédictions pour chaque point de contrôle."""
        trees: list[DecisionTreeRegressor] = []
        tables: list[tuple[np.ndarray, ...]] = []
        full = np.zeros((cps.size, n), dtype=np.float64)
        total = np.zeros((cps.size, n), dtype=np.float64) if compute_oob else np.empty((0, 0))
        seen = np.zeros((cps.size, n), dtype=np.float64) if compute_oob else np.empty((0, 0))
        for b in idx:
            tree, tbl, preds, oob, oob_preds = _fit_tree_on_seed(
                x_base, y, volumes, int(seeds[b]), *tree_args, cat_specs, compute_oob=compute_oob, y_rate=y_rate,
            )
            trees.append(tree)
            tables.append(tbl)
            # L'arbre b contribue à chaque point de contrôle >= b + 1.
            k0 = int(np.searchsorted(cps, b + 1))
            full[k0:] += preds
            if compute_oob and k0 < cps.size and oob_preds is not None:
                total[k0:, oob] += oob_preds
                seen[k0:, oob] += 1.0
        return trees, tables, full, total, seen

    parts = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(seeds), n_jobs))
    trees = tuple(t for p in parts for t in p[0])
    tables = tuple(tb for p in parts for tb in p[1])
    full = np.sum([p[2] for p in parts], axis=0)
    if not compute_oob:
        return trees, tables, full, np.empty((0, 0)), np.empty((0, 0))
    return trees, tables, full, np.sum([p[3] for p in parts], axis=0), np.sum([p[4] for p in parts], axis=0)


def _oob_balance(y_sum: float, mu_sum: float) -> float:
    """Facteur d'équilibre OOB multiplicatif (1.0 si somme nulle)."""
    return (y_sum / mu_sum) if (y_sum > 0.0 and mu_sum > 0.0) else 1.0


class PoissonRandomForestFrequencyModel(TreeFeatureMixin, FrequencyModel):
    """Forêt aléatoire de Poisson pour la fréquence des sinistres, avec l'exposition en offset.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        n_estimators: Nombre d'arbres (>= 1).
        max_features: Nombre de variables tirées à chaque nœud (`None` pour toutes, soit du bagging).
        min_samples_leaf: Nombre minimal d'observations bootstrap par feuille (>= 1).
        min_leaf_exposure: Volume minimal par feuille (>= 0 ; exposition ou sinistres attendus du modèle de base).
        leaf_prior_gamma: Paramètre de crédibilité Poisson-Gamma des feuilles (>= 0 ; `0` conserve la
            fréquence empirique de la feuille).
        geo_granularity: Granularité géographique dérivée du code postal (`"province_region"`, `"region"`, `"all"` ou `"raw"`).
        min_category_exposure: Exposition en dessous de laquelle une modalité rejoint la modalité rare (>= 0).
        cat_smooth: Paramètre de crédibilité Poisson-Gamma des modalités (> 0).
        compute_oob: Si `True`, calcule l'erreur hors sac lors de l'ajustement.
        random_state: Graine aléatoire (>= 0 ou `None`).
        n_jobs: Nombre de processus (`-1` pour tous).
        include_risk_year: Si `True`, inclut l'exercice comme variable explicative.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
        base_model: Modèle d'une phase précédente utilisé en offset.

    Raises:
        ValueError: Si un hyperparamètre est invalide.
    """

    objective: ClassVar[str] = "poisson"
    _backend: Optional[Mapping[str, Any]]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 500,
        max_features: Optional[int] = None,
        min_samples_leaf: int = 1000,
        min_leaf_exposure: float = 50.0,
        leaf_prior_gamma: float = 1.0,
        geo_granularity: str = "province_region",
        min_category_exposure: float = 1000.0,
        cat_smooth: float = 50.0,
        compute_oob: bool = True,
        random_state: Optional[int] = None,
        n_jobs: int = -1,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
    ) -> None:
        """Initialise le modèle de forêt aléatoire et valide ses hyperparamètres."""
        if features is None and isinstance(phase, ModelingPhase):
            features = cumulative_phase_features(phase) if base_model is None else PHASE_FEATURES[phase]
        super().__init__(phase, features, include_risk_year=include_risk_year, reference_prediction_year=reference_prediction_year, base_model=base_model)
        self._n_estimators = n_estimators
        self._max_features = max_features
        self._min_samples_leaf = min_samples_leaf
        self._min_leaf_exposure = min_leaf_exposure
        self._leaf_prior_gamma = leaf_prior_gamma
        self._geo_granularity = geo_granularity
        self._min_category_exposure = min_category_exposure
        self._cat_smooth = cat_smooth
        self._compute_oob = compute_oob
        self._random_state = random_state
        self._n_jobs = n_jobs
        self._backend = None
        if not self._rep_ok():
            raise ValueError(f"invalid hyperparameters for {type(self).__name__}")

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres de la forêt."""
        return {
            "n_estimators": self._n_estimators,
            "max_features": self._max_features,
            "min_samples_leaf": self._min_samples_leaf,
            "min_leaf_exposure": self._min_leaf_exposure,
            "leaf_prior_gamma": self._leaf_prior_gamma,
            "geo_granularity": self._geo_granularity,
            "min_category_exposure": self._min_category_exposure,
            "cat_smooth": self._cat_smooth,
            "categorical_encoding": _CATEGORICAL_ENCODING,
            "compute_oob": self._compute_oob,
            "random_state": self._random_state,
            "n_jobs": self._n_jobs,
        }

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonRandomForestFrequencyModel must be fitted first")
        return self._backend

    def _model_columns(self, dataset: PolicyDataset) -> tuple[str, ...]:
        """Renvoie les colonnes vues par les arbres, avec la géographie dérivée et l'exercice en dernier."""
        columns: list[str] = []
        for f in self._features:
            if f != YEAR_COLUMN:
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
        """Fige le schéma des colonnes et les modalités retenues sur l'échantillon d'ajustement."""
        columns = self._model_columns(dataset)
        exposures = np.asarray(self._exposure(dataset), dtype=np.float64)
        categorical: dict[str, Mapping[str, Any]] = {}
        codes_map: dict[str, Mapping[str, float]] = {}
        defaults: dict[str, float] = {}
        medians: dict[str, float] = {}
        for col in columns:
            if _is_categorical(col):
                cached_lbl = None if label_cache is None else label_cache.get(col)
                if cached_lbl is None:
                    labels_u, inverse = _unique_labels(dataset, col)
                    if label_cache is not None:
                        label_cache[col] = (labels_u, inverse)
                else:
                    labels_u, inverse = cached_lbl
                expo_u = np.bincount(inverse, weights=exposures, minlength=len(labels_u))
                expo: dict[str, float] = {}
                for lvl, e in zip(labels_u, expo_u.tolist()):
                    expo[lvl] = expo.get(lvl, 0.0) + e
                kept = [lvl for lvl in sorted(expo) if expo[lvl] >= self._min_category_exposure] or sorted(expo)
                levels = tuple(kept) + ((_RARE_LEVEL,) if len(kept) < len(expo) else ())
                spec: dict[str, Any] = {"levels": levels, "unseen": levels.index(_RARE_LEVEL) if _RARE_LEVEL in levels else -1}
                values, c0 = _credibility_table(_level_codes(dataset, col, spec, label_cache=label_cache), counts, volumes, len(levels), float(self._cat_smooth))
                if len(levels) == 2 and float(np.float32(values[0])) == float(np.float32(values[1])):
                    enc_values = (0.0, 1.0)
                else:
                    enc_values = tuple(float(v) for v in values.tolist())
                # Deux modalités : toute coupure les sépare quel que soit l'ordre, une table par arbre est inutile.
                spec |= {
                    "values": tuple(float(v) for v in values.tolist()),
                    "enc_values": enc_values,
                    "default": c0,
                    "oof": len(levels) > 2,
                }
                categorical[col] = MappingProxyType(spec)
                codes_map[col] = MappingProxyType({lvl: float(v) for lvl, v in zip(levels, enc_values) if lvl != _RARE_LEVEL})
                defaults[col] = float(enc_values[spec["unseen"]]) if spec["unseen"] >= 0 else c0
            elif col != YEAR_COLUMN and col not in STRUCTURAL_MISSING:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                medians[col] = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        return {
            "columns": columns,
            "categorical": MappingProxyType(categorical),
            "category_codes": MappingProxyType(codes_map),
            "category_defaults": MappingProxyType(defaults),
            "medians": MappingProxyType(medians),
        }

    def _encode(
        self,
        dataset: PolicyDataset,
        schema: Mapping[str, Any],
        *,
        fitting: bool,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> np.ndarray:
        """Construit la matrice de base des arbres (variables numériques et catégorielles binaires)."""
        out = np.empty((dataset.size(), len(schema["columns"])), dtype=np.float32)
        for j, col in enumerate(schema["columns"]):
            if col == YEAR_COLUMN:
                out[:, j] = self._effective_risk_years(dataset, fitting=fitting)
            elif col in schema["categorical"]:
                spec = schema["categorical"][col]
                enc_vals = spec.get("enc_values", spec["values"])
                out[:, j] = _lookup(_level_codes(dataset, col, spec, label_cache=label_cache), np.asarray(enc_vals), spec["default"])
            else:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                fill = MISSING_SENTINEL if col in STRUCTURAL_MISSING else schema["medians"][col]
                out[:, j] = np.where(np.isfinite(arr), arr, fill)
        return out

    def _cat_codes_for_trees(
        self,
        dataset: PolicyDataset,
        schema: Mapping[str, Any],
        *,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> tuple[tuple[int, np.ndarray], ...]:
        """Extrait les vecteurs d'indices de modalités des variables catégorielles encodées par arbre."""
        specs: list[tuple[int, np.ndarray]] = []
        for j, col in enumerate(schema["columns"]):
            if col in schema["categorical"] and schema["categorical"][col]["oof"]:
                specs.append((j, _level_codes(dataset, col, schema["categorical"][col], label_cache=label_cache)))
        return tuple(specs)

    def _forest_mean(self, x: np.ndarray, cat_codes: Sequence[tuple[int, np.ndarray]] = ()) -> np.ndarray:
        """Renvoie la moyenne des prédictions des arbres par unité de volume."""
        be = self._require_fitted()
        return _sum_tree_predictions(be["trees"], be["tree_tables"], x, cat_codes, self._n_jobs) / len(be["trees"])

    def _unit_frequency(self, x: np.ndarray, cat_codes: Sequence[tuple[int, np.ndarray]] = ()) -> np.ndarray:
        """Renvoie la fréquence annuelle prédite, équilibre global compris."""
        return np.maximum(self._require_fitted()["balance_factor"] * self._forest_mean(x, cat_codes), 1e-12)

    def partial_dependence(
        self,
        dataset: PolicyDataset,
        feature: str,
        grid: Optional[Sequence[Any]] = None,
        *,
        max_rows: int = 20000,
        random_state: int = 0,
    ) -> pd.DataFrame:
        """Calcule la dépendance partielle de la fréquence annuelle en respectant les tables par arbre.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée.
            grid: Valeurs ou modalités à évaluer ; toutes les valeurs observées par défaut (hors
                sentinelle de valeur manquante structurelle, désignée par `NaN`).
            max_rows: Nombre maximal de polices tirées pour la moyenne.
            random_state: Graine du tirage des polices.

        Returns:
            Tableau contenant les colonnes `value` et `annual_frequency`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si la variable n'est pas utilisée par le modèle.
        """
        be = self._require_fitted()
        if feature not in be["columns"]:
            raise KeyError(f"unknown feature {feature!r}; available: {list(be['columns'])}")
        j = be["columns"].index(feature)
        if dataset.size() > max_rows:
            sample_idx = np.sort(np.random.default_rng(random_state).choice(dataset.size(), size=max_rows, replace=False))
            sample_ds = dataset.subset_by_indices(sample_idx)
        else:
            sample_ds = dataset
        x_base = self._encode(sample_ds, be, fitting=False)
        base_cat_codes = self._cat_codes_for_trees(sample_ds, be)
        code_map = be["category_codes"].get(feature)
        cat_spec = be["categorical"].get(feature)
        is_tree_cat = bool(cat_spec is not None and cat_spec["oof"])
        structural = feature in STRUCTURAL_MISSING
        if grid is None:
            if code_map is not None:
                grid = sorted(code_map)
            else:
                observed = np.unique(x_base[:, j])
                grid = (observed[observed != MISSING_SENTINEL] if structural else observed).tolist()
        grid_list = list(grid)
        if not grid_list:
            return pd.DataFrame(columns=["value", "annual_frequency"])
        lut_levels = {lvl: k for k, lvl in enumerate(cat_spec["levels"])} if is_tree_cat and cat_spec is not None else {}
        has_base, cached_base_log, geo_rep = self._prepare_pdp_base(sample_ds, feature)
        n_rows = x_base.shape[0]
        n_grid = len(grid_list)
        if is_tree_cat and cat_spec is not None:
            grid_codes = [int(lut_levels.get(level_label(val), cat_spec["unseen"])) for val in grid_list]
            grid_scalars: Optional[list[float]] = None
            j_cat_pos = next(k for k, (c_idx, _) in enumerate(base_cat_codes) if c_idx == j)
        elif code_map is not None:
            grid_codes = []
            grid_scalars = [float(code_map.get(level_label(val), be["category_defaults"][feature])) for val in grid_list]
            j_cat_pos = -1
        else:
            grid_codes = []
            grid_scalars = [
                float(MISSING_SENTINEL if structural and not math.isfinite(float(val)) else float(val))
                for val in grid_list
            ]
            j_cat_pos = -1
        base_mults: Optional[list[np.ndarray]] = (
            [
                np.exp(self._base_log_for_grid(sample_ds, feature, val, cached_base_log=cached_base_log, geo_rep=geo_rep))
                for val in grid_list
            ]
            if has_base
            else None
        )
        trees, tables = be["trees"], be["tree_tables"]

        def _pdp_chunk(tree_idx: range) -> np.ndarray:
            """Accumule les sommes de fréquences sur la grille pour un bloc d'arbres."""
            acc = np.zeros(n_grid, dtype=np.float64)
            xb = np.empty_like(x_base)
            for b in tree_idx:
                np.copyto(xb, x_base)
                tb = tables[b]
                for (c_idx, codes), lut in zip(base_cat_codes, tb):
                    xb[:, c_idx] = _apply_lut(codes, lut)
                tr = trees[b]
                if not bool(np.any(tr.tree_.feature == j)):
                    p0 = tr.predict(xb, check_input=False)
                    if base_mults is None:
                        acc += float(p0.sum())
                    else:
                        for g in range(n_grid):
                            acc[g] += float(np.dot(p0, base_mults[g]))
                    continue
                if is_tree_cat:
                    lut_j = tb[j_cat_pos]
                    n_lut = lut_j.size
                    for g, lvl_code in enumerate(grid_codes):
                        xb[:, j] = lut_j[lvl_code if lvl_code >= 0 else n_lut - 1]
                        pg = tr.predict(xb, check_input=False)
                        acc[g] += float(pg.sum()) if base_mults is None else float(np.dot(pg, base_mults[g]))
                else:
                    assert grid_scalars is not None
                    for g, sval in enumerate(grid_scalars):
                        xb[:, j] = sval
                        pg = tr.predict(xb, check_input=False)
                        acc[g] += float(pg.sum()) if base_mults is None else float(np.dot(pg, base_mults[g]))
            return acc

        parts_acc = Parallel(n_jobs=self._n_jobs, prefer="threads")(
            delayed(_pdp_chunk)(idx) for idx in _chunks(len(trees), self._n_jobs)
        )
        means = (be["balance_factor"] / float(len(trees) * max(n_rows, 1))) * np.sum(parts_acc, axis=0)
        return pd.DataFrame([{"value": val, "annual_frequency": float(m)} for val, m in zip(grid_list, means.tolist())])

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste la forêt sur toutes les polices d'entraînement."""
        return self._fit_trajectory(prepared_dataset, None)[0]

    def fit_tree_checkpoints(self, dataset: PolicyDataset, tree_counts: Sequence[int]) -> dict[int, Self]:
        """Ajuste la forêt une seule fois jusqu'à `max(tree_counts)` et renvoie un modèle figé à chaque point de contrôle.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            tree_counts: Nombres d'arbres demandés (>= 1).

        Returns:
            Dictionnaire associant chaque nombre d'arbres au modèle ajusté correspondant.

        Raises:
            ValueError: Si `tree_counts` est invalide.
        """
        if not isinstance(tree_counts, Sequence) or isinstance(tree_counts, (str, bytes)) or not tree_counts:
            raise ValueError("tree_counts must be a non-empty sequence of integers >= 1")
        if not all(_is_int(t, 1) for t in tree_counts):
            raise ValueError("all entries in tree_counts must be integers >= 1")
        requested = tuple(sorted(set(int(t) for t in tree_counts)))
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        fitted = working_self._fit_trajectory(subset, requested)
        return {t: self._check_fitted_instance(m, dataset, n_before) for t, m in zip(requested, fitted)}

    @staticmethod
    def predict_checkpoints(models: Mapping[int, PoissonRandomForestFrequencyModel], dataset: PolicyDataset) -> dict[int, np.ndarray]:
        """Prédit les sinistres attendus pour chaque point d'une même trajectoire en un seul passage des arbres.

        Args:
            models: Résultat renvoyé par `fit_tree_checkpoints`.
            dataset: Polices à prédire, préparées comme l'échantillon d'ajustement.

        Returns:
            Dictionnaire associant chaque nombre d'arbres aux sinistres attendus prédits.

        Raises:
            ValueError: Si les modèles ne proviennent pas d'une même trajectoire.
        """
        if not models:
            return {}
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("Cannot predict on an empty PolicyDataset.")
        counts = sorted(models)
        if any(int(t) != models[t]._n_estimators for t in counts):
            raise ValueError("predict_checkpoints keys must match each model's n_estimators")
        last = models[counts[-1]]
        be = last._require_fitted()
        if any(models[t]._require_fitted()["trajectory_id"] != be["trajectory_id"] for t in counts):
            raise ValueError("predict_checkpoints requires models from a single fit_tree_checkpoints call")
        x_base = last._encode(dataset, be, fitting=False)
        cat_codes = last._cat_codes_for_trees(dataset, be)
        volume = last._volume(dataset)
        out, running, done = {}, np.zeros(x_base.shape[0], dtype=np.float64), 0
        for t in counts:
            running += _sum_tree_predictions(be["trees"][done:t], be["tree_tables"][done:t], x_base, cat_codes, last._n_jobs)
            done = t
            out[t] = np.maximum(models[t]._backend["balance_factor"] * volume * running / t, 1e-12)
        return out

    def _cat_specs(
        self,
        dataset: PolicyDataset,
        schema: Mapping[str, Any],
        *,
        label_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
    ) -> tuple[tuple[int, np.ndarray, int, float], ...]:
        """Prépare les codes de modalités des variables catégorielles encodées par tirage bootstrap."""
        specs: list[tuple[int, np.ndarray, int, float]] = []
        for j, col in enumerate(schema["columns"]):
            if col in schema["categorical"] and schema["categorical"][col]["oof"]:
                spec = schema["categorical"][col]
                specs.append((j, _level_codes(dataset, col, spec, label_cache=label_cache), len(spec["levels"]), float(self._cat_smooth)))
        return tuple(specs)

    def evaluate_oob_grid(
        self,
        dataset: PolicyDataset,
        grid_pairs: Sequence[tuple[Optional[int], int]],
    ) -> list[tuple[float, float]]:
        """Évalue la déviance hors sac de plusieurs couples `(max_features, min_samples_leaf)` en partageant les tirages bootstrap.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            grid_pairs: Séquence de couples `(mtry, min_samples_leaf)` à évaluer.

        Returns:
            Liste de couples `(oob_mean_deviance, temps_s)` alignée sur `grid_pairs`.
        """
        if not grid_pairs:
            return []
        working_self, subset = self._prepare_fit_subset(dataset)
        y = np.asarray(working_self._claim_counts(subset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonRandomForestFrequencyModel")
        volumes = working_self._volume(subset)
        y_rate = y / volumes
        label_cache: dict[str, tuple[list[str], np.ndarray]] = {}
        schema = working_self._learn_schema(subset, y, volumes, label_cache=label_cache)
        x_base = working_self._encode(subset, schema, fitting=True, label_cache=label_cache)
        cat_specs = working_self._cat_specs(subset, schema, label_cache=label_cache)
        n = y.size
        n_cols = x_base.shape[1]
        n_trees = int(working_self._n_estimators)
        seeds = np.random.default_rng(working_self._random_state).integers(0, 2**31 - 1, size=n_trees)
        min_leaf_volume = float(working_self._min_leaf_exposure)
        prior = float(working_self._leaf_prior_gamma)
        for mtry, leaf in grid_pairs:
            if not _is_int(leaf, 1):
                raise ValueError(f"min_samples_leaf must be an integer >= 1, got {leaf!r}")
            if mtry is not None and not _is_int(mtry, 1):
                raise ValueError(f"max_features must be None or an integer >= 1, got {mtry!r}")
        resolved_pairs = [
            (None if mtry is None else min(int(mtry), n_cols), max(1, int(round(int(leaf) * (1.0 - math.exp(-1.0))))))
            for mtry, leaf in grid_pairs
        ]
        n_pairs = len(resolved_pairs)

        def part(idx: range) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Entraîne un bloc de tirages bootstrap pour tous les couples de la grille."""
            total = np.zeros((n_pairs, n), dtype=np.float64)
            seen = np.zeros(n, dtype=np.float64)
            elapsed = np.zeros(n_pairs, dtype=np.float64)
            for b in idx:
                seed = int(seeds[b])
                raw_counts = _bootstrap_counts(seed, n)
                raw_oob = raw_counts == 0
                has_oob = bool(raw_oob.any())
                same_counts = float(np.dot(y, raw_counts)) > 0.0
                counts = raw_counts if same_counts else np.ones(n, dtype=np.int64)
                rows = np.flatnonzero(counts)
                rest_idx = np.flatnonzero(counts == 0)
                c = counts[rows].astype(np.float64)
                y_rows, vol_rows = y[rows], volumes[rows]
                xr, x_rest, tree_table, has_xfit = _encode_tree_views(
                    x_base, rows, rest_idx, c, y_rows, vol_rows, cat_specs, seed,
                )
                weight = vol_rows * c
                target = y_rate[rows]
                fraction = min(0.5, min_leaf_volume / float(weight.sum())) if min_leaf_volume > 0.0 else 0.0
                xr_full: Optional[np.ndarray] = None
                if has_xfit:
                    xr_full = xr.copy()
                    for (col_idx, codes, n_levels, _), lut in zip(cat_specs, tree_table):
                        if n_levels > _MAX_DIRECT_LEVELS:
                            xr_full[:, col_idx] = _apply_lut(codes[rows], lut)
                xr_eval_oob: Optional[np.ndarray] = None
                if has_oob and not same_counts:
                    xr_eval_oob = (xr_full if xr_full is not None else xr)[raw_oob]
                c_y_rows = c * y_rows
                xr_f = np.asfortranarray(xr, dtype=np.float32)
                target_c = np.ascontiguousarray(target, dtype=np.float64)
                weight_c = np.ascontiguousarray(weight, dtype=np.float64)
                for p_idx, (mtry, distinct_leaf) in enumerate(resolved_pairs):
                    t0 = time.perf_counter()
                    tree = DecisionTreeRegressor(
                        criterion="poisson",
                        max_features=mtry,
                        min_samples_leaf=distinct_leaf,
                        min_weight_fraction_leaf=fraction,
                        random_state=seed,
                    )
                    tree.fit(xr_f, target_c, sample_weight=weight_c, check_input=False)
                    if has_xfit:
                        assert xr_full is not None
                        _shrink_leaves(tree, xr_full, c_y_rows, weight, prior)
                    elif prior > 0.0:
                        _shrink_leaves(tree, xr, c_y_rows, weight, prior)
                    if has_oob:
                        if same_counts:
                            assert x_rest is not None
                            total[p_idx, raw_oob] += tree.predict(x_rest, check_input=False)
                        else:
                            assert xr_eval_oob is not None
                            total[p_idx, raw_oob] += tree.predict(xr_eval_oob, check_input=False)
                    elapsed[p_idx] += time.perf_counter() - t0
                if has_oob:
                    seen[raw_oob] += 1.0
            return total, seen, elapsed

        parts = Parallel(n_jobs=working_self._n_jobs, prefer="threads")(
            delayed(part)(idx) for idx in _chunks(n_trees, working_self._n_jobs)
        )
        total_all = np.sum([p[0] for p in parts], axis=0)
        seen_all = np.sum([p[1] for p in parts], axis=0)
        elapsed_all = np.sum([p[2] for p in parts], axis=0) / float(max(len(parts), 1))
        ok = seen_all > 0.0
        if not bool(ok.any()):
            warnings.warn("aucune police hors sac : l'erreur hors sac n'est pas calculée", RuntimeWarning, stacklevel=2)
            return [(math.nan, float(elapsed_all[i])) for i in range(n_pairs)]
        scorer = _PoissonDevianceScorer(y[ok])
        v_ok = volumes[ok]
        s_ok = seen_all[ok]
        y_ok_sum = float(y[ok].sum())
        out_scores: list[tuple[float, float]] = []
        for i in range(n_pairs):
            mu_oob = v_ok * total_all[i, ok] / s_ok
            bal_oob = _oob_balance(y_ok_sum, float(mu_oob.sum()))
            out_scores.append((float(scorer.from_mu(bal_oob * mu_oob)), float(elapsed_all[i])))
        return out_scores

    def _fit_trajectory(self, prepared_dataset: PolicyDataset, checkpoints: Optional[tuple[int, ...]]) -> list[Self]:
        """Fait pousser les arbres et renvoie le modèle ajusté (ou un modèle par point de la trajectoire)."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonRandomForestFrequencyModel")
        volumes = self._volume(prepared_dataset)
        label_cache: dict[str, tuple[list[str], np.ndarray]] = {}
        schema = self._learn_schema(prepared_dataset, y, volumes, label_cache=label_cache)
        x_base = self._encode(prepared_dataset, schema, fitting=True, label_cache=label_cache)
        cat_specs = self._cat_specs(prepared_dataset, schema, label_cache=label_cache)
        mtry = None if self._max_features is None else min(self._max_features, x_base.shape[1])
        cps = checkpoints or (int(self._n_estimators),)
        # Les graines des t premiers arbres ne dépendent pas du nombre total d'arbres tirés.
        seeds = np.random.default_rng(self._random_state).integers(0, 2**31 - 1, size=max(cps))
        seeds.flags.writeable = False
        tree_args = (mtry, int(self._min_samples_leaf), float(self._min_leaf_exposure), float(self._leaf_prior_gamma))
        trees, tables, full, total, seen = _grow_forest(
            x_base, y, volumes, seeds, cps, tree_args, cat_specs, compute_oob=self._compute_oob, n_jobs=self._n_jobs,
        )
        digest, trajectory_id = ids_digest(prepared_dataset), uuid.uuid4().hex
        out: list[Self] = []
        for k, t in enumerate(cps):
            mu_raw = volumes * full[k] / t
            balance = float(y.sum() / mu_raw.sum())
            oob_dev = math.nan
            if self._compute_oob:
                ok = seen[k] > 0.0
                if ok.any():
                    mu_oob = volumes[ok] * total[k][ok] / seen[k][ok]
                    bal_oob = _oob_balance(float(y[ok].sum()), float(mu_oob.sum()))
                    oob_dev = mean_poisson_deviance(y[ok], bal_oob * mu_oob)
                else:
                    warnings.warn("aucune police hors sac : l'erreur hors sac n'est pas calculée", RuntimeWarning, stacklevel=2)
            tree_seeds = seeds[:t].copy()
            tree_seeds.flags.writeable = False
            backend = {
                **schema,
                "trees": trees[:t],
                "tree_tables": tables[:t],
                "seeds": tree_seeds,
                "balance_factor": balance,
                "train_mean_deviance": mean_poisson_deviance(y, balance * mu_raw),
                "oob_mean_deviance": oob_dev,
                "n_obs": int(y.size),
                "ids_digest": digest,
                "trajectory_id": trajectory_id,
            }
            learned: dict[str, Any] = {"_backend": MappingProxyType(backend)}
            if checkpoints:
                learned["_n_estimators"] = int(t)
            out.append(self._fitted_copy(prepared_dataset, **learned))
        return out

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        be = self._require_fitted()
        x_base = self._encode(dataset, be, fitting=False)
        cat_codes = self._cat_codes_for_trees(dataset, be)
        raw_preds = be["balance_factor"] * self._volume(dataset) * self._forest_mean(x_base, cat_codes)
        return np.maximum(raw_preds, 1e-12)

    def _oob_inputs(self, dataset: PolicyDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, np.ndarray], ...]]:
        """Reconstruit la matrice de base, les sinistres, les volumes et les codes de modalités pour le hors-sac."""
        be = self._require_fitted()
        if dataset.size() != be["n_obs"] or ids_digest(dataset) != be["ids_digest"]:
            raise ValueError("dataset must be the training sample passed to fit()")
        y = np.asarray(self._claim_counts(dataset), dtype=np.float64)
        volumes = self._volume(dataset)
        return self._encode(dataset, be, fitting=True), y, volumes, self._cat_codes_for_trees(dataset, be)

    @staticmethod
    def _tree_oob_matrix(
        x_base: np.ndarray,
        n_obs: int,
        seed: int,
        cat_codes: Sequence[tuple[int, np.ndarray]],
        table: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Construit la matrice hors sac d'un arbre avec sa table de modalités stockée."""
        raw_counts = _bootstrap_counts(seed, n_obs)
        oob_idx = np.flatnonzero(raw_counts == 0)
        if not oob_idx.size:
            return oob_idx, None
        xo = x_base[oob_idx].copy()
        for (col_idx, codes), lut in zip(cat_codes, table):
            xo[:, col_idx] = _apply_lut(codes[oob_idx], lut)
        return oob_idx, xo

    def oob_deviance_path(self, dataset: PolicyDataset) -> pd.DataFrame:
        """Calcule l'erreur hors sac en fonction du nombre d'arbres.

        Args:
            dataset: Échantillon passé à `fit()`, après les mêmes transformations.

        Returns:
            Tableau contenant les colonnes `n_trees`, `oob_mean_deviance` et `oob_share`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            ValueError: Si `dataset` n'est pas l'échantillon d'ajustement.
        """
        x_base, y, volumes, cat_codes = self._oob_inputs(dataset)
        be = self._backend
        assert be is not None
        total, seen, rows = np.zeros(y.size), np.zeros(y.size), []
        trees, tables, seeds = be["trees"], be["tree_tables"], be["seeds"]

        def _tree_oob(b: int) -> tuple[np.ndarray, Optional[np.ndarray]]:
            """Prédit les polices hors sac pour l'arbre d'indice `b`."""
            oob_idx, xo = self._tree_oob_matrix(x_base, y.size, int(seeds[b]), cat_codes, tables[b])
            return oob_idx, (trees[b].predict(xo, check_input=False) if xo is not None else None)

        y_total_sum = float(y.sum())
        batch_size = max(16, effective_n_jobs(self._n_jobs) * 8)
        scorer_full: Optional[_PoissonDevianceScorer] = None
        for start in range(0, len(trees), batch_size):
            batch = Parallel(n_jobs=self._n_jobs, prefer="threads")(
                delayed(_tree_oob)(b) for b in range(start, min(start + batch_size, len(trees)))
            )
            for offset_b, (oob_idx, preds) in enumerate(batch):
                if preds is not None:
                    total[oob_idx] += preds
                    seen[oob_idx] += 1.0
                if scorer_full is None and bool(np.all(seen > 0.0)):
                    scorer_full = _PoissonDevianceScorer(y)
                if scorer_full is not None:
                    mu_oob = volumes * total / seen
                    bal_oob = _oob_balance(y_total_sum, float(mu_oob.sum()))
                    dev, share = scorer_full.from_mu(bal_oob * mu_oob), 1.0
                else:
                    ok = seen > 0.0
                    if bool(ok.any()):
                        mu_oob = volumes[ok] * total[ok] / seen[ok]
                        bal_oob = _oob_balance(float(y[ok].sum()), float(mu_oob.sum()))
                        dev, share = mean_poisson_deviance(y[ok], bal_oob * mu_oob), float(ok.mean())
                    else:
                        dev, share = math.nan, 0.0
                rows.append({"n_trees": start + offset_b + 1, "oob_mean_deviance": dev, "oob_share": share})
        return pd.DataFrame(rows)

    def permutation_importance(self, dataset: PolicyDataset, *, random_state: int = 0) -> pd.DataFrame:
        """Mesure l'importance de chaque variable par permutation sur les polices hors sac de chaque arbre.

        Args:
            dataset: Échantillon passé à `fit()`, après les mêmes transformations.
            random_state: Graine des permutations.

        Returns:
            Tableau contenant les colonnes `feature`, `importance` et `importance_pct`, trié par importance décroissante.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            ValueError: Si `dataset` n'est pas l'échantillon d'ajustement.
        """
        x_base, y, volumes, cat_codes = self._oob_inputs(dataset)
        be = self._backend
        assert be is not None
        trees, tables, seeds = be["trees"], be["tree_tables"], be["seeds"]

        def part(idx: range) -> tuple[np.ndarray, int]:
            """Calcule les hausses de déviance par permutation pour un bloc d'arbres."""
            gains = np.zeros(x_base.shape[1], dtype=np.float64)
            valid_trees = 0
            for b in idx:
                oob_idx, xo = self._tree_oob_matrix(x_base, y.size, int(seeds[b]), cat_codes, tables[b])
                if xo is None:
                    continue
                valid_trees += 1
                rng = np.random.default_rng([random_state, b])
                xp, uo = xo, volumes[oob_idx]
                scorer = _PoissonDevianceScorer(y[oob_idx])
                base = scorer.from_mu(uo * trees[b].predict(xp, check_input=False))
                used_features = frozenset(int(f) for f in trees[b].tree_.feature if f >= 0)
                n_oob = xp.shape[0]
                for j in range(x_base.shape[1]):
                    if j not in used_features:
                        _ = rng.permutation(n_oob)
                        continue
                    saved = xp[:, j].copy()
                    xp[:, j] = rng.permutation(saved)
                    gains[j] += scorer.from_mu(uo * trees[b].predict(xp, check_input=False)) - base
                    xp[:, j] = saved
            return gains, valid_trees

        parts_out = Parallel(n_jobs=self._n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(trees), self._n_jobs))
        total_gains = np.sum([g for g, _ in parts_out], axis=0)
        total_valid = sum(v for _, v in parts_out)
        imp = total_gains / float(max(total_valid, 1))
        pos = np.clip(imp, 0.0, None)
        table = pd.DataFrame({"feature": self.feature_names, "importance": imp, "importance_pct": 100.0 * pos / max(float(pos.sum()), 1e-300)})
        return table.sort_values("importance", ascending=False).reset_index(drop=True)

    def _rep_ok(self) -> bool:
        """Vérifie les hyperparamètres de la forêt puis ceux de la classe parente."""
        n_jobs = getattr(self, "_n_jobs", -1)
        if not (
            _is_int(getattr(self, "_n_estimators", 1), 1)
            and (getattr(self, "_max_features", None) is None or _is_int(self._max_features, 1))
            and _is_int(getattr(self, "_min_samples_leaf", 1), 1)
            and _is_real(getattr(self, "_min_leaf_exposure", 0.0), 0.0)
            and _is_real(getattr(self, "_leaf_prior_gamma", 0.0), 0.0)
            and getattr(self, "_geo_granularity", "province_region") in _GEO_COLUMNS
            and _is_real(getattr(self, "_min_category_exposure", 0.0), 0.0)
            and _is_real(getattr(self, "_cat_smooth", 1.0), 0.0)
            and float(getattr(self, "_cat_smooth", 1.0)) > 0.0
            and isinstance(getattr(self, "_compute_oob", True), bool)
            and (getattr(self, "_random_state", None) is None or _is_int(self._random_state, 0))
            and isinstance(n_jobs, int)
            and not isinstance(n_jobs, bool)
            and n_jobs != 0
        ):
            return False
        if not super()._rep_ok():
            return False
        backend = getattr(self, "_backend", None)
        if not self._is_fitted:
            return backend is None
        return (
            isinstance(backend, Mapping)
            and len(backend.get("trees", ())) == self._n_estimators
            and len(backend.get("tree_tables", ())) == self._n_estimators
            and math.isfinite(backend["balance_factor"])
            and backend["balance_factor"] > 0.0
        )


RandomForestFrequencyModel = PoissonRandomForestFrequencyModel
