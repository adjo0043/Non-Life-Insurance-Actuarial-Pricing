"""Forêt aléatoire de Poisson pour la fréquence des sinistres, avec l'exposition en offset.

Encodage des variables, une colonne par variable (le tirage de ``mtry`` variables par nœud reste
celui de Breiman, Slide 68) :

- géographie : région et province dérivées du code postal (``geo_granularity``) au lieu des
  quarante codes postaux ;
- modalités exposées moins de ``min_category_exposure`` regroupées en une modalité « rare » ;
- chaque modalité remplacée par sa fréquence de crédibilité Poisson-Gamma (``cat_smooth``). Sur les
  polices d'ajustement, pour les variables d'au moins trois modalités, cette fréquence est calculée
  hors pli (cinq plis) : l'ordre des modalités ne dépend jamais du sinistre de la police elle-même
  (Slides 40-42). ``predict()`` utilise les tables de tout l'échantillon d'ajustement ;
- âge du conducteur secondaire absent (pas de conducteur secondaire) : sentinelle 999.

Feuilles : volume minimal ``min_leaf_exposure`` (exposition, ou sinistres attendus du modèle de base)
et fréquence a posteriori Poisson-Gamma de chaque feuille,
``(gamma + somme c y) / (gamma / fréquence du tirage + somme c v)`` avec ``gamma = leaf_prior_gamma``.
"""

from __future__ import annotations

import math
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
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import PHASE_FEATURES, ActuarialModel, FrequencyModel, cumulative_phase_features
from actuarial_pricing.modeling.frequency._tree_features import (
    MISSING_SENTINEL,
    STRUCTURAL_MISSING,
    YEAR_COLUMN,
    TreeFeatureMixin,
    _PoissonDevianceScorer,
    ids_digest,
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

_ENCODING_FOLDS: Final[int] = 5
# Flux aléatoire du découpage de l'encodage hors pli, indépendant des tirages des arbres.
_ENCODING_STREAM: Final[int] = 7919


def _is_int(x: object, minimum: int) -> bool:
    """Renvoie True si x est un entier supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, minimum: float) -> bool:
    """Renvoie True si x est un réel fini supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and float(x) >= minimum


def _bootstrap_counts(seed: int, n: int) -> np.ndarray:
    """Tire n polices avec remise, chacune avec la même probabilité, et renvoie le nombre de tirages par police."""
    return np.bincount(np.random.default_rng(seed).integers(0, n, n), minlength=n)


def _level_codes(dataset: PolicyDataset, column: str, spec: Mapping[str, Any]) -> np.ndarray:
    """Numéro de modalité de chaque police (modalité rare pour une modalité inconnue, -1 sans modalité rare)."""
    labels_u, inverse = _unique_labels(dataset, column)
    lut = {lvl: k for k, lvl in enumerate(spec["levels"])}
    return np.array([lut.get(lvl, spec["unseen"]) for lvl in labels_u], dtype=np.int64)[inverse]


def _lookup(codes: np.ndarray, values: np.ndarray, default: float) -> np.ndarray:
    """Valeur encodée de chaque police ; ``default`` pour une modalité sans numéro."""
    table = np.append(values, default)
    return table[np.where(codes >= 0, codes, table.size - 1)]


def _shrink_leaves(tree: DecisionTreeRegressor, x: np.ndarray, claims: np.ndarray, volume: np.ndarray, prior: float) -> None:
    """Remplace la fréquence de chaque feuille par sa moyenne a posteriori Poisson-Gamma.

    Avec ``gamma = prior`` et la fréquence ``lambda_b`` du tirage comme moyenne a priori, une feuille de
    sinistres ``N`` (somme c y) et de volume ``V`` (somme c v) reçoit ``(gamma + N) / (gamma / lambda_b + V)`` :
    une feuille peu exposée se rapproche de ``lambda_b`` au lieu de garder sa fréquence empirique.
    """
    tree_ = tree.tree_
    leaves = tree.apply(x)
    n_claims = np.bincount(leaves, weights=claims, minlength=tree_.node_count)
    n_volume = np.bincount(leaves, weights=volume, minlength=tree_.node_count)
    lam = float(n_claims.sum() / n_volume.sum())
    ids = np.flatnonzero(tree_.children_left == -1)
    tree_.value[ids, 0, 0] = (prior + n_claims[ids]) / (prior / lam + n_volume[ids])


def _fit_tree_on_seed(
    x: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seed: int,
    mtry: Optional[int],
    leaf: int,
    min_leaf_volume: float,
    prior: float,
) -> tuple[DecisionTreeRegressor, np.ndarray]:
    """Ajuste un arbre de Poisson sur un tirage avec remise et renvoie le masque hors sac brut."""
    raw_counts = _bootstrap_counts(seed, y.size)
    raw_oob = raw_counts == 0
    counts = raw_counts if float(np.dot(y, raw_counts)) > 0.0 else np.ones(y.size, dtype=np.int64)
    rows = np.flatnonzero(counts)
    xr, c = x[rows], counts[rows].astype(np.float64)
    weight = volumes[rows] * c
    fraction = min(0.5, min_leaf_volume / float(weight.sum())) if min_leaf_volume > 0.0 else 0.0
    tree = DecisionTreeRegressor(criterion="poisson", max_features=mtry, min_samples_leaf=leaf,
                                 min_weight_fraction_leaf=fraction, random_state=seed)
    tree.fit(xr, y[rows] / volumes[rows], sample_weight=weight)
    if prior > 0.0:
        _shrink_leaves(tree, xr, c * y[rows], weight, prior)
    return tree, raw_oob


def _chunks(n_items: int, n_jobs: int) -> list[range]:
    """Découpe range(n_items) en blocs contigus, un par processus."""
    bounds = np.linspace(0, n_items, min(effective_n_jobs(n_jobs), n_items) + 1).astype(int)
    return [range(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _sum_tree_predictions(trees: Sequence[DecisionTreeRegressor], x: np.ndarray, n_jobs: int) -> np.ndarray:
    """Somme les prédictions des arbres sur x."""

    def part(idx: range) -> np.ndarray:
        out = np.zeros(x.shape[0])
        for b in idx:
            out += trees[b].predict(x, check_input=False)
        return out

    return np.sum(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(trees), n_jobs)), axis=0)


def _grow_forest(
    x: np.ndarray,
    x_eval: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seeds: np.ndarray,
    checkpoints: tuple[int, ...],
    tree_args: tuple[Optional[int], int, float, float],
    *,
    compute_oob: bool,
    n_jobs: int,
) -> tuple[tuple[DecisionTreeRegressor, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Ajuste la forêt et accumule, pour chaque point de la trajectoire, les sommes complètes et hors sac.

    Les arbres poussent sur ``x`` (encodage hors pli) ; les sommes complètes portent sur ``x_eval``
    (encodage de ``predict()``, d'où l'équilibre global) et les sommes hors sac sur ``x``. La ligne k
    des tableaux renvoyés ne cumule que les ``checkpoints[k]`` premiers arbres.
    """
    n, cps = y.size, np.asarray(checkpoints, dtype=np.int64)

    def part(idx: range) -> tuple[list[DecisionTreeRegressor], np.ndarray, np.ndarray, np.ndarray]:
        trees: list[DecisionTreeRegressor] = []
        full = np.zeros((cps.size, n))
        total = np.zeros((cps.size, n)) if compute_oob else np.empty((0, 0))
        seen = np.zeros((cps.size, n)) if compute_oob else np.empty((0, 0))
        for b in idx:
            tree, oob = _fit_tree_on_seed(x, y, volumes, int(seeds[b]), *tree_args)
            trees.append(tree)
            preds = tree.predict(x_eval, check_input=False)
            k0 = int(np.searchsorted(cps, b + 1))  # l'arbre b compte dans tout point t > b
            full[k0:] += preds
            if compute_oob and k0 < cps.size:
                total[k0:, oob] += preds[oob] if x_eval is x else tree.predict(x[oob], check_input=False)
                seen[k0:, oob] += 1.0
        return trees, full, total, seen

    parts = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(seeds), n_jobs))
    trees = tuple(t for p in parts for t in p[0])
    full = np.sum([p[1] for p in parts], axis=0)
    if not compute_oob:
        return trees, full, np.empty((0, 0)), np.empty((0, 0))
    return trees, full, np.sum([p[2] for p in parts], axis=0), np.sum([p[3] for p in parts], axis=0)


class PoissonRandomForestFrequencyModel(TreeFeatureMixin, FrequencyModel):
    """Forêt aléatoire de Poisson pour la fréquence, avec l'exposition en offset.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        n_estimators: Nombre d'arbres (>= 1).
        max_features: Nombre de variables tirées à chaque nœud (None pour toutes, soit le bagging).
        min_samples_leaf: Nombre minimal de polices distinctes par feuille (>= 1).
        min_leaf_exposure: Volume minimal par feuille (>= 0 ; exposition, ou sinistres attendus du modèle de base).
        leaf_prior_gamma: Paramètre gamma de la crédibilité Poisson-Gamma des feuilles (>= 0 ; 0 garde la
            fréquence empirique de la feuille).
        geo_granularity: Géographie dérivée du code postal ("province_region", "region", "all" ou "raw").
        min_category_exposure: Exposition en dessous de laquelle une modalité rejoint la modalité rare (>= 0).
        cat_smooth: Paramètre gamma de la crédibilité Poisson-Gamma des modalités (> 0).
        compute_oob: Si True, calcule l'erreur hors sac à l'ajustement.
        random_state: Graine aléatoire (>= 0 ou None).
        n_jobs: Nombre de processus (-1 pour tous).
        include_risk_year: Si True, ajoute l'exercice comme variable.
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
            "compute_oob": self._compute_oob,
            "random_state": self._random_state,
            "n_jobs": self._n_jobs,
        }

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonRandomForestFrequencyModel must be fitted first")
        return self._backend

    # ------------------------------------------------------------------------------------------
    # Encodage des variables
    # ------------------------------------------------------------------------------------------

    def _model_columns(self, dataset: PolicyDataset) -> tuple[str, ...]:
        """Colonnes vues par les arbres : géographie dérivée à la place du code postal, exercice en dernier."""
        columns: list[str] = []
        for f in self._features:
            if f != YEAR_COLUMN:
                columns.extend(_GEO_COLUMNS[self._geo_granularity] if f == _GEO_SOURCE else (f,))
        years = np.unique(dataset.column_array(YEAR_COLUMN))
        if (self._include_risk_year or YEAR_COLUMN in self._features) and years.size > 1:
            columns.append(YEAR_COLUMN)
        return tuple(dict.fromkeys(columns))

    def _learn_schema(self, dataset: PolicyDataset, counts: np.ndarray, volumes: np.ndarray) -> dict[str, Any]:
        """Fige l'encodage de chaque colonne sur l'échantillon d'ajustement (tables de tout l'échantillon)."""
        columns = self._model_columns(dataset)
        exposures = np.asarray(self._exposure(dataset), dtype=np.float64)
        categorical: dict[str, Mapping[str, Any]] = {}
        codes_map: dict[str, Mapping[str, float]] = {}
        defaults: dict[str, float] = {}
        medians: dict[str, float] = {}
        for col in columns:
            if _is_categorical(col):
                labels_u, inverse = _unique_labels(dataset, col)
                expo_u = np.bincount(inverse, weights=exposures, minlength=len(labels_u))
                expo: dict[str, float] = {}
                for lvl, e in zip(labels_u, expo_u.tolist()):
                    expo[lvl] = expo.get(lvl, 0.0) + e
                kept = [lvl for lvl in sorted(expo) if expo[lvl] >= self._min_category_exposure] or sorted(expo)
                levels = tuple(kept) + ((_RARE_LEVEL,) if len(kept) < len(expo) else ())
                spec: dict[str, Any] = {"levels": levels, "unseen": levels.index(_RARE_LEVEL) if _RARE_LEVEL in levels else -1}
                values, c0 = _credibility_table(_level_codes(dataset, col, spec), counts, volumes, len(levels), float(self._cat_smooth))
                # Deux modalités : toute coupure les sépare quel que soit l'ordre, l'encodage hors pli est inutile.
                spec |= {"values": tuple(float(v) for v in values.tolist()), "default": c0, "oof": len(levels) > 2}
                categorical[col] = MappingProxyType(spec)
                codes_map[col] = MappingProxyType({lvl: float(v) for lvl, v in zip(levels, values.tolist()) if lvl != _RARE_LEVEL})
                defaults[col] = float(values[spec["unseen"]]) if spec["unseen"] >= 0 else c0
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

    def _encode(self, dataset: PolicyDataset, schema: Mapping[str, Any], *, fitting: bool) -> np.ndarray:
        """Construit la matrice des arbres avec les tables de tout l'échantillon d'ajustement."""
        out = np.empty((dataset.size(), len(schema["columns"])), dtype=np.float32)
        for j, col in enumerate(schema["columns"]):
            if col == YEAR_COLUMN:
                out[:, j] = self._effective_risk_years(dataset, fitting=fitting)
            elif col in schema["categorical"]:
                spec = schema["categorical"][col]
                out[:, j] = _lookup(_level_codes(dataset, col, spec), np.asarray(spec["values"]), spec["default"])
            else:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                fill = MISSING_SENTINEL if col in STRUCTURAL_MISSING else schema["medians"][col]
                out[:, j] = np.where(np.isfinite(arr), arr, fill)
        return out

    def _oof_encode(self, x: np.ndarray, dataset: PolicyDataset, schema: Mapping[str, Any], y: np.ndarray,
                    volumes: np.ndarray, seed: int) -> None:
        """Remplace sur place l'encodage des polices d'ajustement par sa version hors pli (cinq plis)."""
        targets = [(j, col) for j, col in enumerate(schema["columns"]) if col in schema["categorical"] and schema["categorical"][col]["oof"]]
        if not targets:
            return
        # Découpage indépendant de y pour que l'appartenance d'une police à son pli ne dépende pas de ses sinistres.
        fold_of = np.random.default_rng(seed).permutation(y.size) % _ENCODING_FOLDS
        for j, col in targets:
            spec = schema["categorical"][col]
            codes = _level_codes(dataset, col, spec)
            for k in range(_ENCODING_FOLDS):
                out_k, in_k = fold_of != k, fold_of == k
                if not bool(in_k.any()) or not bool(out_k.any()):
                    continue
                values, c0 = _credibility_table(codes[out_k], y[out_k], volumes[out_k], len(spec["levels"]), float(self._cat_smooth))
                x[in_k, j] = _lookup(codes[in_k], values, c0)

    def _training_matrix(self, dataset: PolicyDataset, schema: Mapping[str, Any], y: np.ndarray, volumes: np.ndarray, seed: int) -> np.ndarray:
        """Matrice des polices d'ajustement : encodage hors pli des variables d'au moins trois modalités."""
        x = self._encode(dataset, schema, fitting=True)
        self._oof_encode(x, dataset, schema, y, volumes, seed)
        return x

    # ------------------------------------------------------------------------------------------
    # Ajustement et prédiction
    # ------------------------------------------------------------------------------------------

    def _forest_mean(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la moyenne des prédictions des arbres (fréquence par unité de volume)."""
        be = self._require_fitted()
        return _sum_tree_predictions(be["trees"], x, self._n_jobs) / len(be["trees"])

    def _unit_frequency(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la fréquence annuelle prédite, équilibre global compris."""
        return np.maximum(self._require_fitted()["balance_factor"] * self._forest_mean(x), 1e-12)

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste la forêt sur toutes les polices d'entraînement."""
        return self._fit_trajectory(prepared_dataset, None)[0]

    def fit_tree_checkpoints(self, dataset: PolicyDataset, tree_counts: Sequence[int]) -> dict[int, Self]:
        """Fait pousser la forêt une seule fois jusqu'à ``max(tree_counts)`` et la fige à chaque point.

        Avec une graine fixée, chaque modèle renvoyé est identique à ``fit()`` avec ``n_estimators`` égal à son
        nombre d'arbres (mêmes tirages, même encodage, même équilibre global sur ``dataset``).

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            tree_counts: Nombres d'arbres demandés (>= 1).

        Returns:
            Dictionnaire ``{nombre d'arbres: modèle ajusté}``.

        Raises:
            ValueError: Si ``tree_counts`` est invalide.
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
        """Prédit les sinistres attendus de chaque point d'une même trajectoire en un seul passage des arbres.

        Args:
            models: Résultat de ``fit_tree_checkpoints``.
            dataset: Polices à prédire, préparées comme l'échantillon d'ajustement.

        Returns:
            Dictionnaire ``{nombre d'arbres: sinistres attendus}``.

        Raises:
            ValueError: Si les modèles ne viennent pas d'une même trajectoire.
        """
        if not models:
            return {}
        counts = sorted(models)
        last = models[counts[-1]]
        be = last._require_fitted()
        if any(models[t]._require_fitted()["trajectory_id"] != be["trajectory_id"] for t in counts):
            raise ValueError("predict_checkpoints requires models from a single fit_tree_checkpoints call")
        x = last._encode(dataset, be, fitting=False)
        volume = last._volume(dataset)
        out, running, done = {}, np.zeros(x.shape[0]), 0
        for t in counts:
            running += _sum_tree_predictions(be["trees"][done:t], x, last._n_jobs)
            done = t
            out[t] = np.maximum(models[t]._backend["balance_factor"] * volume * running / t, 1e-12)
        return out

    def _fit_trajectory(self, prepared_dataset: PolicyDataset, checkpoints: Optional[tuple[int, ...]]) -> list[Self]:
        """Fait pousser les arbres et renvoie le modèle ajusté (ou un modèle par point de la trajectoire)."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonRandomForestFrequencyModel")
        volumes = self._volume(prepared_dataset)
        schema = self._learn_schema(prepared_dataset, y, volumes)
        stream = None if self._random_state is None else [self._random_state, _ENCODING_STREAM]
        encoding_seed = int(np.random.default_rng(stream).integers(0, 2**31 - 1))
        x_eval = self._encode(prepared_dataset, schema, fitting=True)
        x = x_eval.copy()
        self._oof_encode(x, prepared_dataset, schema, y, volumes, encoding_seed)
        if np.array_equal(x, x_eval):
            x = x_eval
        mtry = None if self._max_features is None else min(self._max_features, x.shape[1])
        cps = checkpoints or (int(self._n_estimators),)
        # Les graines des t premiers arbres ne dépendent pas du nombre total d'arbres tirés.
        seeds = np.random.default_rng(self._random_state).integers(0, 2**31 - 1, size=max(cps))
        seeds.flags.writeable = False
        tree_args = (mtry, int(self._min_samples_leaf), float(self._min_leaf_exposure), float(self._leaf_prior_gamma))
        trees, full, total, seen = _grow_forest(x, x_eval, y, volumes, seeds, cps, tree_args, compute_oob=self._compute_oob, n_jobs=self._n_jobs)
        digest, trajectory_id = ids_digest(prepared_dataset), uuid.uuid4().hex
        out: list[Self] = []
        for k, t in enumerate(cps):
            mu_raw = volumes * full[k] / t
            balance = float(y.sum() / mu_raw.sum())
            oob_dev, oob_share = math.nan, math.nan
            if self._compute_oob:
                ok = seen[k] > 0.0
                oob_share = float(seen[k].mean() / t)
                if ok.any():
                    oob_dev = mean_poisson_deviance(y[ok], balance * volumes[ok] * total[k][ok] / seen[k][ok])
                else:
                    warnings.warn("aucune police hors sac : l'erreur hors sac n'est pas calculée", RuntimeWarning, stacklevel=2)
            tree_seeds = seeds[:t].copy()
            tree_seeds.flags.writeable = False
            backend = {
                **schema,
                "trees": trees[:t],
                "seeds": tree_seeds,
                "encoding_seed": encoding_seed,
                "max_features_used": x.shape[1] if mtry is None else mtry,
                "balance_factor": balance,
                "train_mean_deviance": mean_poisson_deviance(y, balance * mu_raw),
                "oob_mean_deviance": oob_dev,
                "oob_mean_share": oob_share,
                "mean_leaves": float(np.mean([tr.get_n_leaves() for tr in trees[:t]])),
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
        raw_preds = be["balance_factor"] * self._volume(dataset) * self._forest_mean(self._encode(dataset, be, fitting=False))
        return np.maximum(raw_preds, 1e-12)

    # ------------------------------------------------------------------------------------------
    # Diagnostics hors sac
    # ------------------------------------------------------------------------------------------

    def _oob_inputs(self, dataset: PolicyDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Renvoie la matrice d'ajustement (encodage hors pli), les sinistres et les volumes."""
        be = self._require_fitted()
        if dataset.size() != be["n_obs"] or ids_digest(dataset) != be["ids_digest"]:
            raise ValueError("dataset must be the training sample passed to fit()")
        y = np.asarray(self._claim_counts(dataset), dtype=np.float64)
        volumes = self._volume(dataset)
        return self._training_matrix(dataset, be, y, volumes, be["encoding_seed"]), y, volumes

    def oob_deviance_path(self, dataset: PolicyDataset) -> pd.DataFrame:
        """Calcule l'erreur hors sac en fonction du nombre d'arbres, avec l'équilibre global du modèle.

        Args:
            dataset: Échantillon passé à fit(), après les mêmes transformations.

        Returns:
            Tableau n_trees, oob_mean_deviance, oob_share (part des polices déjà hors sac).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            ValueError: Si dataset n'est pas l'échantillon d'ajustement.
        """
        x, y, volumes = self._oob_inputs(dataset)
        be = self._backend
        unit = be["balance_factor"] * volumes
        total, seen, rows = np.zeros(y.size), np.zeros(y.size), []
        trees, seeds = be["trees"], be["seeds"]

        def _tree_oob(b: int) -> tuple[np.ndarray, np.ndarray]:
            oob_idx = np.flatnonzero(_bootstrap_counts(int(seeds[b]), y.size) == 0)
            return oob_idx, trees[b].predict(x[oob_idx], check_input=False)

        batch_size = max(16, effective_n_jobs(self._n_jobs) * 8)
        scorer_full: Optional[_PoissonDevianceScorer] = None
        for start in range(0, len(trees), batch_size):
            batch = Parallel(n_jobs=self._n_jobs, prefer="threads")(
                delayed(_tree_oob)(b) for b in range(start, min(start + batch_size, len(trees)))
            )
            for offset_b, (oob_idx, preds) in enumerate(batch):
                total[oob_idx] += preds
                seen[oob_idx] += 1.0
                if scorer_full is None and bool(np.all(seen > 0.0)):
                    scorer_full = _PoissonDevianceScorer(y)
                if scorer_full is not None:
                    dev, share = scorer_full.from_mu(unit * total / seen), 1.0
                else:
                    ok = seen > 0.0
                    dev, share = mean_poisson_deviance(y[ok], unit[ok] * total[ok] / seen[ok]), float(ok.mean())
                rows.append({"n_trees": start + offset_b + 1, "oob_mean_deviance": dev, "oob_share": share})
        return pd.DataFrame(rows)

    def permutation_importance(self, dataset: PolicyDataset, *, random_state: int = 0) -> pd.DataFrame:
        """Mesure l'importance de chaque variable par permutation sur les polices hors sac de chaque arbre.

        Args:
            dataset: Échantillon passé à fit(), après les mêmes transformations.
            random_state: Graine des permutations.

        Returns:
            Tableau feature, importance (hausse moyenne de la déviance), importance_pct, trié par importance.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            ValueError: Si dataset n'est pas l'échantillon d'ajustement.
        """
        x, y, volumes = self._oob_inputs(dataset)
        be = self._backend
        unit = be["balance_factor"] * volumes
        trees, seeds = be["trees"], be["seeds"]

        def part(idx: range) -> np.ndarray:
            """Hausses de déviance d'un bloc d'arbres."""
            rng = np.random.default_rng([random_state, idx.start])
            gains = np.zeros((len(idx), x.shape[1]))
            for k, b in enumerate(idx):
                oob = _bootstrap_counts(int(seeds[b]), y.size) == 0
                if not bool(oob.any()):
                    continue
                xp, uo = x[oob], unit[oob]
                scorer = _PoissonDevianceScorer(y[oob])
                base = scorer.from_mu(uo * trees[b].predict(xp, check_input=False))
                for j in range(x.shape[1]):
                    saved = xp[:, j].copy()
                    xp[:, j] = rng.permutation(saved)
                    gains[k, j] = scorer.from_mu(uo * trees[b].predict(xp, check_input=False)) - base
                    xp[:, j] = saved
            return gains

        gains = np.vstack(Parallel(n_jobs=self._n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(trees), self._n_jobs)))
        imp = gains.mean(axis=0)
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
        return isinstance(backend, Mapping) and len(backend.get("trees", ())) == self._n_estimators and backend["balance_factor"] > 0.0


RandomForestFrequencyModel = PoissonRandomForestFrequencyModel
