"""Forêt aléatoire de Poisson pour la fréquence des sinistres, avec l'exposition en offset."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Optional, Self

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.tree import DecisionTreeRegressor

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import PHASE_FEATURES, ActuarialModel, FrequencyModel, cumulative_phase_features
from actuarial_pricing.modeling.frequency._tree_features import (
    _CATEGORY_PRIOR_GAMMA,
    TreeFeatureMixin,
    _PoissonDevianceScorer,
    ids_digest,
    mean_poisson_deviance,
)

__all__ = ["PoissonRandomForestFrequencyModel", "RandomForestFrequencyModel"]


def _is_int(x: object, minimum: int) -> bool:
    """Renvoie True si x est un entier supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _bootstrap_counts(seed: int, n: int) -> np.ndarray:
    """Tire n polices avec remise, chacune avec la même probabilité, et renvoie le nombre de tirages par police."""
    return np.bincount(np.random.default_rng(seed).integers(0, n, n), minlength=n)


def _extract_cat_levels(x_base: np.ndarray, cat_idx: Sequence[int]) -> tuple[np.ndarray, ...]:
    """Extrait une seule fois les indices de modalité int64 pour chaque variable catégorielle."""
    return tuple(x_base[:, j].astype(np.int64) for j in cat_idx)


def _category_tables(
    x_base: np.ndarray,
    cat_idx: Sequence[int],
    n_levels: Sequence[int],
    y: np.ndarray,
    volumes: np.ndarray,
    counts: np.ndarray,
    cat_levels: Optional[tuple[np.ndarray, ...]] = None,
) -> tuple[np.ndarray, ...]:
    """Fréquence lissée de chaque modalité sur un tirage ; la dernière case sert aux modalités inconnues."""
    w_y, w_v = y * counts, volumes * counts
    sum_wv = float(w_v.sum())
    c0 = float(w_y.sum() / sum_wv) if sum_wv > 0.0 else 0.0
    if c0 <= 0.0:
        c0 = float(y.sum() / volumes.sum())  # tirage sans sinistre : fréquence de tout l'échantillon d'ajustement
    levels = cat_levels if cat_levels is not None else _extract_cat_levels(x_base, cat_idx)
    tables = []
    for lvl, k in zip(levels, n_levels):
        n_l = np.bincount(lvl, weights=w_y, minlength=k + 1)
        e_l = np.bincount(lvl, weights=w_v, minlength=k + 1)
        tables.append(((_CATEGORY_PRIOR_GAMMA + n_l) / (_CATEGORY_PRIOR_GAMMA / c0 + e_l)).astype(np.float32))
    return tuple(tables)


def _fill_tree_buffer(
    buf: np.ndarray,
    cat_idx: Sequence[int],
    tables: Sequence[np.ndarray],
    cat_levels: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Remplit en place les colonnes catégorielles d'un tampon pré-alloué."""
    for j, table, lvl in zip(cat_idx, tables, cat_levels):
        buf[:, j] = table[lvl]
    return buf


def _tree_input(
    x_base: np.ndarray,
    cat_idx: Sequence[int],
    tables: Sequence[np.ndarray],
    *,
    cat_levels: Optional[tuple[np.ndarray, ...]] = None,
) -> np.ndarray:
    """Remplace les numéros de modalité par les fréquences lissées propres à un arbre."""
    if not cat_idx:
        return x_base
    levels = cat_levels if cat_levels is not None else _extract_cat_levels(x_base, cat_idx)
    return _fill_tree_buffer(x_base.copy(), cat_idx, tables, levels)


def _fit_tree_on_seed(
    x_base: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seed: int,
    mtry: Optional[int],
    leaf: int,
    cat_idx: Sequence[int],
    n_levels: Sequence[int],
    cat_levels: Optional[tuple[np.ndarray, ...]] = None,
) -> tuple[DecisionTreeRegressor, tuple[np.ndarray, ...], np.ndarray]:
    """Ajuste un arbre de Poisson sur un tirage avec remise et renvoie le masque hors sac brut."""
    raw_counts = _bootstrap_counts(seed, y.size)
    raw_oob = raw_counts == 0
    counts = raw_counts if float(np.dot(y, raw_counts)) > 0.0 else np.ones(y.size, dtype=np.int64)
    rows = np.flatnonzero(counts)
    levels = cat_levels if cat_levels is not None else _extract_cat_levels(x_base, cat_idx)
    tables = _category_tables(x_base, cat_idx, n_levels, y, volumes, counts, cat_levels=levels)
    if cat_idx:
        row_levels = tuple(lvl[rows] for lvl in levels)
        x = _fill_tree_buffer(x_base[rows], cat_idx, tables, row_levels)
    else:
        x = x_base[rows]
    tree = DecisionTreeRegressor(criterion="poisson", max_features=mtry, min_samples_leaf=leaf, random_state=seed)
    return tree.fit(x, y[rows] / volumes[rows], sample_weight=volumes[rows] * counts[rows]), tables, raw_oob


def _grow_tree(
    x_base: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seed: int,
    mtry: Optional[int],
    leaf: int,
    cat_idx: Sequence[int],
    n_levels: Sequence[int],
    cat_levels: Optional[tuple[np.ndarray, ...]] = None,
) -> tuple[DecisionTreeRegressor, tuple[np.ndarray, ...]]:
    """Ajuste un arbre de Poisson sur un tirage avec remise ; l'ordre des modalités vient de ce seul tirage."""
    tree, tables, _ = _fit_tree_on_seed(x_base, y, volumes, seed, mtry, leaf, cat_idx, n_levels, cat_levels)
    return tree, tables


def _chunks(n_items: int, n_jobs: int) -> list[range]:
    """Découpe range(n_items) en blocs contigus, un par processus."""
    bounds = np.linspace(0, n_items, min(effective_n_jobs(n_jobs), n_items) + 1).astype(int)
    return [range(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _sum_tree_predictions(
    trees: Sequence[DecisionTreeRegressor],
    tables: Sequence[tuple[np.ndarray, ...]],
    cat_idx: Sequence[int],
    x: np.ndarray,
    n_jobs: int,
) -> np.ndarray:
    """Somme les prédictions des arbres sur x (numéros de modalité convertis arbre par arbre)."""
    cat_levels = _extract_cat_levels(x, cat_idx)

    def part(idx: range) -> np.ndarray:
        """Somme partielle sur un bloc d'arbres avec tampon réutilisé."""
        out = np.zeros(x.shape[0])
        buf = x.copy() if cat_idx else x
        for b in idx:
            if cat_idx:
                _fill_tree_buffer(buf, cat_idx, tables[b], cat_levels)
            out += trees[b].predict(buf, check_input=False)
        return out

    return np.sum(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(part)(idx) for idx in _chunks(len(trees), n_jobs)), axis=0)


def _grow_and_eval_chunks(
    x_base: np.ndarray,
    y: np.ndarray,
    volumes: np.ndarray,
    seeds: np.ndarray,
    mtry: Optional[int],
    leaf: int,
    cat_idx: Sequence[int],
    n_levels: Sequence[int],
    cat_levels: tuple[np.ndarray, ...],
    *,
    compute_oob: bool,
    n_jobs: int,
) -> tuple[
    tuple[DecisionTreeRegressor, ...],
    tuple[tuple[np.ndarray, ...], ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Ajuste la forêt et accumule en une seule passe les sommes complètes et hors sac."""
    n = x_base.shape[0]

    def part(
        idx: range,
    ) -> tuple[
        list[DecisionTreeRegressor],
        list[tuple[np.ndarray, ...]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Construit un bloc d'arbres et évalue leurs prédictions avec tampon réutilisé."""
        part_trees: list[DecisionTreeRegressor] = []
        part_tables: list[tuple[np.ndarray, ...]] = []
        full = np.zeros(n, dtype=np.float64)
        total = np.zeros(n, dtype=np.float64) if compute_oob else np.empty(0, dtype=np.float64)
        seen = np.zeros(n, dtype=np.float64) if compute_oob else np.empty(0, dtype=np.float64)
        buf = x_base.copy() if cat_idx else x_base
        for b in idx:
            tree, tables, oob = _fit_tree_on_seed(
                x_base, y, volumes, int(seeds[b]), mtry, leaf, cat_idx, n_levels, cat_levels,
            )
            part_trees.append(tree)
            part_tables.append(tables)
            if cat_idx:
                _fill_tree_buffer(buf, cat_idx, tables, cat_levels)
            preds = tree.predict(buf, check_input=False)
            full += preds
            if compute_oob:
                total[oob] += preds[oob]
                seen[oob] += 1.0
        return part_trees, part_tables, full, total, seen

    parts = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(part)(idx) for idx in _chunks(len(seeds), n_jobs)
    )
    trees = tuple(t for p in parts for t in p[0])
    tables = tuple(tb for p in parts for tb in p[1])
    full_sum = np.sum([p[2] for p in parts], axis=0)
    if not compute_oob:
        return trees, tables, full_sum, np.empty(0), np.empty(0)
    return trees, tables, full_sum, np.sum([p[3] for p in parts], axis=0), np.sum([p[4] for p in parts], axis=0)


class PoissonRandomForestFrequencyModel(TreeFeatureMixin, FrequencyModel):
    """Forêt aléatoire de Poisson pour la fréquence, avec l'exposition en offset.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        n_estimators: Nombre d'arbres (>= 1).
        max_features: Nombre de variables tirées à chaque nœud (None pour toutes, soit le bagging).
        min_samples_leaf: Nombre minimal de polices distinctes par feuille (>= 1).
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
            "compute_oob": self._compute_oob,
            "random_state": self._random_state,
            "n_jobs": self._n_jobs,
        }

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonRandomForestFrequencyModel must be fitted first")
        return self._backend

    def _learn_schema(self, dataset: PolicyDataset, counts: np.ndarray, volumes: np.ndarray) -> dict[str, Any]:
        """Fige l'encodage : chaque modalité reçoit un numéro, converti en fréquence arbre par arbre."""
        schema = super()._learn_schema(dataset, counts, volumes)
        codes = {col: MappingProxyType({lvl: float(k) for k, lvl in enumerate(sorted(freq))}) for col, freq in schema["category_codes"].items()}
        defaults = {col: float(len(code)) for col, code in codes.items()}
        cat_idx = tuple(schema["columns"].index(col) for col in codes)
        return {**schema, "category_codes": MappingProxyType(codes), "category_defaults": MappingProxyType(defaults),
                "categorical_positions": cat_idx, "n_levels": tuple(len(codes[schema["columns"][j]]) for j in cat_idx)}

    def _forest_mean(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la moyenne des prédictions des arbres (fréquence par unité de volume)."""
        be = self._require_fitted()
        return _sum_tree_predictions(be["trees"], be["category_tables"], be["categorical_positions"], x, self._n_jobs) / len(be["trees"])

    def _unit_frequency(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la fréquence annuelle prédite, équilibre global compris."""
        return np.maximum(self._require_fitted()["balance_factor"] * self._forest_mean(x), 1e-12)

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste la forêt sur toutes les polices d'entraînement."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonRandomForestFrequencyModel")
        volumes = self._volume(prepared_dataset)
        schema = self._learn_schema(prepared_dataset, y, volumes)
        x = self._encode(prepared_dataset, schema, fitting=True)
        mtry = None if self._max_features is None else min(self._max_features, x.shape[1])
        seeds = np.random.default_rng(self._random_state).integers(0, 2**31 - 1, size=self._n_estimators)
        seeds.flags.writeable = False
        cat_idx, n_levels = schema["categorical_positions"], schema["n_levels"]
        cat_levels = _extract_cat_levels(x, cat_idx)
        trees, tables, full_sum, total, seen = _grow_and_eval_chunks(
            x,
            y,
            volumes,
            seeds,
            mtry,
            self._min_samples_leaf,
            cat_idx,
            n_levels,
            cat_levels,
            compute_oob=self._compute_oob,
            n_jobs=self._n_jobs,
        )
        mu_raw = volumes * full_sum / len(trees)
        balance = float(y.sum() / mu_raw.sum())
        oob_dev, oob_share = math.nan, math.nan
        if self._compute_oob:
            ok = seen > 0.0
            oob_share = float(seen.mean() / len(trees))
            if ok.any():
                oob_dev = mean_poisson_deviance(y[ok], volumes[ok] * total[ok] / seen[ok])
            else:
                warnings.warn("aucune police hors sac : l'erreur hors sac n'est pas calculée", RuntimeWarning, stacklevel=2)
        backend = {
            **schema,
            "trees": trees,
            "category_tables": tables,
            "seeds": seeds,
            "max_features_used": x.shape[1] if mtry is None else mtry,
            "balance_factor": balance,
            "train_mean_deviance": mean_poisson_deviance(y, balance * mu_raw),
            "oob_mean_deviance": oob_dev,
            "oob_mean_share": oob_share,
            "mean_leaves": float(np.mean([t.get_n_leaves() for t in trees])),
            "n_obs": int(y.size),
            "ids_digest": ids_digest(prepared_dataset),
        }
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend))

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        be = self._require_fitted()
        raw_preds = be["balance_factor"] * self._volume(dataset) * self._forest_mean(self._encode(dataset, be, fitting=False))
        return np.maximum(raw_preds, 1e-12)

    def _oob_inputs(self, dataset: PolicyDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Renvoie la matrice, les sinistres et les volumes hors sac de l'échantillon d'ajustement."""
        be = self._require_fitted()
        if dataset.size() != be["n_obs"] or ids_digest(dataset) != be["ids_digest"]:
            raise ValueError("dataset must be the training sample passed to fit()")
        x = self._encode(dataset, be, fitting=True)
        y = np.asarray(self._claim_counts(dataset), dtype=np.float64)
        return x, y, self._volume(dataset)

    def oob_deviance_path(self, dataset: PolicyDataset) -> pd.DataFrame:
        """Calcule l'erreur hors sac en fonction du nombre d'arbres.

        Args:
            dataset: Échantillon passé à fit(), après les mêmes transformations.

        Returns:
            Tableau n_trees, oob_mean_deviance, oob_share (part des polices déjà hors sac).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            ValueError: Si dataset n'est pas l'échantillon d'ajustement.
        """
        x, y, unit = self._oob_inputs(dataset)
        be = self._backend
        total, seen, rows = np.zeros(y.size), np.zeros(y.size), []
        cat_idx = be["categorical_positions"]
        cat_levels = _extract_cat_levels(x, cat_idx)
        trees, tables_all, seeds = be["trees"], be["category_tables"], be["seeds"]

        def _tree_oob(b: int) -> tuple[np.ndarray, np.ndarray]:
            oob_idx = np.flatnonzero(_bootstrap_counts(int(seeds[b]), y.size) == 0).astype(np.int32)
            oob_levels = tuple(lvl[oob_idx] for lvl in cat_levels) if cat_idx else ()
            preds = trees[b].predict(_tree_input(x[oob_idx], cat_idx, tables_all[b], cat_levels=oob_levels), check_input=False)
            return oob_idx, preds

        batch_size = max(16, effective_n_jobs(self._n_jobs) * 8)
        scorer_full: Optional[_PoissonDevianceScorer] = None
        for start in range(0, len(trees), batch_size):
            batch_results = Parallel(n_jobs=self._n_jobs, prefer="threads")(
                delayed(_tree_oob)(b) for b in range(start, min(start + batch_size, len(trees)))
            )
            for offset_b, (oob_idx, preds) in enumerate(batch_results):
                b = start + offset_b + 1
                total[oob_idx] += preds
                seen[oob_idx] += 1.0
                if scorer_full is None:
                    ok = seen > 0.0
                    if bool(np.all(ok)):
                        scorer_full = _PoissonDevianceScorer(y)
                        dev = scorer_full.from_mu(unit * (total / seen))
                        share = 1.0
                    else:
                        dev = mean_poisson_deviance(y[ok], unit[ok] * total[ok] / seen[ok])
                        share = float(ok.mean())
                else:
                    dev = scorer_full.from_mu(unit * (total / seen))
                    share = 1.0
                rows.append({"n_trees": b, "oob_mean_deviance": dev, "oob_share": share})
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
        x, y, unit = self._oob_inputs(dataset)
        be = self._backend
        trees, seeds, cat_idx = be["trees"], be["seeds"], be["categorical_positions"]
        cat_levels = _extract_cat_levels(x, cat_idx)

        def part(idx: range) -> np.ndarray:
            """Hausses de déviance d'un bloc d'arbres."""
            rng = np.random.default_rng([random_state, idx.start])
            gains = np.zeros((len(idx), x.shape[1]))
            for k, b in enumerate(idx):
                oob = _bootstrap_counts(int(seeds[b]), y.size) == 0
                oob_levels = tuple(lvl[oob] for lvl in cat_levels) if cat_idx else ()
                xp = _tree_input(x[oob], cat_idx, be["category_tables"][b], cat_levels=oob_levels)
                yo, uo = y[oob], unit[oob]
                scorer = _PoissonDevianceScorer(yo)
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
